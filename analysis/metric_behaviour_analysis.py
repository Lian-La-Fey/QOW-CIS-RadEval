"""
metric_behaviour_analysis.py

Benchmarks : ReXVal, MR-RATE
Metrics    : GREEN, CRIMSON, NCS_pair   (pair level)
             NCS (micro level, whole dataset)
Evaluators : GPT-5.6 Sol (3 runs, averaged), ALL open-weight models found by file pattern
             (*Q4_K_M___...), fine-tuned model (GREEN-RadLlama2-7b for GREEN,
             medgemma-4b-crimson for CRIMSON/NCS)

Subsets    : all            -> every pair
             positive_only  -> pairs without positive findings removed

Agreement  : Kendall tau-b between each evaluator and the GPT-5.6 Sol mean.

Uncertainty: 95% bootstrap confidence interval (1,000 resamples of pairs with
             replacement) for every pair-level Kendall tau. Every row has its own
             seed (derived from SEED + row identity), so a CI does not change when
             models are added or removed.

Parse failures: NaN pairs are dropped from the correlations (pairwise deletion).

Outputs (OUT_DIR):
  pair_level_scores_<bench>.csv   pair-level scores of all evaluators
  metric_correlations.csv         Kendall tau vs GPT-5.6 Sol mean, + 95% CI, p-value
  micro_metrics.csv               micro metrics in long format
  parse_failures.csv              number of unparseable outputs per evaluator
"""
import glob
import json
import re
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "outputs"
OUT_DIR = SCRIPT_DIR / "METRIC_BEHAVIOUR_RESULTS"

# --- Bootstrap ------------------------------------------------------------
N_BOOT = 1000          # number of resamples (pairs, with replacement)
CI_LEVEL = 95          # confidence level in percent
SEED = 42              # base random seed
CI_Q = ((100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2)   # (2.5, 97.5)

# --- Micro NCS -------------------------------------------------------------
EPS = 1e-9   # NCS = (TP_pw - FN_w - FP_w) / (TP_w + FN_w + FP_w + EPS)

BENCH = {
    "rexval": dict(
        label="ReXVal",
        green_dir="rref___green___rexval___65536",
        crimson_dir="rref___crimson___rexval___65536",
        key=["study_number", "study_id"]
    ),
    "mr_rate": dict(
        label="MR-RATE",
        green_dir="rref___green___mr_rate___65536",
        crimson_dir="rref___crimson___mr_rate___65536",
        key=["reference_study_uid", "candidate_study_uid"]
    ),
}

GPT_GLOB = "gpt_5_6_sol-no_reasoning___{fw}___{bench}___run_*.json"

OPEN_GLOB = {
    ("rexval",  "crimson"): "*Q4_K_M___crimson___rexval_error_statistics.json",
    ("mr_rate", "crimson"): "*Q4_K_M___crimson___mr_rate_reference_candidate_pairs_jaccard_0_50.json",
    ("rexval",  "green"):   "*Q4_K_M___custom_single_prompt___green_rexval___rexval_error_statistics.json",
    ("mr_rate", "green"):   "*Q4_K_M___custom_single_prompt___green_rexval___mr_rate_reference_candidate_pairs_jaccard_0_50.json",
}

FT_GLOB = {"green": "GREEN-RadLlama2-7b*.json", "crimson": "medgemma-4b-crimson*.json"}
FT_NAME = {"green": "GREEN-RadLlama2-7b", "crimson": "medgemma-4b-crimson"}


GREEN_SCORE_FIELD = "llm_green_score"
GREEN_REQUIRED = ("llm_green_score", "llm_matched_findings", "llm_avg_total_significant")
GREEN_OK_FLAG = "green_parse_ok"        # used only if present in the record
CRIMSON_OK_FLAG = "crimson_parse_ok"

CRIMSON_FIELDS = {
    "crimson": "crimson",
    "ncs_pair": "ncs_pair",
    "TP_w": "tp_w",
    "TP_pw": "tp_pw",
    "FP_w": "fp_w",
    "FN_w": "fn_w",
    "C": "C"
}

CR_COLS = list(CRIMSON_FIELDS) + ["n_ref", "n_pred"]

SUBSETS = ("all", "positive_only")
MICRO_VALUE_COLS = ["TP_w", "TP_pw", "C", "FP_w", "FN_w", "ncs"]

PARSE_FAILS = []   # one dict per (benchmark, framework, evaluator)


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def clean_name(name):
    name = re.sub(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', '', str(name), flags=re.I)
    return name.replace('.json', '')


def model_name(path):
    """'gemma-4-31B-it-Q4_K_M___crimson___...json' -> 'gemma-4-31B'"""
    return clean_name(Path(path).name.split("___")[0])


def load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        d = next((v for v in d.values() if isinstance(v, list)), [])
    return d


def pair_key(rec, bench):
    return "|".join(str(rec.get(k)) for k in BENCH[bench]["key"])


def _num(v):
    """JSON value -> float; None / bool / non-numeric / inf -> NaN."""
    if v is None or isinstance(v, bool):
        return np.nan
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


# ----------------------------------------------------------------------
# READING PRE-COMPUTED SCORES
# ----------------------------------------------------------------------
def score_green(records):
    out = []
    for rec in records:
        ok = rec.get(GREEN_OK_FLAG, True) is not False and \
             all(not np.isnan(_num(rec.get(f))) for f in GREEN_REQUIRED)
        out.append(_num(rec.get(GREEN_SCORE_FIELD)) if ok else np.nan)
    return pd.DataFrame({"green": out})


def _n_findings(rec, key):
    ev = rec.get("llm_custom_parsed")
    if isinstance(ev, dict) and isinstance(ev.get(key), list):
        return len(ev[key])
    return np.nan


def score_crimson(records):
    rows = []
    for rec in records:
        if rec.get(CRIMSON_OK_FLAG) is False or np.isnan(_num(rec.get("crimson"))):
            rows.append({c: np.nan for c in CR_COLS})   # parse failure -> NaN (not 0)
            continue
        row = {c: _num(rec.get(f)) for c, f in CRIMSON_FIELDS.items()}
        row["n_ref"] = _n_findings(rec, "reference_findings")
        row["n_pred"] = _n_findings(rec, "predicted_findings")
        rows.append(row)
    return pd.DataFrame(rows, columns=CR_COLS)


# ----------------------------------------------------------------------
# MICRO METRICS (whole dataset) -- only NCS is reported
# ----------------------------------------------------------------------
def micro_metrics(df):
    d = df.dropna(subset=["TP_w", "TP_pw", "FP_w", "FN_w", "C"])
    TP_w, TP_pw, FP_w, FN_w, C = (d[c].sum() for c in ("TP_w", "TP_pw", "FP_w", "FN_w", "C"))
    ncs = (TP_pw - FP_w - FN_w) / (TP_w + FP_w + FN_w + EPS)   # micro NCS (no U factor)
    return dict(n_used=len(d), n_parse_failed=len(df) - len(d),
                TP_w=TP_w, TP_pw=TP_pw, C=C, FP_w=FP_w, FN_w=FN_w, ncs=ncs)


def _micro_to_rows(llm, role, label, sname, mm):
    return [dict(llm=llm, role=role, category=f"{label} | {sname} | {k}",
                 n_used=mm["n_used"], n_parse_failed=mm["n_parse_failed"], value=mm[k])
            for k in MICRO_VALUE_COLS]


# ----------------------------------------------------------------------
# KENDALL TAU
# ----------------------------------------------------------------------
def _valid(x, y):
    """Pairwise deletion; None if fewer than 3 pairs or a constant side."""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    return x, y


def kendall(x, y):
    """Kendall tau-b and its two-sided p-value (NaN if not computable)."""
    v = _valid(x, y)
    if v is None:
        return np.nan, np.nan
    r = stats.kendalltau(*v)
    return float(r[0]), float(r[1])


def row_rng(*parts):
    """Independent, reproducible RNG per correlation row."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(parts).encode("utf-8"))])


def bootstrap_kendall_ci(x, y, rng, desc=None):
    """Percentile CI of Kendall tau from N_BOOT resamples of the complete pairs."""
    v = _valid(x, y)
    if v is None:
        return np.nan, np.nan
    x, y = v
    n = len(x)
    vals = np.full(N_BOOT, np.nan)
    for b in tqdm(range(N_BOOT), desc=desc, leave=False):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if xb.max() != xb.min() and yb.max() != yb.min():
            vals[b] = stats.kendalltau(xb, yb)[0]
    if np.all(np.isnan(vals)):
        return np.nan, np.nan
    lo, hi = np.nanpercentile(vals, CI_Q)
    return float(lo), float(hi)


# ----------------------------------------------------------------------
# LOADING
# ----------------------------------------------------------------------
def _log_failures(bench, fw, evaluator, df, col, n_total):
    failed = int(df[col].isna().sum())
    PARSE_FAILS.append(dict(benchmark=BENCH[bench]["label"], framework=fw,
                            evaluator=evaluator, n_records=int(n_total), n_parse_failed=failed))
    if failed:
        tqdm.write(f"[WARN] {bench}/{fw}/{evaluator}: {failed}/{n_total} outputs could not be "
                   f"parsed (NaN, excluded from correlations)", file=sys.stderr)


def load_set(bench, fw):
    d = BASE_DIR / BENCH[bench][f"{fw}_dir"]
    gpt_files = sorted(glob.glob(str(d / GPT_GLOB.format(fw=fw, bench=bench))))
    ft_files = sorted(glob.glob(str(d / FT_GLOB[fw])))
    open_files = sorted(set(glob.glob(str(d / OPEN_GLOB[(bench, fw)]))) - set(gpt_files) - set(ft_files))
    
    if not gpt_files or not ft_files:
        sys.exit(f"[ERROR] missing files in {d}: gpt={len(gpt_files)} ft={len(ft_files)}")
    
    if len(ft_files) > 1:
        print(f"[WARN] {bench}/{fw}: {len(ft_files)} fine-tuned files, using {Path(ft_files[0]).name}", file=sys.stderr)
    
    if not open_files:
        print(f"[WARN] {bench}/{fw}: no open-weight file matched {OPEN_GLOB[(bench, fw)]}", file=sys.stderr)

    gpt_recs = [load_records(p) for p in gpt_files]
    ft_recs = load_records(ft_files[0])
    open_recs = {}
    for p in open_files:
        nm = model_name(p)
        if nm in open_recs:
            print(f"[WARN] {bench}/{fw}: duplicate model name '{nm}' after cleaning "
                  f"({Path(p).name}); keeping the first file", file=sys.stderr)
            continue
        open_recs[nm] = load_records(p)

    all_recs = gpt_recs + [ft_recs] + list(open_recs.values())
    n = min(len(r) for r in all_recs)
    if len({len(r) for r in all_recs}) > 1:
        print(f"[WARN] {bench}/{fw}: record counts differ, using first {n}", file=sys.stderr)
    
    keys = [pair_key(r, bench) for r in gpt_recs[0][:n]]
    if len(set(keys)) != len(keys):
        print(f"[WARN] {bench}/{fw}: pair keys {BENCH[bench]['key']} are not unique; "
              f"the order check below is weaker", file=sys.stderr)
    
    others = [("ft", ft_recs)] + list(open_recs.items()) + \
             [(f"gpt_run{i+1}", r) for i, r in enumerate(gpt_recs[1:])]
    
    for name, recs in others:
        if [pair_key(r, bench) for r in recs[:n]] != keys:
            print(f"[WARN] {bench}/{fw}: pair order of {name} differs from GPT run 1; "
                  f"pairs are matched by index!", file=sys.stderr)

    scorer = score_green if fw == "green" else score_crimson
    key_col = "green" if fw == "green" else "crimson"
    gpt_scored = [scorer(r[:n]) for r in gpt_recs]
    for i, df_ in enumerate(gpt_scored):
        _log_failures(bench, fw, f"gpt_run_{i+1}", df_, key_col, n)
    
    open_scored = {k: scorer(r[:n]) for k, r in open_recs.items()}
    for k, df_ in open_scored.items():
        _log_failures(bench, fw, k, df_, key_col, n)
    
    ft_scored = scorer(ft_recs[:n])
    _log_failures(bench, fw, FT_NAME[fw], ft_scored, key_col, n)
    
    return dict(keys=keys, gpt=gpt_scored, open=open_scored, ft=ft_scored)


def nanmean_runs(dfs, col):
    """Mean over GPT runs; a NaN run is skipped, all-NaN -> NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([d[col].to_numpy(float) for d in dfs]), axis=0)


def _sort_long(df):
    """All rows of one LLM together (order of first appearance), then by category."""
    lo = {k: i for i, k in enumerate(dict.fromkeys(df["llm"]))}
    co = {k: i for i, k in enumerate(dict.fromkeys(df["category"]))}
    return (df.assign(_l=df["llm"].map(lo), _c=df["category"].map(co))
              .sort_values(["_l", "_c"], kind="stable").drop(columns=["_l", "_c"]))


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    corr_rows, micro_rows = [], []

    for bench, cfg in tqdm(BENCH.items(), desc="Benchmarks", total=len(BENCH)):
        label = cfg["label"]
        g, c = load_set(bench, "green"), load_set(bench, "crimson")
        n = min(len(g["keys"]), len(c["keys"]))
        if g["keys"][:n] != c["keys"][:n]:
            print(f"[WARN] {bench}: GREEN and CRIMSON pair orders differ; "
                  f"pairs are matched by index!", file=sys.stderr)
        open_names = sorted(set(g["open"]) | set(c["open"]))
        tqdm.write(f"{label}: open-weight models = {open_names}")

        def col_or_nan(d, name, col):
            return d[name][col].to_numpy(float)[:n] if name in d else np.full(n, np.nan)

        P = pd.DataFrame({"pair_idx": np.arange(n), "key": c["keys"][:n]})
        P["gpt_green"] = nanmean_runs(g["gpt"], "green")[:n]
        for col in ("crimson", "ncs_pair", "C", "TP_pw"):
            P[f"gpt_{col}"] = nanmean_runs(c["gpt"], col)[:n]
        P["ft_green"] = g["ft"]["green"].to_numpy(float)[:n]
        for col in ("C", "TP_pw", "crimson", "ncs_pair"):
            P[f"ft_{col}"] = c["ft"][col].to_numpy(float)[:n]
        for nm in open_names:
            P[f"{nm}_green"] = col_or_nan(g["open"], nm, "green")
            for col in ("C", "TP_pw", "crimson", "ncs_pair"):
                P[f"{nm}_{col}"] = col_or_nan(c["open"], nm, col)

        # no positive findings: every valid GPT run finds nothing in reference and candidate
        tot = np.stack([(d["n_ref"] + d["n_pred"]).to_numpy(float)[:n] for d in c["gpt"]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            P["no_positive"] = np.nanmax(tot, axis=0) == 0
        P.to_csv(OUT_DIR / f"pair_level_scores_{bench}.csv", index=False, encoding="utf-8-sig")
        tqdm.write(f"{label}: {len(P)} pairs, {int(P.no_positive.sum())} without positive findings")

        nopos = P["no_positive"].to_numpy(bool)
        subsets = {"all": np.ones(n, bool), "positive_only": ~nopos}
        evaluators = [(nm, "open_weight", nm) for nm in open_names] + [("ft", "fine_tuned", None)]

        for sname, keep in tqdm(subsets.items(), desc=f"{label} subsets", leave=False):
            Ps = P[keep]

            # --- pair-level Kendall tau vs GPT mean (+ 95% bootstrap CI)
            for m, mname, ftname in (("green", "GREEN", FT_NAME["green"]),
                                     ("crimson", "CRIMSON", FT_NAME["crimson"]),
                                     ("ncs_pair", "NCS_pair", FT_NAME["crimson"])):
                ref = Ps[f"gpt_{m}"].to_numpy(float)
                for who, role, name in evaluators:
                    name = name or ftname
                    y = Ps[f"{who}_{m}"].to_numpy(float)
                    if np.all(np.isnan(y)):          # model not available for this framework
                        continue
                    both = ~(np.isnan(ref) | np.isnan(y))
                    category = f"{label} | {sname} | {mname}"
                    tau, p = kendall(ref, y)
                    lo, hi = bootstrap_kendall_ci(ref, y, row_rng(category, name),
                                                  desc=f"{category} / {name} bootstrap")
                    corr_rows.append(dict(
                        llm=name, role=role, category=category,
                        n_pairs=int(keep.sum()), n_used=int(both.sum()),
                        # means over the pairs actually used in the correlation
                        gpt_mean=float(ref[both].mean()) if both.any() else np.nan,
                        model_mean=float(y[both].mean()) if both.any() else np.nan,
                        kendall_tau=tau, kendall_ci_low=lo, kendall_ci_high=hi, kendall_p=p))

            # --- micro metrics (CRIMSON framework only), no CIs
            run_m = []
            for i, d in enumerate(c["gpt"]):
                mm = micro_metrics(d.iloc[:n][keep])
                run_m.append(mm)
                micro_rows += _micro_to_rows(f"GPT-5.6 Sol (run {i+1})", "gpt", label, sname, mm)
            mean_mm = dict(n_used=int(np.mean([r["n_used"] for r in run_m])),
                           n_parse_failed=float(np.mean([r["n_parse_failed"] for r in run_m])),
                           **{k: float(np.mean([r[k] for r in run_m])) for k in MICRO_VALUE_COLS})
            micro_rows += _micro_to_rows("GPT-5.6 Sol (mean of runs)", "gpt", label, sname, mean_mm)
            for nm, dfm in c["open"].items():
                micro_rows += _micro_to_rows(nm, "open_weight", label, sname,
                                             micro_metrics(dfm.iloc[:n][keep]))
            micro_rows += _micro_to_rows(FT_NAME["crimson"], "fine_tuned", label, sname,
                                         micro_metrics(c["ft"].iloc[:n][keep]))

    corr_cols = ["llm", "role", "category", "n_pairs", "n_used", "gpt_mean", "model_mean",
                 "kendall_tau", "kendall_ci_low", "kendall_ci_high", "kendall_p"]
    corr = _sort_long(pd.DataFrame(corr_rows))[corr_cols]
    micro = _sort_long(pd.DataFrame(micro_rows))[
        ["llm", "role", "category", "n_used", "n_parse_failed", "value"]]
    fails = pd.DataFrame(PARSE_FAILS)

    corr.to_csv(OUT_DIR / "metric_correlations.csv", index=False, encoding="utf-8-sig")
    micro.to_csv(OUT_DIR / "micro_metrics.csv", index=False, encoding="utf-8-sig")
    fails.to_csv(OUT_DIR / "parse_failures.csv", index=False, encoding="utf-8-sig")

    print("\n=== parse failures (NaN, excluded from correlations) ===")
    print(fails.to_string(index=False))
    print("\n=== pair-level Kendall tau ===")
    print(corr.round(5).to_string(index=False))
    for sname in SUBSETS:
        print(f"\n=== micro metrics, subset: {sname} ===")
        sel = micro[micro["category"].str.contains(f"| {sname} |", regex=False)]
        print(sel.round(5).to_string(index=False))
    print(f"\nSaved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()