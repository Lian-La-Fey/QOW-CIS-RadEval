"""
crimson_gpt_llm_corr_analysis.py

This script runs a correlation analysis of different LLMs' CRIMSON results
against reference runs, for every analysis defined in ANALYSIS_CONFIGS
(e.g. "crimson_rexval", "crimson_mrrate") in a single execution.

For each analysis:
  * LLM result files are discovered with a glob pattern,
  * the reference runs are averaged per sample,
  * Kendall's tau correlation is computed per metric.

Broken / unparseable LLM outputs are NOT counted as 0; that sample becomes NaN
and is excluded from the correlation. Failure counts are reported in the results.

For each correlation, a 95% bootstrap confidence interval (percentile method)
is computed with 1000 resamples (with replacement).

Usage:
    python crimson_gpt_llm_corr_analysis.py                    # runs all analyses
    python crimson_gpt_llm_corr_analysis.py crimson_rexval     # runs only the given analyses
"""

import glob
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

# --------------------------------------------------------------------------
# 0) SETTINGS
# --------------------------------------------------------------------------

OUTPUT_DIR = "CRIMSON_CORR_RESULTS"

ANALYSIS_CONFIGS = {
    "crimson_rexval": dict(
        files_search_dir=r"../outputs/rref___crimson___rexval___65536",
        files_glob_pattern="*___crimson___rexval_error_statistics.json",
        files_suffix="___crimson___rexval_error_statistics.json",
        reference_runs_glob="gpt_5_6_sol-no_reasoning___crimson___rexval___run_*.json",
        output_csv=os.path.join(OUTPUT_DIR, "crimson_rexval_gpt_llm_correlation_results.csv"),
        output_xlsx=os.path.join(OUTPUT_DIR, "crimson_rexval_gpt_llm_correlation_results.xlsx"),
    ),
    "crimson_mrrate": dict(
        files_search_dir=r"../outputs/rref___crimson___mr_rate___65536",
        files_glob_pattern="*___crimson___mr_rate_reference_candidate_pairs_jaccard_0_50.json",
        files_suffix="___crimson___mr_rate_reference_candidate_pairs_jaccard_0_50.json",
        reference_runs_glob="gpt_5_6_sol-no_reasoning___crimson___mr_rate___run_*.json",
        output_csv=os.path.join(OUTPUT_DIR, "crimson_mrrate_gpt_llm_correlation_results.csv"),
        output_xlsx=os.path.join(OUTPUT_DIR, "crimson_mrrate_gpt_llm_correlation_results.xlsx"),
    ),
}

ROLE = "candidate"

# Record fields holding the raw output
REFERENCE_PARSED_FIELD = "llm_custom_parsed"
LLM_PARSED_FIELD = "llm_custom_parsed"

# Bootstrap settings
N_BOOTSTRAP = 1000          # number of resamples (with replacement)
CI_LEVEL = 95.0             # confidence level (%)
RANDOM_SEED = 42            # reproducibility (each analysis starts from the same seed)
BOOTSTRAP_KENDALL = True    # Kendall bootstrap can be slow; if False, Kendall CI = NaN

# If True, the missing/false lists are re-derived from matched_findings
# instead of the lists written by the LLM. Default: the LLM's lists are used.
RECOMPUTE_FROM_MATCHES = False

CLINICAL_WEIGHTS = {
    "urgent": 1.0,
    "actionable_not_urgent": 0.5,
    "not_actionable_not_urgent": 0.25,
    "benign_expected": 0.0,
}

SIGNIFICANCE_LEVELS = list(CLINICAL_WEIGHTS.keys())
ERROR_TYPES = [
    "location", "severity", "descriptor", "measurement",
    "certainty", "unspecific", "overinterpretation", "temporal",
]
ATTR_SEVERITIES = ["significant", "negligible"]

# Metric list: (column_name, display_name)
METRICS = []
METRICS += [("n_reference_findings", "Count: reference findings"),
            ("n_predicted_findings", "Count: predicted findings"),
            ("n_matched_pairs", "Count: matched pairs")]

METRICS += [("weighted_reference", "Weighted reference findings"),
            ("weighted_predicted", "Weighted predicted findings")]

METRICS += [("false_total", "False findings: total")]
METRICS += [(f"false_{lv}", f"False findings: {lv}") for lv in SIGNIFICANCE_LEVELS]

METRICS += [("missing_total", "Missing findings: total")]
METRICS += [(f"missing_{lv}", f"Missing findings: {lv}") for lv in SIGNIFICANCE_LEVELS]

# Matched reference
METRICS += [("matched_total", "Matched reference findings: total")]
METRICS += [(f"matched_{lv}", f"Matched reference findings: {lv}") for lv in SIGNIFICANCE_LEVELS]
METRICS += [("weighted_matched", "Weighted matched reference findings")]

# Matched predicted
METRICS += [("matched_predicted_total", "Matched predicted findings: total")]
METRICS += [(f"matched_predicted_{lv}", f"Matched predicted findings: {lv}")
            for lv in SIGNIFICANCE_LEVELS]
METRICS += [("weighted_matched_predicted", "Weighted matched predicted findings")]

for _t in ERROR_TYPES:
    for _s in ATTR_SEVERITIES:
        METRICS.append((f"attr_{_t}_{_s}", f"Attribute ({_t}): {_s}"))
    METRICS.append((f"attr_{_t}_total", f"Attribute ({_t}): total"))

METRICS += [("attr_total_significant", "Attribute errors: total significant"),
            ("attr_total_negligible", "Attribute errors: total negligible"),
            ("attr_total", "Attribute errors: total"),
            ("total_errors", "Total errors (false + missing + attribute)"),
            ("weighted_false", "Weighted false findings"),
            ("weighted_missing", "Weighted missing findings"),
            ("weighted_false_missing", "Weighted false + missing")]

REFERENCE_COLUMNS = [c for c, _ in METRICS]
DISPLAY_NAMES = dict(METRICS)


# --------------------------------------------------------------------------
# 0b) FILE DISCOVERY (per analysis)
# --------------------------------------------------------------------------

def discover_reference_files(cfg):
    """Returns the sorted list of reference run files for an analysis."""
    paths = sorted(glob.glob(os.path.join(cfg["files_search_dir"], cfg["reference_runs_glob"])))
    if not paths:
        print(
            f"[WARNING] No reference run files matching the pattern "
            f"'{cfg['reference_runs_glob']}' were found (in {cfg['files_search_dir']}).",
            file=sys.stderr,
        )
    return paths


def discover_llm_files(cfg, exclude=()):
    """Returns {model_name: path} for the LLM result files of an analysis.
    Paths in `exclude` (e.g. reference runs) are skipped."""
    exclude = {os.path.abspath(p) for p in exclude}
    suffix = cfg["files_suffix"]
    files = {}
    for path in sorted(glob.glob(os.path.join(cfg["files_search_dir"], cfg["files_glob_pattern"]))):
        if os.path.abspath(path) in exclude:
            continue
        basename = os.path.basename(path)
        if basename.endswith(suffix):
            model_name = basename[: -len(suffix)]
        else:
            model_name = os.path.splitext(basename)[0]
        files[model_name] = path

    if not files:
        print(
            f"[WARNING] No files matching the pattern '{cfg['files_glob_pattern']}' were found "
            f"(in {cfg['files_search_dir']}).",
            file=sys.stderr,
        )
    return files


# --------------------------------------------------------------------------
# 1) ROBUST JSON EXTRACTION
# --------------------------------------------------------------------------

def _try_load(text: str):
    """Tries to load the text as JSON (with trailing comma and {{ }} fixes)."""
    candidates = [text, re.sub(r",\s*([}\]])", r"\1", text)]
    if "{{" in text or "}}" in text:
        un = text.replace("{{", "{").replace("}}", "}")
        candidates += [un, re.sub(r",\s*([}\]])", r"\1", un)]
    for c in candidates:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def extract_json(raw):
    """Extracts the JSON dict containing 'errors' from raw LLM output (which may contain
    markdown fences and leading/trailing commentary). Returns None if not found."""
    if isinstance(raw, dict):
        return raw if "errors" in raw else None
    if not isinstance(raw, str) or not raw.strip():
        return None

    text = re.sub(r"```(?:json)?", "", raw).strip()

    data = _try_load(text)
    if isinstance(data, dict) and "errors" in data:
        return data

    # Try decoding a JSON object starting at each '{' position in the text
    decoder = json.JSONDecoder()
    tries = 0
    for m in re.finditer(r"\{", text):
        tries += 1
        if tries > 60:
            break
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "errors" in obj:
            return obj

    # Last resort: try a repaired load of the span between the first '{' and the last '}'
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        data = _try_load(text[first:last + 1])
        if isinstance(data, dict) and "errors" in data:
            return data
    return None


# --------------------------------------------------------------------------
# 2) NORMALIZATION HELPERS
# --------------------------------------------------------------------------

def _norm_id(x):
    if isinstance(x, dict):
        x = x.get("id", x.get("finding_id", ""))
    return str(x).strip().upper() if x is not None else ""


def _norm_significance(s):
    if not isinstance(s, str):
        return None
    s = re.sub(r"[\s\-]+", "_", s.strip().lower())
    if s in SIGNIFICANCE_LEVELS:
        return s
    if s.startswith("not_actionable"):
        return "not_actionable_not_urgent"
    if s.startswith("actionable"):
        return "actionable_not_urgent"
    if s.startswith("urgent"):
        return "urgent"
    if s.startswith("benign"):
        return "benign_expected"
    return None


def _norm_severity(s):
    if not isinstance(s, str):
        return None
    s = s.strip().lower()
    if s.startswith("insignif") or s.startswith("neglig"):
        return "negligible"
    if s.startswith("signif"):
        return "significant"
    return None


def _norm_error_types(v):
    """error_types may be a list, an 'a|b' string, or a single string."""
    if v is None:
        return []
    items = v if isinstance(v, list) else re.split(r"[|,;]", str(v))
    out = []
    for it in items:
        t = str(it).strip().lower()
        if t.startswith("temporal"):
            t = "temporal"
        if t in ERROR_TYPES and t not in out:
            out.append(t)
    return out


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


# --------------------------------------------------------------------------
# 3) CONVERTING NEW FRAMEWORK OUTPUT TO NUMBERS
# --------------------------------------------------------------------------

def parse_framework_output(raw):
    """Converts raw LLM output into a metric dict. Returns None for invalid output."""
    data = extract_json(raw)
    if data is None:
        return None
    errors = data.get("errors")
    if not isinstance(errors, dict):
        return None
    if not any(k in errors for k in ("false_findings", "missing_findings", "attribute_errors")):
        return None

    # --- finding lists ---
    ref_map, pred_map = {}, {}
    for f in _as_list(data.get("reference_findings")):
        if isinstance(f, dict):
            ref_map[_norm_id(f)] = _norm_significance(f.get("clinical_significance"))
    for f in _as_list(data.get("predicted_findings")):
        if isinstance(f, dict):
            pred_map[_norm_id(f)] = _norm_significance(f.get("clinical_significance"))

    # --- matches ---
    matched_pairs = set()
    for m in _as_list(data.get("matched_findings")):
        if isinstance(m, dict):
            r, p = _norm_id(m.get("ref_id")), _norm_id(m.get("pred_id"))
            if r and p:
                matched_pairs.add((r, p))

    # --- false / missing ---
    if RECOMPUTE_FROM_MATCHES and ref_map and pred_map:
        matched_r = {r for r, _ in matched_pairs}
        matched_p = {p for _, p in matched_pairs}
        missing_ids = set(ref_map) - matched_r
        false_ids = set(pred_map) - matched_p
    else:
        missing_ids = {_norm_id(x) for x in _as_list(errors.get("missing_findings"))} - {""}
        false_ids = {_norm_id(x) for x in _as_list(errors.get("false_findings"))} - {""}
        # if finding lists exist, filter out hallucinated IDs
        if ref_map:
            missing_ids &= set(ref_map)
        if pred_map:
            false_ids &= set(pred_map)

    # --- matched REFERENCE IDs (unique) ---
    # Even if a reference matches more than one prediction, it is counted ONCE;
    # therefore matched_total can be less than or equal to n_matched_pairs.
    matched_ref_ids = {r for r, _ in matched_pairs}
    if ref_map:
        matched_ref_ids &= set(ref_map)  # drop IDs not present in the finding list

    # --- matched PREDICTED IDs (unique) ---
    # Symmetrically: even if a prediction matches more than one reference, it is counted ONCE.
    matched_pred_ids = {p for _, p in matched_pairs}
    if pred_map:
        matched_pred_ids &= set(pred_map)  # drop IDs not present in the finding list

    row = {c: 0.0 for c in REFERENCE_COLUMNS}
    row["n_reference_findings"] = len(ref_map)
    row["n_predicted_findings"] = len(pred_map)
    row["n_matched_pairs"] = len(matched_pairs)

    # --- weighted reference / predicted (over all findings) ---
    for _id, lv in ref_map.items():
        if lv:
            row["weighted_reference"] += CLINICAL_WEIGHTS[lv]
    for _id, lv in pred_map.items():
        if lv:
            row["weighted_predicted"] += CLINICAL_WEIGHTS[lv]

    row["matched_total"] = len(matched_ref_ids)
    row["matched_predicted_total"] = len(matched_pred_ids)
    row["false_total"] = len(false_ids)
    row["missing_total"] = len(missing_ids)

    # --- Per-level + weighted scores ---
    for ids, prefix, mp, wkey in (
        (matched_ref_ids,  "matched",           ref_map,  "weighted_matched"),
        (matched_pred_ids, "matched_predicted", pred_map, "weighted_matched_predicted"),
        (false_ids,        "false",             pred_map, "weighted_false"),
        (missing_ids,      "missing",           ref_map,  "weighted_missing"),
    ):
        for i in ids:
            lv = mp.get(i)
            if lv:
                row[f"{prefix}_{lv}"] += 1
                row[wkey] += CLINICAL_WEIGHTS[lv]

    row["weighted_false_missing"] = row["weighted_false"] + row["weighted_missing"]

    # --- attribute errors (each entry is one error) ---
    for ae in _as_list(errors.get("attribute_errors")):
        if not isinstance(ae, dict):
            continue
        row["attr_total"] += 1
        sev = _norm_severity(ae.get("severity"))
        if sev:
            row[f"attr_total_{sev}"] += 1
        for t in _norm_error_types(ae.get("error_types", ae.get("error_type"))):
            row[f"attr_{t}_total"] += 1
            if sev:
                row[f"attr_{t}_{sev}"] += 1

    row["total_errors"] = row["false_total"] + row["missing_total"] + row["attr_total"]
    return row


def parse_record(rec, field):
    raw = rec.get(field, "") if isinstance(rec, dict) else ""
    return parse_framework_output(raw)


# --------------------------------------------------------------------------
# 4) DATA LOADING
# --------------------------------------------------------------------------

def _load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):  # may be wrapped, e.g. {"results": [...]}
        for v in data.values():
            if isinstance(v, list):
                return v
        return []
    return data


def _records_to_df(records, field):
    """Converts records to a DataFrame; rows that fail to parse become NaN.
    Second return value: number of failed parses."""
    rows, failed = [], 0
    for rec in records:
        parsed = parse_record(rec, field)
        if parsed is None:
            failed += 1
            rows.append({c: np.nan for c in REFERENCE_COLUMNS})
        else:
            rows.append(parsed)
    return pd.DataFrame(rows, columns=REFERENCE_COLUMNS), failed


def load_reference_mean_dataframe(paths, field):
    """Parses the run files and returns the per-sample mean (skipping NaNs).
    Returns: (ref_df, summary_rows)"""
    per_run, summary = [], []
    for p in tqdm(paths, desc="Reading reference runs", unit="file"):
        try:
            records = _load_records(p)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Could not read reference run ({os.path.basename(p)}): {e}", file=sys.stderr)
            continue
        df, failed = _records_to_df(records, field)
        per_run.append(df)
        summary.append({"source": os.path.basename(p), "type": "reference_run",
                        "n_records": len(records), "n_parse_failed": failed})
        if failed:
            print(f"[WARNING] {os.path.basename(p)}: {failed}/{len(records)} records could not be parsed.",
                  file=sys.stderr)

    if not per_run:
        return pd.DataFrame(columns=REFERENCE_COLUMNS), summary

    lengths = {len(d) for d in per_run}
    n = min(lengths)
    if len(lengths) > 1:
        print(f"[WARNING] Run files have different record counts {sorted(lengths)}; "
              f"the first {n} records will be used.", file=sys.stderr)

    stacked = np.stack([d.iloc[:n].to_numpy(dtype=float) for d in per_run])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # if all runs are NaN
        mean = np.nanmean(stacked, axis=0)
    return pd.DataFrame(mean, columns=REFERENCE_COLUMNS), summary


def load_llm_dataframe(json_path, ref_df, field):
    """Returns: (llm_df, n_parse_failed, n_records). llm_df has the same length as ref_df
    (if records are missing, the remaining rows are NaN)."""
    records = _load_records(json_path)
    n = min(len(records), len(ref_df))
    if len(records) != len(ref_df):
        print(f"[WARNING] {os.path.basename(json_path)}: record count ({len(records)}) "
              f"does not match the reference ({len(ref_df)}); the first {n} records will be used.",
              file=sys.stderr)

    llm_df, failed = _records_to_df(records[:n], field)
    llm_df = llm_df.reindex(range(len(ref_df)))  # missing rows become NaN
    return llm_df, failed, n


# --------------------------------------------------------------------------
# 5) CORRELATION COMPUTATION (KENDALL ONLY)
# --------------------------------------------------------------------------

def _kendall_loop(xb, yb):
    """Kendall tau for (B, n) matrices, row by row (scipy)."""
    out = np.full(xb.shape[0], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b in range(xb.shape[0]):
            xr, yr = xb[b], yb[b]
            if np.all(xr == xr[0]) or np.all(yr == yr[0]):
                continue
            out[b] = stats.kendalltau(xr, yr)[0]
    return out


def _ci(samples):
    """Percentile bootstrap CI; (nan, nan) if there are no valid samples."""
    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return np.nan, np.nan
    alpha = (100.0 - CI_LEVEL) / 2.0
    lo, hi = np.percentile(samples, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def _valid_pairs(x, y):
    """Drops NaN pairs. Returns (x, y) or None if there is not enough data / zero variance."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    return x, y


def kendall_corr(x, y):
    """Kendall tau point estimate + p. Returns (nan, nan) if there is not enough data or
    variance is zero."""
    pair = _valid_pairs(x, y)
    if pair is None:
        return np.nan, np.nan
    try:
        res = stats.kendalltau(*pair)
        return float(res[0]), float(res[1])
    except Exception as e:  # an unexpected numerical error should not stop the whole analysis
        print(f"[WARNING] Could not compute kendall: {e}", file=sys.stderr)
        return np.nan, np.nan


def bootstrap_kendall_ci(x, y, rng, n_boot=N_BOOTSTRAP):
    """Percentile CI at CI_LEVEL% for Kendall tau, using n_boot resamples
    (with replacement) over the valid (non-NaN) pairs. Returns (lo, hi)."""
    if not BOOTSTRAP_KENDALL:
        return np.nan, np.nan
    pair = _valid_pairs(x, y)
    if pair is None:
        return np.nan, np.nan
    x, y = pair
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))   # (B, n) with replacement
    return _ci(_kendall_loop(x[idx], y[idx]))


def _safe_nanmean(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else np.nan


RESULT_COLUMNS = ["analysis", "llm", "role", "category", "n_samples", "n_llm_parse_failed",
                  "n_used", "reference_mean", "llm_mean",
                  "kendall_tau", "kendall_ci_low", "kendall_ci_high", "kendall_p"]


def compute_results(analysis_name, cfg):
    """Runs the correlation analysis for a single config.
    Returns: (result_df, summary_df)"""
    reference_files = discover_reference_files(cfg)
    if not reference_files:
        return pd.DataFrame(columns=RESULT_COLUMNS), pd.DataFrame()

    llm_files = discover_llm_files(cfg, exclude=reference_files)

    ref_df, summary = load_reference_mean_dataframe(reference_files, REFERENCE_PARSED_FIELD)
    if ref_df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS), pd.DataFrame(summary)

    # Each analysis gets its own RNG from the same seed, so results do not depend
    # on which analyses are run or in what order.
    rng = np.random.default_rng(RANDOM_SEED)

    all_rows = []
    for llm_name, path in tqdm(llm_files.items(), desc=f"LLMs [{analysis_name}]", unit="llm"):
        if not os.path.exists(path):
            print(f"[WARNING] File not found, skipped: {path}", file=sys.stderr)
            continue
        try:
            llm_df, failed, n_rec = load_llm_dataframe(path, ref_df, LLM_PARSED_FIELD)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Could not read {os.path.basename(path)}: {e}", file=sys.stderr)
            summary.append({"source": os.path.basename(path), "type": "llm",
                            "n_records": 0, "n_parse_failed": np.nan})
            continue

        summary.append({"source": os.path.basename(path), "type": "llm",
                        "n_records": n_rec, "n_parse_failed": failed})
        if failed:
            print(f"[WARNING] {llm_name}: {failed}/{n_rec} records could not be parsed "
                  f"(marked as NaN).", file=sys.stderr)

        for col in tqdm(REFERENCE_COLUMNS, desc=f"  {llm_name[:40]}",
                        unit="metric", leave=False):
            ref_vals = ref_df[col].astype(float).to_numpy()
            llm_vals = llm_df[col].astype(float).to_numpy()
            n_used = int((~(np.isnan(ref_vals) | np.isnan(llm_vals))).sum())

            kt, kp = kendall_corr(ref_vals, llm_vals)
            k_lo, k_hi = bootstrap_kendall_ci(ref_vals, llm_vals, rng)

            all_rows.append({
                "analysis": analysis_name,
                "llm": llm_name, "role": ROLE, "category": DISPLAY_NAMES[col],
                "n_samples": len(ref_df), "n_llm_parse_failed": failed, "n_used": n_used,
                "reference_mean": _safe_nanmean(ref_vals),
                "llm_mean": _safe_nanmean(llm_vals),
                "kendall_tau": kt, "kendall_ci_low": k_lo, "kendall_ci_high": k_hi,
                "kendall_p": kp,
            })

    return pd.DataFrame(all_rows, columns=RESULT_COLUMNS), pd.DataFrame(summary)


# --------------------------------------------------------------------------
# 6) MAIN EXECUTION
# --------------------------------------------------------------------------

def run_analysis(analysis_name, cfg):
    print(f"\n{'=' * 78}\nANALYSIS: {analysis_name}\n{'=' * 78}")
    result_df, summary_df = compute_results(analysis_name, cfg)

    if result_df.empty:
        print(f"[{analysis_name}] No files could be processed. "
              f"Check 'files_search_dir' / glob patterns in ANALYSIS_CONFIGS.")
        return False

    for out_path in (cfg["output_csv"], cfg["output_xlsx"]):
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    result_df.to_csv(cfg["output_csv"], index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(cfg["output_xlsx"]) as writer:
        result_df.to_excel(writer, sheet_name="correlations", index=False)
        summary_df.to_excel(writer, sheet_name="parse_summary", index=False)

    print(f"Saved: {cfg['output_csv']}")
    print(f"Saved: {cfg['output_xlsx']}")
    print(result_df.head(20))
    print("\nParse summary:")
    print(summary_df.to_string(index=False))
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    selected = argv or list(ANALYSIS_CONFIGS)

    unknown = [a for a in selected if a not in ANALYSIS_CONFIGS]
    if unknown:
        print(f"[ERROR] Unknown analysis name(s): {unknown}. "
              f"Available: {list(ANALYSIS_CONFIGS)}", file=sys.stderr)
        sys.exit(1)

    status = {}
    for name in selected:
        status[name] = run_analysis(name, ANALYSIS_CONFIGS[name])

    print(f"\n{'=' * 78}\nSUMMARY")
    for name, ok in status.items():
        print(f"  {name:<20} {'OK' if ok else 'NO OUTPUT'}")


if __name__ == "__main__":
    main()