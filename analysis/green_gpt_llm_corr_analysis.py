"""
green_gpt_llm_corr_analysis.py

Computes Kendall correlations between the pre-parsed error counts stored in
the GREEN output files produced for different LLMs and the mean of the
reference runs.

All dataset-specific settings (file patterns, search directories, reference
runs, output paths) live in ANALYSIS_CONFIGS. A single run processes every
analysis defined there (e.g. "green_rexval" and "green_mrrate").

Parsing is not done here: the error counts are read directly from the
pre-parsed fields saved in each record (e.g. "llm_cat1_significant",
"llm_avg_total_errors", "llm_matched_findings").

Missing / invalid values are not counted as 0; that sample becomes NaN and is
excluded from the correlation.

For each correlation, 95% confidence intervals (percentile method) are
computed with 1,000 bootstrap resamples (sampling with replacement).
"""

import json
import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm


# --------------------------------------------------------------------------
# 1) SETTINGS
# --------------------------------------------------------------------------

OUTPUT_DIR = "GREEN_CORR_RESULTS"

ANALYSIS_CONFIGS = {
    "green_rexval": dict(
        files_search_dir=r"../outputs/rref___green___rexval___65536",
        files_suffix="___custom_single_prompt___green_rexval___rexval_error_statistics.json",
        reference_runs_glob="gpt_5_6_sol-no_reasoning___green___rexval___run_*.json",
        output_csv=os.path.join(OUTPUT_DIR, "green_rexval_gpt_llm_correlation_results.csv"),
        output_xlsx=os.path.join(OUTPUT_DIR, "green_rexval_gpt_llm_correlation_results.xlsx"),
    ),
    "green_mrrate": dict(
        files_search_dir=r"../outputs/rref___green___mr_rate___65536",
        files_suffix="___custom_single_prompt___green_rexval___mr_rate_reference_candidate_pairs_jaccard_0_50.json",
        reference_runs_glob="gpt_5_6_sol-no_reasoning___green___mr_rate___run_*.json",
        output_csv=os.path.join(OUTPUT_DIR, "green_mrrate_gpt_llm_correlation_results.csv"),
        output_xlsx=os.path.join(OUTPUT_DIR, "green_mrrate_gpt_llm_correlation_results.xlsx"),
    ),
}

# Field prefixes (same for all analyses)
REFERENCE_FIELD_PREFIX = "llm_"
LLM_FIELD_PREFIX = "llm_"

ROLE = "candidate"

# Bootstrap settings
N_BOOTSTRAP = 1000      # number of resamples with replacement
CI_LEVEL = 95           # confidence level (%)
RANDOM_SEED = 42        # for reproducibility (each analysis starts from this seed)

CAT_LETTERS = ["cat1", "cat2", "cat3", "cat4", "cat5", "cat6"]
SUFFIXES = ["significant", "insignificant", "total"]

REFERENCE_COLUMNS = (
    [f"{c}_{s}" for s in SUFFIXES for c in CAT_LETTERS]
    + ["avg_total_significant", "avg_total_insignificant", "avg_total_errors"]
    + ["matched_findings"]
)

REQUIRED_COLUMNS = [c for c in REFERENCE_COLUMNS if c != "matched_findings"]

CAT_NAMES = {
    "cat1": "False report of a finding in the candidate",
    "cat2": "Missing a finding present in the reference",
    "cat3": "Misidentification of a finding's anatomic location/position",
    "cat4": "Misassessment of the severity of a finding",
    "cat5": "Mentioning a comparison that isn't in the reference",
    "cat6": "Omitting a comparison detailing a change from a prior study",
}


def category_display_name(column_name: str) -> str:
    if column_name == "matched_findings":
        return "Matched Findings"
    if column_name.startswith("avg_total_significant"):
        return "Total Significant"
    if column_name.startswith("avg_total_insignificant"):
        return "Total Insignificant"
    if column_name.startswith("avg_total_errors"):
        return "Total Errors"
    for cat in CAT_NAMES:
        if column_name == f"{cat}_significant":
            return f"Significant: {cat}"
        if column_name == f"{cat}_insignificant":
            return f"Insignificant: {cat}"
        if column_name == f"{cat}_total":
            return f"Total: {cat}"
    return column_name


# --------------------------------------------------------------------------
# 2) FILE DISCOVERY (per analysis)
# --------------------------------------------------------------------------

def discover_llm_files(cfg):
    """Returns {model_name: path} for the LLM files of one analysis."""
    search_dir = cfg["files_search_dir"]
    suffix = cfg["files_suffix"]
    pattern = cfg.get("files_glob_pattern", f"*{suffix}")

    files = {}
    for path in sorted(glob.glob(os.path.join(search_dir, pattern))):
        basename = os.path.basename(path)
        if basename.endswith(suffix):
            model_name = basename[: -len(suffix)]
        else:
            model_name = os.path.splitext(basename)[0]
        files[model_name] = path

    if not files:
        print(f"[WARNING] No files matching '{pattern}' were found (in {search_dir}).",
              file=sys.stderr)
    return files


def discover_reference_files(cfg):
    search_dir = cfg["files_search_dir"]
    pattern = cfg["reference_runs_glob"]
    files = sorted(glob.glob(os.path.join(search_dir, pattern)))
    if not files:
        print(f"[WARNING] No reference run files matching '{pattern}' were found "
              f"(in {search_dir}).", file=sys.stderr)
    return files


# --------------------------------------------------------------------------
# 3) READING PRE-PARSED ERROR COUNTS
# --------------------------------------------------------------------------

def _to_float(value):
    """Converts a stored value to float; returns NaN if missing/invalid."""
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def read_parsed_errors(rec, prefix):
    """Reads the pre-parsed error counts from a record.
    Returns None if the record is invalid or any required field is missing
    (so that the sample is marked NaN instead of being silently counted as 0)."""
    if not isinstance(rec, dict):
        return None

    result = {col: _to_float(rec.get(f"{prefix}{col}")) for col in REFERENCE_COLUMNS}

    if any(np.isnan(result[col]) for col in REQUIRED_COLUMNS):
        return None
    return result


# --------------------------------------------------------------------------
# 4) DATA LOADING
# --------------------------------------------------------------------------

def _load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return v
        return []
    return data


def _records_to_df(records, prefix):
    """Rows with missing/invalid values become NaN. Returns: (df, n_failed)."""
    rows, failed = [], 0
    for rec in records:
        parsed = read_parsed_errors(rec, prefix)
        if parsed is None:
            failed += 1
            rows.append({c: np.nan for c in REFERENCE_COLUMNS})
        else:
            rows.append(parsed)
    return pd.DataFrame(rows, columns=REFERENCE_COLUMNS), failed


def load_reference_mean_dataframe(paths, prefix):
    """Per-sample mean across runs (NaNs are skipped).
    Returns: (ref_df, summary_rows)"""
    per_run, summary = [], []
    for p in paths:
        try:
            records = _load_records(p)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Could not read reference run ({os.path.basename(p)}): {e}", file=sys.stderr)
            continue
        df, failed = _records_to_df(records, prefix)
        per_run.append(df)
        summary.append({"source": os.path.basename(p), "type": "reference_run",
                        "n_records": len(records), "n_parse_failed": failed})
        if failed:
            print(f"[WARNING] {os.path.basename(p)}: {failed}/{len(records)} records have missing/invalid values.",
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
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(stacked, axis=0)
    return pd.DataFrame(mean, columns=REFERENCE_COLUMNS), summary


def load_llm_dataframe(json_path, ref_df, prefix):
    """Returns: (llm_df, n_parse_failed, n_records). llm_df has the same length as ref_df."""
    records = _load_records(json_path)
    n = min(len(records), len(ref_df))
    if len(records) != len(ref_df):
        print(f"[WARNING] {os.path.basename(json_path)}: record count ({len(records)}) "
              f"differs from the reference ({len(ref_df)}); the first {n} records will be used.",
              file=sys.stderr)

    llm_df, failed = _records_to_df(records[:n], prefix)
    llm_df = llm_df.reindex(range(len(ref_df)))
    return llm_df, failed, n


# --------------------------------------------------------------------------
# 5) CORRELATION COMPUTATION
# --------------------------------------------------------------------------

def safe_kendall(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan
    try:
        res = stats.kendalltau(x, y)
        return float(res[0]), float(res[1])
    except Exception as e:
        print(f"[WARNING] Could not compute kendall: {e}", file=sys.stderr)
        return np.nan, np.nan


def bootstrap_ci(x, y, rng, n_boot=N_BOOTSTRAP, ci_level=CI_LEVEL):
    """Bootstrap (resampling with replacement) confidence interval at
    ci_level% for Kendall's tau (percentile method).
    Returns: (lo, hi)"""
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan

    alpha = (100.0 - ci_level) / 2.0
    idx = rng.integers(0, n, size=(n_boot, n))   # sampling with replacement
    xs, ys = x[idx], y[idx]

    kendall_b = np.full(n_boot, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b in range(n_boot):
            if np.all(xs[b] == xs[b, 0]) or np.all(ys[b] == ys[b, 0]):
                continue
            kendall_b[b] = stats.kendalltau(xs[b], ys[b])[0]

    kendall_b = kendall_b[~np.isnan(kendall_b)]
    if len(kendall_b) == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(kendall_b, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def _safe_nanmean(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else np.nan


RESULT_COLUMNS = ["analysis", "llm", "role", "category", "n_samples", "n_llm_parse_failed", "n_used",
                  "reference_mean", "llm_mean",
                  "kendall_tau", "kendall_p", "kendall_ci_low", "kendall_ci_high"]


def compute_results(analysis_name, cfg):
    """Runs one analysis. Returns: (result_df, summary_df)."""
    llm_files = discover_llm_files(cfg)
    reference_files = discover_reference_files(cfg)

    if not reference_files:
        return pd.DataFrame(columns=RESULT_COLUMNS), pd.DataFrame()

    ref_df, summary = load_reference_mean_dataframe(reference_files, REFERENCE_FIELD_PREFIX)
    if ref_df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS), pd.DataFrame(summary)

    # Same seed for every analysis -> results don't depend on the order of analyses
    rng = np.random.default_rng(RANDOM_SEED)

    # Overall tqdm progress bar (LLM x category)
    n_existing = sum(1 for p in llm_files.values() if os.path.exists(p))
    pbar = tqdm(total=n_existing * len(REFERENCE_COLUMNS),
                desc=f"[{analysis_name}] Kendall + bootstrap CI", unit="category")

    all_rows = []
    for llm_name, path in llm_files.items():
        if not os.path.exists(path):
            print(f"[WARNING] File not found, skipped: {path}", file=sys.stderr)
            continue
        try:
            llm_df, failed, n_rec = load_llm_dataframe(path, ref_df, LLM_FIELD_PREFIX)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Could not read {os.path.basename(path)}: {e}", file=sys.stderr)
            summary.append({"source": os.path.basename(path), "type": "llm",
                            "n_records": 0, "n_parse_failed": np.nan})
            pbar.update(len(REFERENCE_COLUMNS))
            continue

        summary.append({"source": os.path.basename(path), "type": "llm",
                        "n_records": n_rec, "n_parse_failed": failed})
        if failed:
            tqdm.write(f"[WARNING] [{analysis_name}] {llm_name}: {failed}/{n_rec} records have "
                       f"missing/invalid values (marked as NaN).", file=sys.stderr)

        for col in REFERENCE_COLUMNS:
            pbar.set_postfix_str(f"{llm_name} | {col}")

            ref_vals = ref_df[col].astype(float).to_numpy()
            llm_vals = llm_df[col].astype(float).to_numpy()
            n_used = int((~(np.isnan(ref_vals) | np.isnan(llm_vals))).sum())

            kt, kp = safe_kendall(ref_vals, llm_vals)
            ci_low, ci_high = bootstrap_ci(ref_vals, llm_vals, rng)

            all_rows.append({
                "analysis": analysis_name,
                "llm": llm_name, "role": ROLE, "category": category_display_name(col),
                "n_samples": len(ref_df), "n_llm_parse_failed": failed, "n_used": n_used,
                "reference_mean": _safe_nanmean(ref_vals),
                "llm_mean": _safe_nanmean(llm_vals),
                "kendall_tau": kt, "kendall_p": kp,
                "kendall_ci_low": ci_low, "kendall_ci_high": ci_high,
            })
            pbar.update(1)

    pbar.close()
    return pd.DataFrame(all_rows, columns=RESULT_COLUMNS), pd.DataFrame(summary)


# --------------------------------------------------------------------------
# 6) MAIN
# --------------------------------------------------------------------------

def run_analysis(analysis_name, cfg):
    print(f"\n{'=' * 70}\n=== Analysis: {analysis_name}\n{'=' * 70}")
    result_df, summary_df = compute_results(analysis_name, cfg)

    if result_df.empty:
        print(f"[{analysis_name}] No files could be processed. "
              f"Check the paths in ANALYSIS_CONFIGS['{analysis_name}'].")
        return

    for key in ("output_csv", "output_xlsx"):
        out_dir = os.path.dirname(cfg[key])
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


def main():
    for analysis_name, cfg in ANALYSIS_CONFIGS.items():
        run_analysis(analysis_name, cfg)


if __name__ == "__main__":
    main()