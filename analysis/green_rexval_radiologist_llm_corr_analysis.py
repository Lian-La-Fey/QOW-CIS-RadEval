# -*- coding: utf-8 -*-
"""
green_rexval_radiologist_llm_corr_analysis.py

Reads the "rexval_error_statistics.json" files produced for different LLMs
and computes the Kendall tau correlation between the reference columns
already present in each file (cat1_significant, ..., avg_total_errors)
and the LLM columns (llm_cat1_significant, ..., llm_avg_total_errors).

If a record's LLM value is missing (field absent, null, or not numeric) it is
NOT counted as 0; it becomes NaN and is excluded from the correlation. 
Records in which every llm_* field is missing are reported as "n_llm_missing".

For each correlation, a 95% confidence interval is computed with 1,000
bootstrap resamples with replacement (percentile method).
"""

import json
import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

# --------------------------------------------------------------------------
# 1) SETTINGS
# --------------------------------------------------------------------------

_SUFFIX = "___custom_single_prompt___green_rexval___rexval_error_statistics.json"
FILES_GLOB_PATTERN = "*" + _SUFFIX
FILES_SEARCH_DIR = r"../outputs/rref___green___rexval___65536"

FILES = {}
for _path in sorted(glob.glob(os.path.join(FILES_SEARCH_DIR, FILES_GLOB_PATTERN))):
    _basename = os.path.basename(_path)
    if _basename.endswith(_SUFFIX):
        _model_name = _basename[: -len(_SUFFIX)]
    else:
        _model_name = os.path.splitext(_basename)[0]
    FILES[_model_name] = _path

if not FILES:
    print(
        f"[WARNING] No files matching '{FILES_GLOB_PATTERN}' were found "
        f"(in {FILES_SEARCH_DIR}).",
        file=sys.stderr,
    )

OUTPUT_DIR = "GREEN_CORR_RESULTS"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "green_rexval_radiologist_llm_correlation_results.csv")
OUTPUT_XLSX = os.path.join(OUTPUT_DIR, "green_rexval_radiologist_llm_correlation_results.xlsx")

ROLE = "candidate"

# Bootstrap settings
N_BOOT = 1000          # number of resamples with replacement
CI_LEVEL = 0.95        # confidence level
BOOTSTRAP_SEED = 42    # for reproducibility

CAT_LETTERS = ["cat1", "cat2", "cat3", "cat4", "cat5", "cat6"]
SUFFIXES = ["significant", "insignificant", "total"]

REFERENCE_COLUMNS = (
    [f"{c}_{s}" for s in SUFFIXES for c in CAT_LETTERS]
    + ["avg_total_significant", "avg_total_insignificant", "avg_total_errors"]
)
LLM_PREFIX = "llm_"
LLM_COLUMNS = [f"{LLM_PREFIX}{c}" for c in REFERENCE_COLUMNS]

CAT_NAMES = {
    "cat1": "False report of a finding in the candidate",
    "cat2": "Missing a finding present in the reference",
    "cat3": "Misidentification of a finding's anatomic location/position",
    "cat4": "Misassessment of the severity of a finding",
    "cat5": "Mentioning a comparison that isn't in the reference",
    "cat6": "Omitting a comparison detailing a change from a prior study",
}


def category_display_name(column_name: str) -> str:
    if column_name == "avg_total_significant":
        return "Total Significant"
    if column_name == "avg_total_insignificant":
        return "Total Insignificant"
    if column_name == "avg_total_errors":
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
# 2) DATA LOADING
# --------------------------------------------------------------------------

def load_llm_dataframe(json_path: str):
    """Returns: (df, n_records, n_llm_missing).

    df contains the REFERENCE_COLUMNS and LLM_COLUMNS columns. Missing, null
    or non-numeric values become NaN. n_llm_missing is the number of records
    in which ALL llm_* fields are NaN (i.e. the LLM output was never parsed).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if isinstance(records, dict):  # may be wrapped, e.g. {"results": [...]}
        records = next((v for v in records.values() if isinstance(v, list)), [])

    wanted = REFERENCE_COLUMNS + LLM_COLUMNS
    df = pd.DataFrame.from_records(
        [{col: rec.get(col, np.nan) for col in wanted} for rec in records],
        columns=wanted,
    )
    # safely convert null / string / empty values to numbers (unconvertible -> NaN)
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)

    n_missing = int(df[LLM_COLUMNS].isna().all(axis=1).sum())
    return df, len(records), n_missing


# --------------------------------------------------------------------------
# 3) CORRELATION COMPUTATION
# --------------------------------------------------------------------------

def _clean_pair(x: np.ndarray, y: np.ndarray):
    mask = ~(np.isnan(x) | np.isnan(y))
    return x[mask], y[mask]


def _is_degenerate(x: np.ndarray, y: np.ndarray) -> bool:
    return len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0])


def safe_kendall(x: np.ndarray, y: np.ndarray):
    """Returns (tau, p). Returns (nan, nan) if there is too little data or
    zero variance."""
    x, y = _clean_pair(x, y)
    if _is_degenerate(x, y):
        return np.nan, np.nan
    try:
        res = stats.kendalltau(x, y)
        return float(res[0]), float(res[1])
    except Exception as e:
        tqdm.write(f"[WARNING] Could not compute kendall: {e}", file=sys.stderr)
        return np.nan, np.nan


def bootstrap_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                 n_boot: int = N_BOOT, level: float = CI_LEVEL):
    """Computes a percentile bootstrap confidence interval for Kendall tau
    using resampling with replacement.

    Resamples with zero variance are skipped. If there is too little data,
    both bounds are NaN.
    Returns: (low, high)
    """
    x, y = _clean_pair(x, y)
    n = len(x)
    if _is_degenerate(x, y):
        return np.nan, np.nan

    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.full(n_boot, np.nan)

    for b in range(n_boot):
        xb, yb = x[idx[b]], y[idx[b]]
        if np.all(xb == xb[0]) or np.all(yb == yb[0]):
            continue  # zero variance -> skip this resample (stays NaN)
        try:
            boot[b] = stats.kendalltau(xb, yb)[0]
        except Exception:
            continue

    boot = boot[~np.isnan(boot)]
    if len(boot) == 0:
        return np.nan, np.nan

    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi)


def _safe_nanmean(a: np.ndarray):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else np.nan


def compute_results():
    columns = [
        "llm", "role", "category",
        "n_samples", "n_llm_missing", "n_used",
        "reference_mean", "llm_mean",
        "kendall_tau", "kendall_p", "kendall_ci_low", "kendall_ci_high",
    ]
    all_rows, summary = [], []

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    valid_files = {k: v for k, v in FILES.items() if os.path.exists(v)}
    total_steps = len(valid_files) * len(REFERENCE_COLUMNS)
    pbar = tqdm(total=total_steps, desc="Kendall + bootstrap", unit="column")

    for llm_name, path in FILES.items():
        if not os.path.exists(path):
            tqdm.write(f"[WARNING] File not found, skipped: {path}", file=sys.stderr)
            continue

        try:
            df, n_records, n_missing = load_llm_dataframe(path)
        except (OSError, json.JSONDecodeError) as e:
            tqdm.write(f"[WARNING] Could not read {os.path.basename(path)}: {e}", file=sys.stderr)
            summary.append({"llm": llm_name, "source": os.path.basename(path),
                            "n_records": 0, "n_llm_missing": np.nan})
            pbar.update(len(REFERENCE_COLUMNS))
            continue

        summary.append({"llm": llm_name, "source": os.path.basename(path),
                        "n_records": n_records, "n_llm_missing": n_missing})
        if n_missing:
            tqdm.write(f"[WARNING] {llm_name}: {n_missing}/{n_records} records have no llm_* "
                       f"values (marked as NaN).", file=sys.stderr)

        for col in REFERENCE_COLUMNS:
            pbar.set_postfix_str(f"{llm_name} | {col}")

            ref_vals = df[col].to_numpy()
            llm_vals = df[f"{LLM_PREFIX}{col}"].to_numpy()
            n_used = int((~(np.isnan(ref_vals) | np.isnan(llm_vals))).sum())

            kendall_tau, kendall_p = safe_kendall(ref_vals, llm_vals)
            ci_low, ci_high = bootstrap_ci(ref_vals, llm_vals, rng)

            all_rows.append({
                "llm": llm_name,
                "role": ROLE,
                "category": category_display_name(col),
                "n_samples": n_records,
                "n_llm_missing": n_missing,
                "n_used": n_used,
                "reference_mean": _safe_nanmean(ref_vals),
                "llm_mean": _safe_nanmean(llm_vals),
                "kendall_tau": kendall_tau, "kendall_p": kendall_p,
                "kendall_ci_low": ci_low, "kendall_ci_high": ci_high,
            })
            pbar.update(1)

    pbar.close()
    return pd.DataFrame(all_rows, columns=columns), pd.DataFrame(summary)


# --------------------------------------------------------------------------
# 4) MAIN
# --------------------------------------------------------------------------

def main():
    result_df, summary_df = compute_results()

    if result_df.empty:
        print("No files could be processed. Check the paths in the FILES dictionary.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        result_df.to_excel(writer, sheet_name="correlations", index=False)
        summary_df.to_excel(writer, sheet_name="parse_summary", index=False)

    print(f"Saved: {OUTPUT_CSV}")
    print(result_df.head(20))
    print("\nMissing LLM value summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()