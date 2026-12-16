"""
parse_green_results.py

Extracts the error counts from the "llm_custom_raw" field of each record
in the rexval_error_statistics.json files and adds the llm_* keys to the record
(see src/rref/utils/green_parser.py for the key list).

The results are written back to the input file in place.
For records that cannot be parsed, all llm_* fields are set to null (None); 0 is never written.
"""

import glob
import json
import os
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rref.utils.green_parser import LLM_KEYS, _clean_nan, parse_llm_counts

FILES_GLOB_PATTERN = "*___green*___*.json"

def process_file(in_path: str):
    with open(in_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    wrapper_key = None
    if isinstance(records, dict):
        wrapper_key = next((k for k, v in records.items() if isinstance(v, list)), None)
        if wrapper_key is None:
            raise ValueError("Could not find a record list in the JSON object")
        wrapper = records
        records = wrapper[wrapper_key]

    failed = 0
    for rec in records:
        parsed = parse_llm_counts(rec.get("llm_custom_raw"))
        if parsed is None:
            failed += 1
            for k in LLM_KEYS:
                rec[k] = None
        else:
            rec.update(parsed)

    result = wrapper if wrapper_key else records

    # Write to a temp file first, then atomically replace the original
    tmp_path = in_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_clean_nan(result), f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, in_path)

    return in_path, len(records), failed


def main():
    output_dir = PROJECT_ROOT / "outputs"

    green_rexval_files = sorted(glob.glob(str(output_dir / "rref___green___rexval___65536" / FILES_GLOB_PATTERN)))
    green_mrrate_files = sorted(glob.glob(str(output_dir / "rref___green___mr_rate___65536" / FILES_GLOB_PATTERN)))

    for path in green_rexval_files + green_mrrate_files:
        try:
            out_path, n, failed = process_file(path)
            print(f"{os.path.basename(path)}: {n} records, {failed} parse failures -> {out_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[WARNING] {path} could not be processed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()