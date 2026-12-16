# -*- coding: utf-8 -*-
"""
calculate_crimson_ncs_pair.py

For every record in every CRIMSON output file, evaluate_pair() is run once and
its return values (crimson, ncs, ncs_pair, tp_w, tp_pw, fp_w, fn_w, C, W_ref, E_false)
are added to the record as new keys. The source file is overwritten in place
(written to a temporary file first, then atomically replaced). Re-running the
script simply recomputes and overwrites the same keys.

Unparseable record: all score keys are set to null (None), never counted as 0,
and the record is flagged with "crimson_parse_ok" = False.

Parsing and scoring of a single record placed in src/rref/utils/crimson_parser.py.
"""
import glob
import json
import os
import sys
import tempfile

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rref.utils.crimson_parser import score_record


FILES_GLOB_PATTERN = "*___crimson*___*.json"


# ----------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------
def process_file(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = next((v for v in data.values() if isinstance(v, list)), None)
        if records is None:
            raise ValueError("no record list found in JSON object")
    else:
        raise ValueError(f"unexpected JSON root type: {type(data).__name__}")

    failed = sum(not score_record(rec) for rec in records if isinstance(rec, dict))

    # overwrite the source file: write to a temp file in the same folder, then
    # replace atomically, so an interrupted run never leaves a truncated file
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path, len(records), failed


def main():
    output_dir = PROJECT_ROOT / "outputs"

    crimson_rexval_files = sorted(glob.glob(str(output_dir / "rref___crimson___rexval___65536" / FILES_GLOB_PATTERN)))
    crimson_mrrate_files = sorted(glob.glob(str(output_dir / "rref___crimson___mr_rate___65536" / FILES_GLOB_PATTERN)))

    for path in crimson_rexval_files + crimson_mrrate_files:
        try:
            out_path, n, failed = process_file(path)
            print(f"{os.path.basename(path)}: {n} record, {failed} parse failure -> {out_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[WARNING] {path} is not processed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()