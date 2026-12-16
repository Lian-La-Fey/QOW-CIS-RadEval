import json
from pathlib import Path

import pandas as pd

from src.rref.utils.json_parser import extract_json

INPUT_PATH        = Path("./data/sample_report_pairs.csv")
BATCH_OUTPUT_PATH = "./outputs/<your_test_batch_id>_output.jsonl"
OUTPUT_PATH       = "./outputs/test_openai_batch___green___sample.json"
REPORT_ID_COL     = "report_id"
RAW_COL           = "llm_custom_raw"
PARSED_COL        = "llm_custom_parsed"

# 1) read input (same with IOHandler: pd.read_json)
suffix = INPUT_PATH.suffix.lower()

if suffix == ".csv":
    df = pd.read_csv(INPUT_PATH, keep_default_na=False)
elif suffix == ".json":
    df = pd.read_json(INPUT_PATH)
elif suffix == ".jsonl":
    df = pd.read_json(INPUT_PATH, lines=True)

# 2) take the batch output in a dictionary in the format custom_id -> content
results: dict[str, str] = {}
with open(BATCH_OUTPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        cid = rec.get("custom_id")
        resp = rec.get("response")
        err = rec.get("error")

        if resp and resp.get("body"):
            try:
                content = resp["body"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                content = ""
            results[cid] = content or ""
        elif err:
            print(f"[ERROR] {cid}: {err}")
            results[cid] = ""
        else:
            results[cid] = ""

print(f"The number of records in the batch output: {len(results)}")
print(f"Number of input lines: {len(df)}")

# 3) fill in the raw and parsed columns in row order
raw_values, parsed_values = [], []
missing = []
for i in range(len(df)):
    cid = f"req-{i}"
    content = results.get(cid)
    if content is None:
        missing.append(cid)
        content = ""
    raw_values.append(content)
    parsed_values.append(extract_json(content) if content else None)

if missing:
    print(f"[WARNING] These custom_ids are missing from the batch output: {missing[:10]}"
          f"{' ...' if len(missing) > 10 else ''}")

df[RAW_COL] = raw_values
df[PARSED_COL] = parsed_values

# 4) Save (same with IOHandler.write)
out_path = Path(OUTPUT_PATH)
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_json(out_path, orient="records", indent=2)

print(f"Written: {out_path}  |  row: {len(df)}")