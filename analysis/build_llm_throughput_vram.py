import json, csv
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = SCRIPT_DIR / "THROUGHPUT_VRAM_RESULTS"
OUT_CSV = RESULTS_DIR / "llm_throughput_vram.csv"

INPUT_DIRS = {
    "colab":  OUTPUTS_DIR / "rref___crimson___mr_rate___24576___6144___analysis___colab",
    "kaggle": OUTPUTS_DIR / "rref___crimson___mr_rate___24576___6144___analysis___kaggle",
}

DROP = {"scenario", "n_ctx", "max_tokens", "max_workers", "input_path", "num_requests"}
rows = []

for source, folder in INPUT_DIRS.items():
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    for path in sorted(folder.glob("*.metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        llm = data["model_name"]
        for key, value in data.items():
            if key == "model_name" or key in DROP:
                continue
            rows.append([llm, f"{source}: {key}", value])

rows = sorted(rows, key=lambda r: r[0])   # sort by llm

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["llm", "category", "value"])
    w.writerows(rows)

print(f"{len(rows)} rows -> {OUT_CSV}")