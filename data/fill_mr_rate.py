import argparse
import glob
import json
import os

import pandas as pd
from huggingface_hub import login, snapshot_download


FIELDS = {
    "report_text": "report",
    "findings": "findings",
    "impression": "impression"
}

LABELS_FILE = os.path.join("pathology_labels", "mrrate_labels.csv")

def load_reports(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "reports", "batch*_reports.csv")))
    if not files:
        raise SystemExit(f"No report files found under {data_dir}/reports")
    # keep_default_na=False: empty cells (e.g. missing impression) become "" instead of NaN
    df = pd.concat(
        (pd.read_csv(f, dtype=str, keep_default_na=False) for f in files),
        ignore_index=True,
    )
    return df.drop_duplicates(subset="study_uid", keep="last").set_index("study_uid").to_dict("index")

def load_labels(data_dir):
    path = os.path.join(data_dir, LABELS_FILE)
    if not os.path.exists(path):
        raise SystemExit(f"Label file not found: {path}")
    df = pd.read_csv(path, dtype={"study_uid": str})
    label_cols = [c for c in df.columns if c != "study_uid"]
    df[label_cols] = df[label_cols].fillna(0).astype(int)
    df = df.drop_duplicates(subset="study_uid", keep="last").set_index("study_uid")
    # Column order of the CSV is kept, so the label order matches the original file.
    return df.to_dict("index"), label_cols

def label_jaccard(a, b):
    pos_a = {k for k, v in a.items() if v == 1}
    pos_b = {k for k, v in b.items() if v == 1}
    union = pos_a | pos_b
    return len(pos_a & pos_b) / len(union) if union else 1.0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="mr_rate_reference_candidate_pairs_jaccard_0_50_anonymized.json")
    p.add_argument("--out", default="mr_rate_reference_candidate_pairs_jaccard_0_50.json")
    p.add_argument("--data-dir", default="./MR-RATE")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()

    if args.download:
        login(token=os.environ["HF_TOKEN"])
        snapshot_download(
            repo_id="Forithmus/MR-RATE",
            repo_type="dataset",
            local_dir=args.data_dir,
            ignore_patterns=[
                "mri/**",
                "metadata/**",
                "pathology_labels_neurovfm/**",
                "splits.csv"
            ],
        )

    reports = load_reports(args.data_dir)
    labels, label_cols = load_labels(args.data_dir)

    with open(args.pairs, encoding="utf-8") as f:
        pairs = json.load(f)

    missing_reports = set()
    missing_labels = set()
    jaccard_mismatch = []

    for pair in pairs:
        for side in ("reference", "candidate"):
            uid = pair[f"{side}_study_uid"]

            rep = reports.get(uid)
            if rep is None:
                missing_reports.add(uid)
            else:
                for suffix, col in FIELDS.items():
                    # Some reports have no impression (or other section): fill with ""
                    pair[f"{side}_{suffix}"] = rep.get(col) or ""

            lab = labels.get(uid)
            if lab is None:
                missing_labels.add(uid)
            else:
                pair[f"{side}_labels"] = {col: int(lab[col]) for col in label_cols}

        if pair["reference_study_uid"] in labels and pair["candidate_study_uid"] in labels:
            j = label_jaccard(pair["reference_labels"], pair["candidate_labels"])
            stored = pair.get("jaccard_score")
            if stored is not None and abs(j - stored) > 1e-6:
                jaccard_mismatch.append((pair["reference_study_uid"], stored, round(j, 6)))

    if missing_reports or missing_labels:
        if missing_reports:
            print(f"ERROR: {len(missing_reports)} study_uid values not found in reports: "
                  f"{sorted(missing_reports)[:5]}...")
        if missing_labels:
            print(f"ERROR: {len(missing_labels)} study_uid values not found in {LABELS_FILE}: "
                  f"{sorted(missing_labels)[:5]}...")
        raise SystemExit("Output not written. Check --data-dir and the MR-RATE version.")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(pairs)} pairs -> {args.out}")
    if jaccard_mismatch:
        print(f"WARNING: recomputed label Jaccard differs from jaccard_score for "
              f"{len(jaccard_mismatch)} pairs (reference_study_uid, stored, recomputed): "
              f"{jaccard_mismatch[:5]}")
    else:
        print("Label Jaccard check passed for all pairs.")


if __name__ == "__main__":
    main()