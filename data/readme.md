# Report Evaluation Benchmarks (ReXVal & MR-RATE)

Two small scripts for preparing benchmark files with report evaluation statistics and real report texts.

## Setup

```bash
pip install pandas huggingface_hub
```

## 1. ReXVal: `build_rexval.py`

Builds `rexval_error_statistics.csv` by combining rater error annotations from `6_valid_raters_per_rater_error_categories.csv` with report texts and candidates from `50_samples_gt_and_candidates.csv`.

Calculates mean error counts across six raters for each of the six error categories, separately for clinically significant and insignificant errors. Also computes category-level totals and overall average error statistics.

Run:

```bash
python build_rexval.py
```

- `6_valid_raters_per_rater_error_categories.csv` and 
- `50_samples_gt_and_candidates.csv` 

comes from the [ReXVal dataset on PhysioNet](https://physionet.org/content/rexval-dataset/1.0.0/). Access is restricted: you must be a credentialed PhysioNet user, complete the CITI training and sign the data use agreement.

## 2. MR-RATE: `fill_mr_rate.py`

Rebuilds `mr_rate_reference_candidate_pairs_jaccard_0_50.json` from `mr_rate_reference_candidate_pairs_jaccard_0_50_anonymized.json` and a local copy of MR-RATE, matching on `study_uid`. For both the reference and the candidate study it fills:

- `*_report_text`, `*_findings` and `*_impression` from `reports/batch*_reports.csv`
- `*_labels` (the 37 pathology labels) from `pathology_labels/mrrate_labels.csv`

As a check, it recomputes the label Jaccard similarity of every pair and compares it with the stored `jaccard_score`. If a `study_uid` is missing from the reports or the labels, it stops without writing the output.

```bash
python data/fill_mr_rate.py --download   # downloads MR-RATE to data/MR-RATE (needs HF_TOKEN in .env)
python data/fill_mr_rate.py              # uses an existing copy in data/MR-RATE
```

MR-RATE is gated on Hugging Face: accept its terms of use before downloading.

## Notes

- Example inputs for testing: `sample_report_pairs.{csv,json,jsonl}`.