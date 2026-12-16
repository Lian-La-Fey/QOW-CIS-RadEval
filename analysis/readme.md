# Analysis

This folder contains the scripts that transform the evaluator outputs in `../outputs/` into the correlation results, tables, and figures presented in the paper.

## Pipeline

**Step 1 — `parse_green_results.py`**

Parses the GREEN text output (`llm_custom_raw`) to extract error counts per category, the matched-findings count, and the GREEN score. Writes the resulting `llm_*` keys back into the output files in place.

Output: Updated `outputs/rref___green___*/*.json` files.

**Step 2 — `calculate_crimson_ncs_pair.py`**

Scores every CRIMSON record and adds the following fields in place using atomic writes:

`crimson`, `ncs`, `ncs_pair`, `tp_w`, `tp_pw`, `fp_w`, `fn_w`, `C`, `W_ref`, `E_false`, and `crimson_parse_ok`.

Output: Updated `outputs/rref___crimson___*/*.json` files.

Note: You can skip Steps 1 and 2 because they are now carried out automatically when scenarios are run.

**Step 3 — Correlation analyses**

Three scripts perform the correlation analyses:

- **`green_rexval_radiologist_llm_corr_analysis.py`** — Computes Kendall's τ between GREEN evaluators and the radiologist mean counts on ReXVal.

  Output: `GREEN_CORR_RESULTS/green_rexval_radiologist_*`

- **`green_gpt_llm_corr_analysis.py`** — Computes Kendall's τ between GREEN evaluators and the GPT-5.6 Sol mean (3 runs) on ReXVal and MR-RATE, including matched findings.

  Output: `GREEN_CORR_RESULTS/green_{rexval,mrrate}_gpt_*`

- **`crimson_gpt_llm_corr_analysis.py`** — Computes Kendall's τ for CRIMSON finding counts, weighted findings, and attribute errors against the GPT-5.6 Sol mean on ReXVal and MR-RATE. Accepts an optional argument: `crimson_rexval` or `crimson_mrrate`.

  Output: `CRIMSON_CORR_RESULTS/crimson_{rexval,mrrate}_gpt_*`

**Step 4 — `metric_behaviour_analysis.py`**

Analyzes pair-level GREEN, CRIMSON, and NCS<sub>pair</sub> scores across all evaluators and computes their Kendall's τ against the GPT-5.6 Sol mean. Also calculates dataset-level NCS and aggregated masses.

The analysis runs on both the `all` and `positive_only` subsets and logs parsing failures.

Output: `METRIC_BEHAVIOUR_RESULTS/`

**Step 5 — `build_llm_throughput_vram.py`**

Collects the `*.metrics.json` files from the 24K-context Colab and Kaggle runs and combines them into a single table.

Output: `THROUGHPUT_VRAM_RESULTS/llm_throughput_vram.csv`

**Step 6 — Figure generation (`plot_*.py`)**

Generates the paper's figures.

Output: `images/*.png` and `images/*.pdf`

Steps 3–5 do not depend on each other.

```bash
cd analysis
python parse_green_results.py
python calculate_crimson_ncs_pair.py
python green_rexval_radiologist_llm_corr_analysis.py
python green_gpt_llm_corr_analysis.py
python crimson_gpt_llm_corr_analysis.py
python metric_behaviour_analysis.py
python build_llm_throughput_vram.py
# then the plot scripts
```

## Statistical settings
 
- **Agreement:** Kendall's τ-b (`scipy.stats.kendalltau`) between an evaluator and the reference for each count category, over 200 pairs per benchmark.
- **Uncertainty:** 95% percentile bootstrap CI from 1,000 resamples of pairs, with replacement and seed 42. In `metric_behaviour_analysis.py`, each row gets its own seed, built from the seed plus the row's identity, so a row's CI does not change when models are added or removed.
- **Significance:** in the figures, † marks correlations with p ≥ 0.001.
- **Reference:** the GPT-5.6 Sol counts are the per-pair mean of three runs, ignoring NaN runs.
- **Parse failures:** stored as NaN, never as 0, and dropped from each correlation pairwise.
- **Positive-finding-free pair:** a pair where every valid GPT-5.6 Sol run finds no positive finding in either report. ReXVal has 40 such pairs; MR-RATE has none.

## Figures
 
| Script | Output (`images/`) | Paper |
|---|---|---|
| `plot_report_length.py` | `report_length_scatter_loglog` | Fig. 3 (report length) |
| `plot_evaluator_failures.py` | `evaluator_failures` | Fig. 5 (output format validity) |
| `plot_green_kendall_corr_heatmap.py` | `green_kendall_correlation_analysis` | Fig. 6 (GREEN agreement) |
| `plot_crimson_kendall_corr_heatmap.py` | `crimson_rexval_heatmap_kendall`, `crimson_mrrate_heatmap_kendall` | Figs. 7–8 (CRIMSON agreement) |
| `plot_metric_behaviour.py` | `metric_behaviour` | Fig. 9 (GREEN / CRIMSON / NCS<sub>pair</sub> on the same pairs) |
| `plot_llm_throughput_vram_usage.py` | `llm_throughput_vram_usage` | Fig. 10 (throughput and VRAM) |
| `plot_green_kendall_corr_heatmap_detailed.py` | `green_{rexval,mrrate}_combined_*` | Appendix D |
| `plot_crimson_kendall_corr_heatmap_detailed.py` | `crimson_{rexval,mrrate}_combined_*` | Appendix E |
| `plot_pair_level_agreement_scores.py` | `pair_level_agreement_scores` | Appendix F |
| `plot_dataset_level_scores.py` | `dataset_level_scores` | Appendix G |
| `plot_aggregated_weighted_masses.py` | `evalutor_aggregated_weighted_masses` | Appendix H |
 
`plot_report_length.py` reads the benchmark inputs from `../data/`. All other plot scripts read the CSV files from steps 3–5.