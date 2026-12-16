# Quantized Open-Weight LLMs and Composition-Invariant Scoring for Radiology Report Evaluation

This repository contains the code for the paper **"Quantized Open-Weight LLMs and Composition-Invariant Scoring for Radiology Report Evaluation"**

The code package is called **`rref`** (Radiology Report Evaluation Framework). It does two things:

1. **Runs LLM-as-a-judge radiology report evaluation** with the **GREEN** and **CRIMSON** methods. Supported backends are local quantized open-weight models (through `llama.cpp` / `llama-server`) and API models (OpenAI, OpenRouter).
2. **Implements the Net Concordance Score (NCS)** and its pair-level variant **NCS<sub>pair</sub>**. These metrics combine severity-weighted matched, false and missing findings.

The `analysis/` folder holds the scripts that reproduce every correlation heatmap and figure in the paper. See [`analysis/README.md`](analysis/README.md).

---

## Table of contents

- [Quantized Open-Weight LLMs and Composition-Invariant Scoring for Radiology Report Evaluation](#quantized-open-weight-llms-and-composition-invariant-scoring-for-radiology-report-evaluation)
  - [Table of contents](#table-of-contents)
  - [Background](#background)
  - [Main findings](#main-findings)
  - [Repository structure](#repository-structure)
  - [Installation](#installation)
    - [1. Clone](#1-clone)
    - [2. Install `llama-server`](#2-install-llama-server)
    - [3. Hugging Face and API credentials](#3-hugging-face-and-api-credentials)
    - [Google Colab / Kaggle](#google-colab--kaggle)
  - [Data](#data)
    - [Credentialed data and LLM APIs](#credentialed-data-and-llm-apis)
  - [Running evaluations](#running-evaluations)
    - [Local open-weight models: `run_llama_server_experiment.sh`](#local-open-weight-models-run_llama_server_experimentsh)
      - [GREEN (ReXVal)](#green-rexval)
      - [CRIMSON + NCS / NCSpair (MR-RATE)](#crimson--ncs--ncspair-mr-rate)
    - [API reference model (GPT-5.6 Sol)](#api-reference-model-gpt-56-sol)
      - [ReXVal: OpenRouter with Zero Data Retention](#rexval-openrouter-with-zero-data-retention)
      - [Runs and output files](#runs-and-output-files)
    - [Running the CLI directly](#running-the-cli-directly)
  - [Output format](#output-format)
  - [Net Concordance Score](#net-concordance-score)
  - [Evaluated models](#evaluated-models)
  - [Acknowledgements](#acknowledgements)
  
---

## Background

GREEN and CRIMSON are well-established LLM-based methods for evaluating radiology reports. The study addresses two open problems with them:

- **Deployability and generalization.** The strongest results come from paid proprietary APIs, which raises cost and privacy concerns. The small fine-tuned evaluators that can run locally (`GREEN-RadLlama2-7b`, `medgemma-4b-it-crimson`) were trained mostly or entirely on chest X-ray reports. It is not clear how well they work on other imaging methods.
- **Dataset-level scoring.** GREEN and CRIMSON give a perfect score (1) to pairs where neither report has a positive finding. They then average pair scores over the dataset. As a result, benchmarks with many normal studies get higher scores no matter how good the reports are. CRIMSON also has no explicit penalty for missing findings, and its attribute-error penalty depends on how clinically important the finding is.

The study benchmarks **21 quantized (`Q4_K_M`) medium-size open-weight LLMs (12B–35B)** against the two fine-tuned evaluators on:

| Benchmark | Domain | Pairs | Reference counts |
|---|---|---|---|
| **ReXVal** | Chest X-ray (MIMIC-CXR) | 200 | 6 radiologists (GREEN only) and GPT-5.6 Sol (mean of 3 runs) |
| **MR-RATE** (built here) | Brain & spine MRI | 200 | GPT-5.6 Sol (mean of 3 runs) |

## Main findings

- **In domain (chest X-ray):** several quantized open-weight models match the fine-tuned evaluators or show higher correlations than them. With GREEN on ReXVal, `gemma-4-31B` reaches Kendall $\tau$ = 0.79 (significant errors) and 0.81 (total errors) against radiologists. `GREEN-RadLlama2-7b` reaches 0.74 and 0.78.
- **Out of domain (brain & spine MRI):** the fine-tuned evaluators drop sharply. For example, total-error agreement for `GREEN-RadLlama2-7b` falls from 0.78 to 0.28. All 21 open-weight models show stronger correlations than it on significant errors. Agreement on MR-RATE is still only moderate overall.
- **Efficiency:** with `Q4_K_M`, every open-weight evaluator fits on one A100 40 GB or on 2×T4 15 GB (9–26 GB VRAM). MoE and 12–14B models reach throughput close to the fine-tuned evaluators. The most accurate 27–31B dense models are slower.
- **Metric behaviour:** removing the 40 positive-finding-free ReXVal pairs lowers the GPT-5.6 Sol dataset-level CRIMSON score from 0.479 to 0.349 and GREEN from 0.658 to 0.573. **NCS does not change (−0.027).**

## Repository structure
 
```
.
├── src/rref/                      # evaluation framework
│   ├── cli.py                     # command-line entry point
│   ├── config.py                  # pydantic configs (IO, model, provider, generation, batch, CRIMSON)
│   ├── io/handler.py              # CSV / JSON / JSONL reading & writing
│   ├── llm_engine/                # backends
│   │   ├── llama_server_engine.py #   external llama-server (OpenAI-compatible), used in the paper
│   │   ├── llama_engine.py        #   in-process llama-cpp-python
│   │   ├── openai_engine.py       #   OpenAI (incl. native Batch API)
│   │   ├── openrouter_engine.py   #   OpenRouter with Zero Data Retention enforced (credentialed data)
│   ├── prompt/
│   │   ├── crimson_prompt_parts.py  # CRIMSON prompt (from the official repo, "CXR" wording removed)
│   │   └── template_loader.py       # loads custom prompt templates (e.g. GREEN) from ./prompts
│   ├── scenarios/                 # custom_single_prompt (GREEN) and crimson
│   ├── schemas/crimson___output_schema.json  # JSON schema for grammar-constrained CRIMSON output
│   ├── scores/
│   │   ├── scores.py              # GREEN, CRIMSON, NCS, NCS_pair, dataset-level NCS
│   │   └── scorers.py             # applies the scores to a run's output
│   └── utils/                     # GREEN / CRIMSON output parsers, metrics, retry, batch recovery
├── scripts/                       # llama-server setup and runner, GPT-5.6 Sol scripts, smoke tests
├── prompts/                       # prompt templates (GREEN template: green_rexval)
├── data/                          # benchmark inputs and a small sample file
├── outputs/                       # evaluator outputs (one folder per method × benchmark × context)
└── analysis/                      # correlation analyses and paper figures (see analysis/README.md)
```

## Installation
 
### 1. Clone
 
Python 3.10+ is recommended. Local inference needs an NVIDIA GPU with CUDA.
 
```bash
git clone https://github.com/Lian-La-Fey/QOW-CIS-RadEval
cd QOW-CIS-RadEval
```
 
### 2. Install `llama-server`
 
**Prebuilt CUDA binaries (used in the paper on Colab and Kaggle).**
 
```bash
bash scripts/setup_llama_cpp_prebuilt.sh
```
 
This script downloads a prebuilt `llama.cpp` CUDA release from [ai-dock/llama.cpp-cuda](https://github.com/ai-dock/llama.cpp-cuda) and extracts it. It then records the path of the `llama-server` binary and the folders that hold its `.so` libraries. Running it again does nothing if the binary is already installed. It needs `wget` and `tar`. You can change three settings with environment variables:
 
| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_SERVER_DIR` | `/tmp/llama.cpp-prebuilt` | Install directory (also holds `llama-server.log`) |
| `LLAMA_CPP_RELEASE` | `v0.4.0` | ai-dock release tag |
| `LLAMA_CPP_VARIANT` | `cuda-12.8-amd64` | Build variant (e.g. `cuda-12.4-amd64`) |
 
### 3. Hugging Face and API credentials
 
- GGUF files are downloaded with `hf_hub_download` into the Hugging Face cache rather than the working directory. This keeps them out of Kaggle's 20 GB `/kaggle/working` limit. Gated models such as medgemma need a logged-in token (`huggingface-cli login`, or the Colab snippet below).
- API keys are read from environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`). The scripts in `scripts/` load a `.env` file from the repository root if it exists:
 
  ```bash
  # .env  (do not commit this file)
  OPENAI_API_KEY=sk-...
  OPENROUTER_API_KEY=sk-or-...
  ```
 
### Google Colab / Kaggle
 
Some of the experiments were run on Google Colab (runtime version 2026.07, 1×A100 40 GB) and Kaggle (2×T4 15 GB):
 
```python
from google.colab import userdata, drive
from huggingface_hub import login
 
login(token=userdata.get("HF_TOKEN"))   # Kaggle: kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")
drive.mount("/content/drive")           # optional: write outputs to Google Drive
```
 
```bash
%cd /content
!git clone https://github.com/Lian-La-Fey/QOW-CIS-RadEval QOW-CIS-RadEval
%cd /content/QOW-CIS-RadEval
!pip install -q huggingface_hub
!bash scripts/setup_llama_cpp_prebuilt.sh
```

In a notebook, put `!` in front of the `bash` commands in the rest of this README.

## Data
 
| File | Description |
|---|---|
| `data/sample_report_pairs.csv` | Three toy pairs (`report_id`, `reference_report`, `candidate_report`) for a quick smoke test. |
| `data/rexval_error_statistics.csv` | ReXVal pairs with radiologist error counts (`study_id`, `gt_report`, `candidate`, `cat1_significant`, …). **Not included in this repository** (see below). Create it from your own PhysioNet copy of ReXVal. |
| `data/mr_rate_reference_candidate_pairs_jaccard_0_50.json` | The 200 MR-RATE brain & spine pairs built for this study (`reference_study_uid`, `candidate_study_uid`, `reference_findings`, `candidate_findings`, …). |
 
ReXVal and MIMIC-CXR are distributed through **PhysioNet** under a credentialed-access data use agreement. Download them there and do not redistribute them. MR-RATE is publicly available. The MR-RATE benchmark in this study was built in three steps (Section 3.1.5 of the paper):
 
1. **Pool preparation:** drop studies with an empty findings section or no labels, then keep one study per patient (seed 42).
2. **Reference selection:** pick 200 positive test studies by greedy weighted maximum coverage over the 37 pathology labels, so all 37 labels are covered.
3. **Candidate matching:** for each reference, pick the training-split report with the highest label Jaccard similarity (J ≥ 0.50). Each candidate is used at most once. The mean J is 0.898.


### Credentialed data and LLM APIs
 
The PhysioNet Credentialed Health Data Use Agreement does not allow sharing the data with third parties. PhysioNet's [guidance on responsible use of LLMs](https://physionet.org/news/post/llm-responsible-use/) adds that an online LLM service may only be used if it guarantees zero data retention, no training on the data and no human review. Locally deployed models are strongly recommended.

In this repository this means:
 
- **Local models** (`llama_server`, `llama_cpp_python`) can be used with ReXVal without restrictions. The data never leaves your machine.
- **API models:** send ReXVal only through the OpenRouter engine with Zero Data Retention (see [ReXVal: OpenRouter with Zero Data Retention](#rexval-openrouter-with-zero-data-retention)). Do not send ReXVal to the standard OpenAI API, which retain request data by default.
- **Outputs:** every output file copies the input records, including the report text. Do not commit or share ReXVal output files.


## Running evaluations
 
Run everything from the repository root. The input file must have an ID column, a reference column and a candidate column. Use `--report_id_column`, `--reference_column` and `--candidate_column` to name them.
 
| Benchmark | `--input_path` | `--report_id_column` | `--reference_column` | `--candidate_column` |
|---|---|---|---|---|
| ReXVal | `./data/rexval_error_statistics.csv` | `study_id` | `gt_report` | `candidate` |
| MR-RATE | `./data/mr_rate_reference_candidate_pairs_jaccard_0_50.json` | `reference_study_uid` | `reference_findings` | `candidate_findings` |

 
### Local open-weight models: `run_llama_server_experiment.sh`
 
```bash
bash scripts/run_llama_server_experiment.sh [SERVER_ARGS] -- [CLI_ARGS]
```
 
#### GREEN (ReXVal)
 
GREEN runs through the `custom_single_prompt` scenario with the `prompts/green_rexval.txt` template. Because the template name contains `green`, the GREEN scorer is attached automatically. It parses the six ReXVal error categories, the matched findings and the GREEN score.
 
```bash
bash scripts/run_llama_server_experiment.sh \
    --repo-id "lmstudio-community/gemma-4-26B-A4B-it-GGUF" \
    --filename "gemma-4-26B-A4B-it-Q4_K_M.gguf" \
    --n-ctx 24576 \
    --parallel 2 \
    --reasoning "off" \
    -- \
    --max_tokens 6144 \
    --scenario "custom_single_prompt" \
    --input_path "./data/rexval_error_statistics.csv" \
    --output_dir "./outputs/rref___green___rexval___65536" \
    --prompt_template "green_rexval.txt" \
    --report_id_column "study_id" \
    --reference_column "gt_report" \
    --candidate_column "candidate" \
    --head 10 \
    --save_every 10 \
    --resume \
    --use_batch \
    --max_workers 2
```
 
#### CRIMSON + NCS / NCS<sub>pair</sub> (MR-RATE)
 
```bash
bash scripts/run_llama_server_experiment.sh \
    --repo-id "lmstudio-community/gemma-4-26B-A4B-it-GGUF" \
    --filename "gemma-4-26B-A4B-it-Q4_K_M.gguf" \
    --n-ctx 24576 \
    --parallel 2 \
    --reasoning "off" \
    -- \
    --max_tokens 6144 \
    --scenario "crimson" \
    --no-crimson_include_significance_examples \
    --no-crimson_include_attribute_guidelines \
    --no-crimson_include_context_guidelines \
    --input_path "./data/mr_rate_reference_candidate_pairs_jaccard_0_50.json" \
    --output_dir "./outputs/rref___crimson___mr_rate___65536" \
    --output_schema_path "./src/rref/schemas/crimson___output_schema.json" \
    --report_id_column "reference_study_uid" \
    --reference_column "reference_findings" \
    --candidate_column "candidate_findings" \
    --head 10 \
    --save_every 10 \
    --resume \
    --use_batch \
    --max_workers 2
```
 
- `--output_schema_path` turns on grammar-constrained decoding, so the output always follows the CRIMSON JSON schema.
- The CRIMSON prompt has three optional chest X-ray–specific sections: significance examples, attribute-severity guidelines and patient-context guidelines. The paper turned all three off for every evaluator on MR-RATE. For ReXVal, leave out the three `--no-crimson_include_*` flags so the full prompt is used. Patient context is never passed, so the context guidelines have no effect in this setup.
- When the run finishes, every record contains `crimson`, `ncs`, `ncs_pair`, the weighted masses (`tp_w`, `tp_pw`, `fp_w`, `fn_w`), the CRIMSON masses (`C`, `W_ref`, `E_false`) and `crimson_parse_ok`. The console prints the mean CRIMSON score and the dataset-level NCS.

### API reference model (GPT-5.6 Sol)

There is one script per method and benchmark. All of them use GPT-5.6 Sol with `--reasoning_effort none`.
 
| Script | Method | Benchmark | Route | Notes |
|---|---|---|---|---|
| `scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___green___rexval.sh` | GREEN | ReXVal | OpenRouter, ZDR | `max_tokens 32768` |
| `scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___crimson___rexval.sh` | CRIMSON | ReXVal | OpenRouter, ZDR | full prompt, `max_tokens 16384` |
| `scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___green___mr_rate.sh` | GREEN | MR-RATE | OpenAI Batch API | `max_tokens 32768` |
| `scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___crimson___mr_rate.sh` | CRIMSON | MR-RATE | OpenAI Batch API | chest X-ray sections off, `max_tokens 32768` |

#### ReXVal: OpenRouter with Zero Data Retention

ReXVal is credentialed PhysioNet data, so it is sent only through `--provider openrouter` (see [Credentialed data and LLM APIs](#credentialed-data-and-llm-apis)). The OpenRouter engine:

- sends `provider: {"zdr": true, "data_collection": "deny"}` with every request. OpenRouter then routes only to endpoints that do not retain or train on the data. If no such endpoint is available, the request fails instead of falling back to one that retains data. These flags cannot be turned off.
- does not use a batch API, which would upload the data as files. With `--use_batch`, requests are sent in parallel (`--max_workers`).
- with `--openrouter_providers "openai,azure"`, routes only to those providers and checks the provider of every response. If any other provider answers, the run stops and no further records are sent. This error is never retried.
- only accepts an `openrouter.ai` base URL.


Before the first run:
 
1. In [OpenRouter privacy settings](https://openrouter.ai/settings/privacy), turn on Zero Data Retention for every model group with **ZDR only** (do not allow Safety Retention) and turn off all data-training options. Keep I/O logging off.
2. Run the smoke test on the toy data and check in the OpenRouter **Logs** page that only OpenAI or Azure served the requests:
 
   ```bash
   bash scripts/smoke_openrouter_zdr.sh
   ```
 
3. Run the two ReXVal scripts:
 
   ```bash
   bash scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___crimson___rexval.sh
   bash scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___green___rexval.sh
   ```
 
Provider ZDR policies can change. If OpenRouter has no ZDR endpoint left for the model, the scripts stop with an HTTP 404 error. In that case, do not allow Safety Retention to make them run.

 
#### Runs and output files
 
- **Three runs.** The reference was run three times, and the analysis averages the counts per pair.
- **Where the analysis expects the files.** The analysis looks for `gpt_5_6_sol-no_reasoning___<method>___<benchmark>___run_<n>.json` inside `outputs/rref___<method>___<benchmark>___65536/`.
- **ReXVal (OpenRouter) scripts** write there directly. Set the run number with `RUN` (default `run_1`):
 
  ```bash
  RUN=run_2 bash scripts/gpt_5_6_sol-no_reasoning___openrouter_zdr___crimson___rexval.sh
  ```
 
  They also use `--save_every 10 --resume`, so an interrupted run continues where it stopped.
- **MR-RATE (OpenAI) scripts** write `..._run_3.json` to `./outputs/`. Change `--output_path` for each run (`run_1`, `run_2`, `run_3`) and move the files into the folders above.
 
### Running the CLI directly
 
You can also start `llama-server` yourself and call the CLI without the wrapper script. The engine connects to a server that is already running; it does not start or stop it. Reasoning is turned off when the server starts, not per request:
 
```bash
llama-server -m /path/to/gemma-4-31B-it-Q4_K_M.gguf --port 8080 \
  --ctx-size 65536 --parallel 2 --n-gpu-layers -1 --jinja --reasoning off
 
python -m src.rref.cli \
  --provider llama_server --base_url http://127.0.0.1:8080/v1 \
  --model_name gemma-4-31B-it-Q4_K_M \
  --scenario crimson --input_path ./data/sample_report_pairs.csv
```

## Output format
 
Each run writes:
 
- `<name>.json` contains the input records plus the raw LLM output (`llm_custom_raw`), the parsed JSON (`llm_custom_parsed`) and the scores. GREEN adds `llm_cat{1..6}_{significant,insignificant,total}`, `llm_avg_total_*`, `llm_matched_findings` and `llm_green_score`. CRIMSON adds the keys listed above.
- `<name>.metrics.json` contains the wall time, latency, token counts, overall throughput (tok/s), server-side prompt and generation speeds, and VRAM / GPU utilization.

## Net Concordance Score
 
NCS only needs **matched, false and missing findings with clinical weights** w(f) ∈ [0, w<sub>max</sub>], plus **severity-tiered attribute errors** on matched findings. In this study these come from CRIMSON outputs (weights 1.0 / 0.5 / 0.25 / 0.0, attribute tiers significant / negligible), but the definition does not depend on CRIMSON.
 
**Attribute penalty.** Each matched finding i keeps the fraction
 
$$q_i=\max\Big(0,\;1-\sum_j \tfrac{n_{t(j)}}{K}\Big),\qquad n_t=\tfrac{\mathrm{raw}_t}{\max_t \mathrm{raw}_t},\quad K=3$$
 
so one, two or three significant errors leave 2/3, 1/3 or 0 of the credit, **whatever the finding's clinical weight**.
 
**Weighted masses.**
TP<sub>w</sub> = Σ w<sub>i</sub>, TP<sub>pw</sub> = Σ w<sub>i</sub> q<sub>i</sub> (matched), FP<sub>w</sub> = Σ w(f) (false), FN<sub>w</sub> = Σ w(f) (missing).
 
**Dataset level (micro-averaged, not the mean of pair scores):**
 
$$\mathrm{NCS}(\mathcal D)=\frac{\sum_d \big(TP_{pw}-FN_w-FP_w\big)}{\sum_d \big(TP_w+FN_w+FP_w\big)}\in[-1,1]$$
 
**Pair level, with penalty damping:**
 
$$\mathrm{NCS}_{\mathrm{pair}}=\begin{cases}\mathrm{NCS}, & \mathrm{NCS}\ge 0\\ U\cdot\mathrm{NCS}, & \mathrm{NCS}<0\end{cases},\qquad U=\frac{FN_w+FP_w}{FN_w+FP_w+\kappa},\ \kappa=w_{\max}$$

## Evaluated models
 
The 21 open-weight evaluators, linked to the `Q4_K_M` GGUF files used in the paper (Appendix B). All are hosted under `lmstudio-community` except medgemma-27b (multimodal), which is hosted under `unsloth`. To use one with `run_llama_server_experiment.sh`, pass its repository as `--repo-id` and the file name as `--filename`.
 
| Model (GGUF, `Q4_K_M`) |
|---|
| [gemma-3-12b-it-Q4_K_M](https://huggingface.co/lmstudio-community/gemma-3-12b-it-GGUF/blob/main/gemma-3-12b-it-Q4_K_M.gguf) |
| [gemma-3-27b-it-Q4_K_M](https://huggingface.co/lmstudio-community/gemma-3-27b-it-GGUF/blob/main/gemma-3-27b-it-Q4_K_M.gguf) |
| [gemma-4-12B-it-Q4_K_M](https://huggingface.co/lmstudio-community/gemma-4-12B-it-GGUF/blob/main/gemma-4-12B-it-Q4_K_M.gguf) |
| [gemma-4-26B-A4B-it-Q4_K_M](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-GGUF/blob/main/gemma-4-26B-A4B-it-Q4_K_M.gguf) |
| [gemma-4-31B-it-Q4_K_M](https://huggingface.co/lmstudio-community/gemma-4-31B-it-GGUF/blob/main/gemma-4-31B-it-Q4_K_M.gguf) |
| [granite-4.1-30b-Q4_K_M](https://huggingface.co/lmstudio-community/granite-4.1-30b-GGUF/blob/main/granite-4.1-30b-Q4_K_M.gguf) |
| [granite-4.2-30b-Q4_K_M](https://huggingface.co/lmstudio-community/granite-4.2-30b-GGUF/blob/main/granite-4.2-30b-Q4_K_M.gguf) |
| [medgemma-27b-it-Q4_K_M](https://huggingface.co/unsloth/medgemma-27b-it-GGUF/blob/main/medgemma-27b-it-Q4_K_M.gguf) |
| [medgemma-27b-text-it-Q4_K_M](https://huggingface.co/lmstudio-community/medgemma-27b-text-it-GGUF/blob/main/medgemma-27b-text-it-Q4_K_M.gguf) |
| [Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M](https://huggingface.co/lmstudio-community/Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/main/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf) |
| [phi-4-Q4_K_M](https://huggingface.co/lmstudio-community/phi-4-GGUF/blob/main/phi-4-Q4_K_M.gguf) |
| [Qwen2.5-14B-Instruct-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen2.5-14B-Instruct-GGUF/blob/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf) |
| [Qwen2.5-32B-Instruct-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen2.5-32B-Instruct-GGUF/blob/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf) |
| [Qwen3-14B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3-14B-GGUF/blob/main/Qwen3-14B-Q4_K_M.gguf) |
| [Qwen3-30B-A3B-Instruct-2507-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3-30B-A3B-Instruct-2507-GGUF/blob/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf) |
| [Qwen3-32B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3-32B-GGUF/blob/main/Qwen3-32B-Q4_K_M.gguf) |
| [Qwen3.5-27B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.5-27B-GGUF/blob/main/Qwen3.5-27B-Q4_K_M.gguf) |
| [Qwen3.5-35B-A3B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.5-35B-A3B-GGUF/blob/main/Qwen3.5-35B-A3B-Q4_K_M.gguf) |
| [Qwen3.6-27B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF/blob/main/Qwen3.6-27B-Q4_K_M.gguf) |
| [Qwen3.6-35B-A3B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF/blob/main/Qwen3.6-35B-A3B-Q4_K_M.gguf) |
| [Qwen3.8-27B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q4_K_M.gguf) |
 
Fine-tuned references (BF16): `GREEN-RadLlama2-7b`, `medgemma-4b-it-crimson`.  
Proprietary reference: GPT-5.6 Sol, no reasoning, mean of 3 runs.

## Acknowledgements

- The CRIMSON prompt (`src/rref/prompt/crimson_prompt_parts.py`) is taken from the [official CRIMSON repository](https://github.com/rajpurkarlab/CRIMSON). Only the "chest X-ray (CXR)" wording in the objective was removed.
- GREEN: Ostmeier et al., *GREEN: Generative Radiology Report Evaluation and Error Notation*.
- Benchmarks: ReXVal and MIMIC-CXR (PhysioNet), and MR-RATE.
- Local inference: [llama.cpp](https://github.com/ggml-org/llama.cpp).