#!/usr/bin/env bash
# ReXVal (PhysioNet credentialed data) with GPT-5.6 Sol via OpenRouter, Zero Data Retention enforced.
# 
# Before running:
#     1. openrouter.ai/settings/privacy: ZDR on for all groups ("ZDR only"), all training toggles off.

set -euo pipefail

RUN="${RUN:-run_1}"

if [ -f .env ]; then
    set -a; . <(tr -d '\r' < .env); set +a
fi

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in .env}"

python -m src.rref.cli \
    --provider openrouter \
    --model_name "openai/gpt-5.6-sol" \
    --api_key_env OPENROUTER_API_KEY \
    --openrouter_providers "openai,azure" \
    --reasoning_effort "none" \
    --max_tokens 16384 \
    --use_batch \
    --max_workers 4 \
    --save_every 10 \
    --resume \
    --scenario "custom_single_prompt" \
    --prompt_template "green_rexval.txt" \
    --input_path "./data/rexval_error_statistics.csv" \
    --output_path "./outputs/gpt_5_6_sol-no_reasoning___green___rexval___${RUN}.json" \
    --report_id_column "study_id" \
    --reference_column "gt_report" \
    --candidate_column "candidate"
