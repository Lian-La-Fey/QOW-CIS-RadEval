#!/usr/bin/env bash
# ==============================================================================
# TESTING PURPOSE ONLY
#
# Smoke test of the OpenAI engine and its native Batch API code path
# (--provider openai --use_batch) on SYNTHETIC report pairs
# (data/sample_report_pairs.csv). No ReXVal or MR-RATE data is sent.
#
# This script was NOT used for any result reported in the paper. The GPT-5.6 Sol
# reference runs were produced with the scripts named
# gpt_5_6_sol-no_reasoning___openrouter_zdr___*.sh (OpenRouter, Zero Data Retention).
# ==============================================================================
set -e

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

python -m src.rref.cli \
    --provider openai \
    --model_name "gpt-5.6-sol" \
    --base_url "https://api.openai.com/v1" \
    --api_key_env "OPENAI_API_KEY" \
    --reasoning_effort "none" \
    --max_tokens 32768 \
    --use_batch \
    --scenario "custom_single_prompt" \
    --prompt_template "green_rexval.txt" \
    --input_path "./data/sample_report_pairs.csv" \
    --output_path "./outputs/test_openai_batch___green_32k___sample.json" \
    --report_id_column "report_id" \
    --reference_column "reference_report" \
    --candidate_column "candidate_report"