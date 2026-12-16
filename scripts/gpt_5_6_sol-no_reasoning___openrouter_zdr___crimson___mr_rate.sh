#!/usr/bin/env bash
# MR-RATE with GPT-5.6 Sol via OpenRouter, Zero Data Retention enforced.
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
    --max_tokens 32768 \
    --use_batch \
    --max_workers 4 \
    --save_every 10 \
    --resume \
    --scenario "crimson" \
    --no-crimson_include_significance_examples \
    --no-crimson_include_attribute_guidelines \
    --no-crimson_include_context_guidelines \
    --input_path "./data/mr_rate_reference_candidate_pairs_jaccard_0_50.json" \
    --output_path "./outputs/gpt_5_6_sol-no_reasoning___crimson___mr_rate___${RUN}.json" \
    --report_id_column "reference_study_uid" \
    --reference_column "reference_findings" \
    --candidate_column "candidate_findings"