#!/usr/bin/env bash
# Smoke test of the OpenRouter ZDR route on SYNTHETIC data (data/sample_report_pairs.csv).
# Run this first and check the "served_providers" field in the printed summary
# and the OpenRouter Logs page before sending any ReXVal data.
set -euo pipefail

if [ -f .env ]; then
    # tr -d '\r': strips Windows (CRLF) line endings from .env
    set -a; . <(tr -d '\r' < .env); set +a
fi

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in .env}"

python -m src.rref.cli \
    --provider openrouter \
    --model_name "openai/gpt-5.6-sol" \
    --api_key_env OPENROUTER_API_KEY \
    --openrouter_providers "openai,azure" \
    --reasoning_effort none \
    --max_tokens 16384 \
    --head 2 \
    --scenario crimson \
    --input_path ./data/sample_report_pairs.csv \
    --output_path ./outputs/smoke_openrouter_zdr___crimson.json
