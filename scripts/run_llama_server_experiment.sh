#!/usr/bin/env bash
# ==============================================================================
# scripts/run_experiment.sh
#
#
# Usage:
#     bash scripts/run_experiment.sh [SERVER_ARGS] -- [CLI_ARGS]
#
# SERVER_ARGS (all optional; either --model-path or --repo-id + --filename is required):
#     --repo-id REPO                 HF repo (e.g. lmstudio-community/Qwen3.8-27B-GGUF)
#     --filename FILE                GGUF file name
#     --model-path /path/x.gguf      Use a local model directly (instead of repo-id)
#     --host 0.0.0.0                 (default: 0.0.0.0)
#     --port 8080                    (default: 8080)
#     --n-ctx 6144                   (default: 65536)
#     --n-gpu-layers -1              (default: -1)
#     --n-batch 2048                 (default: 2048)
#     --parallel 1                   (default: 1)
#     --threads N                    (default: nproc)
#     --reasoning off|on|auto        (to disable thinking: off)
#     --chat-template-kwargs '{...}' (old approach; usually not needed anymore)
#     --extra-args "--flash-attn ..." Raw extra arguments passed to llama-server
#     --wait-timeout 900             Seconds to wait for the health check
#     --no-setup                     Skip the setup step
#
# CLI_ARGS: Passed as-is to `python -m src.rref.cli`.
#           If --provider/--base_url/--model_name are not given, they are filled in automatically.
#
# Example (Colab) (Runtime Version - 2026.07):
# 
# !bash scripts/run_llama_server_experiment.sh \
#     --repo-id "lmstudio-community/gemma-4-12B-it-GGUF" \
#     --filename "gemma-4-12B-it-Q4_K_M.gguf" \
#     --n-ctx 65536 \
#     --parallel 2 \
#     --reasoning "off" \
#     -- \
#     --scenario "custom_single_prompt" \
#     --input_path "./data/rexval_error_statistics.csv" \
#     --output_dir "/content/drive/MyDrive/Kaggle/outputs/rref___green___rexval___65536" \
#     --prompt_template "green_rexval.txt" \
#     --report_id_column "study_id" \
#     --reference_column "gt_report" \
#     --candidate_column "candidate" \
#     --save_every 10 \
#     --resume \
#     --use_batch \
#     --max_workers 2
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMA_SERVER_DIR="${LLAMA_SERVER_DIR:-/tmp/llama.cpp-prebuilt}"

log() { echo -e "\033[1;36m[run_experiment]\033[0m $*"; }
err() { echo -e "\033[1;31m[run_experiment][ERROR]\033[0m $*" >&2; }

# ------------------------------------------------------------------------------
# 1) Split the arguments in two at "--"
# ------------------------------------------------------------------------------
SERVER_ARGS=()
CLI_ARGS=()
SEEN_SEP=0
for a in "$@"; do
    if [[ "${SEEN_SEP}" == "0" && "${a}" == "--" ]]; then
        SEEN_SEP=1
        continue
    fi
    if [[ "${SEEN_SEP}" == "0" ]]; then
        SERVER_ARGS+=("${a}")
    else
        CLI_ARGS+=("${a}")
    fi
done
if [[ "${SEEN_SEP}" == "0" ]]; then
    err "Missing separator '--'. Usage: run_experiment.sh [SERVER_ARGS] -- [CLI_ARGS]"
    exit 1
fi
if [[ "${#CLI_ARGS[@]}" -eq 0 ]]; then
    err "No CLI arguments given after '--'."
    exit 1
fi

# ------------------------------------------------------------------------------
# 2) Parse the server arguments
# ------------------------------------------------------------------------------
HOST="0.0.0.0"
PORT="1923"
N_CTX="6144"
N_GPU_LAYERS="-1"
N_BATCH="2048"
N_PARALLEL="1"
THREADS="$(nproc)"
REPO_ID=""
FILENAME=""
MODEL_PATH=""
REASONING=""
EXTRA_SERVER_ARGS=""
WAIT_TIMEOUT="900"
RUN_SETUP=1

set -- "${SERVER_ARGS[@]}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-id)               REPO_ID="$2"; shift 2 ;;
        --filename)              FILENAME="$2"; shift 2 ;;
        --model-path)            MODEL_PATH="$2"; shift 2 ;;
        --host)                  HOST="$2"; shift 2 ;;
        --port)                  PORT="$2"; shift 2 ;;
        --n-ctx)                 N_CTX="$2"; shift 2 ;;
        --n-gpu-layers)          N_GPU_LAYERS="$2"; shift 2 ;;
        --n-batch)               N_BATCH="$2"; shift 2 ;;
        --parallel)              N_PARALLEL="$2"; shift 2 ;;
        --threads)               THREADS="$2"; shift 2 ;;
        --reasoning)             REASONING="$2"; shift 2 ;;
        --extra-args)            EXTRA_SERVER_ARGS="$2"; shift 2 ;;
        --wait-timeout)          WAIT_TIMEOUT="$2"; shift 2 ;;
        --no-setup)              RUN_SETUP=0; shift 1 ;;
        *) err "Unknown server argument: $1"; exit 1 ;;
    esac
done

# ------------------------------------------------------------------------------
# 3) (Optional) Setup
# ------------------------------------------------------------------------------
if [[ "${RUN_SETUP}" == "1" && -x "${SCRIPT_DIR}/setup_llama_cpp_prebuilt.sh" ]]; then
    log "Running setup..."
    bash "${SCRIPT_DIR}/setup_llama_cpp_prebuilt.sh"
fi

# ------------------------------------------------------------------------------
# 4) Binary + LD_LIBRARY_PATH
# ------------------------------------------------------------------------------
if [[ -f "${LLAMA_SERVER_DIR}/.server_bin_path" ]]; then
    SERVER_BIN="$(cat "${LLAMA_SERVER_DIR}/.server_bin_path")"
else
    err "Binary path not found (${LLAMA_SERVER_DIR}/.server_bin_path). Run setup first."
    exit 1
fi
[[ -x "${SERVER_BIN}" ]] || { err "Not executable: ${SERVER_BIN}"; exit 1; }

if [[ -f "${LLAMA_SERVER_DIR}/.server_lib_dirs" ]]; then
    while IFS= read -r d; do
        [[ -n "${d}" ]] && LD_LIBRARY_PATH="${d}:${LD_LIBRARY_PATH:-}"
    done < "${LLAMA_SERVER_DIR}/.server_lib_dirs"
fi
LD_LIBRARY_PATH="$(dirname "${SERVER_BIN}"):${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH
log "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"

# ------------------------------------------------------------------------------
# 5) Resolve the model path
# ------------------------------------------------------------------------------
if [[ -z "${MODEL_PATH}" ]]; then
    if [[ -z "${REPO_ID}" || -z "${FILENAME}" ]]; then
        err "Either --model-path or --repo-id + --filename must be provided."
        exit 1
    fi
    log "Preparing model from HF cache: ${REPO_ID} / ${FILENAME}"
    # NO --local-dir: downloads to the HF cache, so the /kaggle/working limit isn't hit.
    MODEL_PATH="$(python3 -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id='${REPO_ID}', filename='${FILENAME}'))
")"
fi
log "Model: ${MODEL_PATH}"

# ------------------------------------------------------------------------------
# 6) Build the llama-server command
# ------------------------------------------------------------------------------
CMD=(
    "${SERVER_BIN}"
    --model "${MODEL_PATH}"
    --host "${HOST}"
    --port "${PORT}"
    --ctx-size "${N_CTX}"
    --n-gpu-layers "${N_GPU_LAYERS}"
    --batch-size "${N_BATCH}"
    --parallel "${N_PARALLEL}"
    --threads "${THREADS}"
    --jinja
)
[[ -n "${REASONING}" ]] && CMD+=(--reasoning "${REASONING}")
if [[ -n "${EXTRA_SERVER_ARGS}" ]]; then
    # shellcheck disable=SC2206
    CMD+=(${EXTRA_SERVER_ARGS})
fi

LOG_FILE="${LLAMA_SERVER_DIR}/llama-server.log"

# ------------------------------------------------------------------------------
# 7) Trap: shut the server down no matter what (success, error, Ctrl-C)
# ------------------------------------------------------------------------------
SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        log "Stopping server (PID=${SERVER_PID})..."
        kill "${SERVER_PID}" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "${SERVER_PID}" 2>/dev/null || break
            sleep 1
        done
        kill -0 "${SERVER_PID}" 2>/dev/null && kill -9 "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# ------------------------------------------------------------------------------
# 8) Start the server (background) and wait for health
# ------------------------------------------------------------------------------
log "Starting server: ${CMD[*]}"
"${CMD[@]}" > "${LOG_FILE}" 2>&1 &
SERVER_PID=$!
log "PID=${SERVER_PID}, log=${LOG_FILE}"

ELAPSED=0
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        err "Server terminated unexpectedly. Log tail:"
        tail -n 80 "${LOG_FILE}" >&2 || true
        exit 1
    fi
    if (( ELAPSED >= WAIT_TIMEOUT )); then
        err "Timeout (${WAIT_TIMEOUT}s). Log tail:"
        tail -n 80 "${LOG_FILE}" >&2 || true
        exit 1
    fi
    sleep 3
    ELAPSED=$((ELAPSED + 3))
done
log "Server ready: http://127.0.0.1:${PORT}/v1"

# ------------------------------------------------------------------------------
# 9) Add smart defaults to the CLI arguments
# ------------------------------------------------------------------------------
has_flag() {
    local needle="$1"; shift
    for a in "$@"; do
        [[ "${a}" == "${needle}" ]] && return 0
    done
    return 1
}

if ! has_flag "--provider" "${CLI_ARGS[@]}"; then
    CLI_ARGS+=(--provider llama_server)
fi

if ! has_flag "--base_url" "${CLI_ARGS[@]}"; then
    CLI_ARGS+=(--base_url "http://127.0.0.1:${PORT}/v1")
fi

if ! has_flag "--model_name" "${CLI_ARGS[@]}"; then
    # Priority: --model-path -> --filename
    if [[ -n "${MODEL_PATH}" ]]; then
        stem="$(basename "${MODEL_PATH}")"
    elif [[ -n "${FILENAME}" ]]; then
        stem="${FILENAME}"
    else
        stem=""
    fi
    stem="${stem%.gguf}"; stem="${stem%.GGUF}"
    [[ -n "${stem}" ]] && CLI_ARGS+=(--model_name "${stem}")
fi

# ------------------------------------------------------------------------------
# 10) Run the CLI (foreground; the trap shuts the server down when it finishes)
# ------------------------------------------------------------------------------
cd "${REPO_ROOT}"
log "Running CLI: python -m src.rref.cli ${CLI_ARGS[*]}"
python -m src.rref.cli "${CLI_ARGS[@]}"
# Everything below only runs if the CLI succeeds; the trap shuts the server down in every case.
log "CLI finished."