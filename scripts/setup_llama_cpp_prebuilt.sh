#!/usr/bin/env bash
# ==============================================================================
# scripts/setup_llama_cpp_prebuilt.sh
#
# Downloads the prebuilt llama.cpp CUDA binaries from the ai-dock repository,
# extracts them, and records the path of the `llama-server` binary.
#
# Usage (Kaggle notebook cell):
#   !bash scripts/setup_llama_cpp_prebuilt.sh
#
# Customization via env:
#   LLAMA_SERVER_DIR      : Install directory   (default: /tmp/llama.cpp-prebuilt)
#   LLAMA_CPP_RELEASE     : ai-dock release     (default: v0.4.0)
#   LLAMA_CPP_VARIANT     : cuda-12.8-amd64 | cuda-12.4-amd64 | ...
# ==============================================================================
set -euo pipefail

LLAMA_SERVER_DIR="${LLAMA_SERVER_DIR:-/tmp/llama.cpp-prebuilt}"
LLAMA_CPP_RELEASE="${LLAMA_CPP_RELEASE:-v0.4.0}"
LLAMA_CPP_VARIANT="${LLAMA_CPP_VARIANT:-cuda-12.8-amd64}"

TARBALL_NAME="llama.cpp-${LLAMA_CPP_RELEASE}-${LLAMA_CPP_VARIANT}.tar.gz"
DOWNLOAD_URL="https://github.com/ai-dock/llama.cpp-cuda/releases/download/${LLAMA_CPP_RELEASE}/${TARBALL_NAME}"

log() { echo -e "\033[1;32m[setup_llama_server]\033[0m $*"; }
err() { echo -e "\033[1;31m[setup_llama_server][ERROR]\033[0m $*" >&2; }

mkdir -p "${LLAMA_SERVER_DIR}"
cd "${LLAMA_SERVER_DIR}"

# --- Idempotency: exit if the binary is already installed ---
if [[ -f ".server_bin_path" ]]; then
    EXISTING_BIN="$(cat .server_bin_path 2>/dev/null || true)"
    if [[ -n "${EXISTING_BIN}" && -x "${EXISTING_BIN}" ]]; then
        log "Binary already installed: ${EXISTING_BIN}"
        exit 0
    fi
fi

# --- Download ---
if [[ ! -f "${TARBALL_NAME}" ]]; then
    log "Downloading: ${DOWNLOAD_URL}"
    wget -q --show-progress -O "${TARBALL_NAME}" "${DOWNLOAD_URL}"
else
    log "Tarball already exists, not downloading again: ${TARBALL_NAME}"
fi

# --- Extract ---
log "Extracting: ${TARBALL_NAME}"
tar -xzf "${TARBALL_NAME}"

# --- Find the binary (in the ai-dock archive it is usually <variant>/llama-server) ---
SERVER_BIN="$(find "${LLAMA_SERVER_DIR}" -type f -name 'llama-server' -perm -u+x | head -n1 || true)"
if [[ -z "${SERVER_BIN}" ]]; then
    err "Could not find the llama-server binary in the archive."
    err "Check the archive contents: tar -tzf ${TARBALL_NAME} | head"
    exit 1
fi

# --- The directory containing the binary's .so libraries is critical ---
# We do not move the binary; llama-server needs the libggml*.so files next to it.
chmod +x "${SERVER_BIN}"
echo "${SERVER_BIN}" > "${LLAMA_SERVER_DIR}/.server_bin_path"

# --- Record all directories that contain .so files ---
# In the ai-dock tarball the binary and the .so files may not be in the same
# directory; we will add these directories to LD_LIBRARY_PATH so the loader works.
SO_DIRS_FILE="${LLAMA_SERVER_DIR}/.server_lib_dirs"
: > "${SO_DIRS_FILE}"
find "${LLAMA_SERVER_DIR}" -type f \( -name '*.so' -o -name '*.so.*' \) -printf '%h\n' \
    | sort -u > "${SO_DIRS_FILE}"
log "Library directories recorded (${SO_DIRS_FILE}):"
while IFS= read -r d; do log "  - $d"; done < "${SO_DIRS_FILE}"

log "Binary found: ${SERVER_BIN}"
log "Path recorded: ${LLAMA_SERVER_DIR}/.server_bin_path"
log "Setup complete. Now call the start script."