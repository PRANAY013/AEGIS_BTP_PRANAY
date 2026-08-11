#!/usr/bin/env bash
# Turnkey: point AEGIS at a REAL trace corpus (+ a real local model, if available).
#
# This is the one-command "external validity" path. The offline `aegis bench`
# uses synthetic corpora; this runs the SAME pipeline over REAL traces and, when
# a local model server is reachable, against a REAL model with REAL embeddings.
#
# For a REAL model + REAL embeddings you need:
#   1. A local OpenAI-compatible model server running, e.g. Ollama:
#        ollama serve &
#        ollama pull qwen2.5:1.5b   # small model
#        ollama pull llama3.1:8b    # large model
#   2. Real sentence-transformers embeddings:
#        pip install -e '.[embed]'
#
# If neither is present this script FALLS BACK to the fully-offline mock
# provider + hashing embedder, so it always runs (just with synthetic model
# outputs). The trace corpus itself is always real either way.
#
# Usage:
#   scripts/real_run.sh [TRACES_JSONL] [OUT_DIR]
# Defaults:
#   TRACES_JSONL = data/sample_traces.jsonl   (bundled realistic sample)
#   OUT_DIR      = artifacts/real
set -euo pipefail
cd "$(dirname "$0")/.."

TRACES="${1:-data/sample_traces.jsonl}"
OUT="${2:-artifacts/real}"

# Local OpenAI-compatible endpoint (Ollama default). Override by exporting
# AEGIS_LOCAL_BASE_URL before calling this script.
export AEGIS_LOCAL_BASE_URL="${AEGIS_LOCAL_BASE_URL:-http://localhost:11434/v1}"

# Config selecting a REAL local model + REAL embeddings. We only USE these if the
# local server is actually reachable; otherwise we fall back to mock + hashing so
# the run never hangs on a dead endpoint.
export AEGIS_PROVIDER="local"
PROVIDER="local"
EMBEDDER="st"

# Reachability probe: is the local model server up?
BASE_ROOT="${AEGIS_LOCAL_BASE_URL%/v1}"
if command -v curl >/dev/null 2>&1 && curl -sf -m 2 "${BASE_ROOT}" >/dev/null 2>&1; then
  echo "[real_run] local model server reachable at ${AEGIS_LOCAL_BASE_URL} -> provider=local, embedder=st"
else
  echo "[real_run] no local model server at ${AEGIS_LOCAL_BASE_URL}; falling back to OFFLINE mock provider + hashing embedder."
  echo "[real_run] (start Ollama + 'pip install -e .[embed]' for a real model + real embeddings)"
  export AEGIS_PROVIDER="mock"
  PROVIDER="mock"
  EMBEDDER="hashing"
fi

echo "[real_run] traces=${TRACES}  out=${OUT}  provider=${PROVIDER}  embedder=${EMBEDDER}"
exec python3 -m aegis.real_bench \
  --traces "${TRACES}" \
  --out "${OUT}" \
  --provider "${PROVIDER}" \
  --embedder "${EMBEDDER}"
