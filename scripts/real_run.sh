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
# provider + hashing embedder (with a warning), so it always runs (just with
# synthetic model outputs). Pass --strict to make an unreachable local/API
# model exit non-zero instead of silently falling back. The trace corpus itself
# is always real either way.
#
# Usage:
#   scripts/real_run.sh [--strict] [TRACES_JSONL] [OUT_DIR]
# Defaults:
#   TRACES_JSONL = data/sample_traces.jsonl   (bundled realistic sample)
#   OUT_DIR      = artifacts/real
set -euo pipefail
cd "$(dirname "$0")/.."

STRICT=0
ORACLE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --strict)
      STRICT=1
      shift
      ;;
    --oracle)
      if [[ $# -lt 2 ]]; then echo "[real_run] --oracle needs a value" >&2; exit 2; fi
      ORACLE="$2"
      shift 2
      ;;
    --oracle=*)
      ORACLE="${1#--oracle=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "[real_run] unknown option: $1" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

TRACES="${1:-data/sample_traces.jsonl}"
OUT="${2:-artifacts/real}"

# Local OpenAI-compatible endpoint (Ollama default). Override by exporting
# AEGIS_LOCAL_BASE_URL before calling this script.
export AEGIS_LOCAL_BASE_URL="${AEGIS_LOCAL_BASE_URL:-http://localhost:11434/v1}"

# Resolve provider: explicit env wins, then repo .env, else local (Ollama).
ENV_FILE_PROVIDER=""
if [[ -f .env ]]; then
  ENV_FILE_PROVIDER="$(sed -n 's/^[[:space:]]*AEGIS_PROVIDER[[:space:]]*=[[:space:]]*//p' .env | tail -n1 | sed -E 's/[[:space:]]+#.*$//; s/^["'\''"]//; s/["'\''"]$//; s/[[:space:]]+$//')"
fi
CONFIGURED_PROVIDER="${AEGIS_PROVIDER:-${ENV_FILE_PROVIDER:-local}}"
EMBEDDER="${AEGIS_EMBEDDER:-hashing}"

case "${CONFIGURED_PROVIDER}" in
  openai|anthropic|azure)
    # Hosted OpenAI-compatible API (e.g. Groq): no local server probe; .env
    # supplies AEGIS_BASE_URL / AEGIS_API_KEY / model names.
    PROVIDER="${CONFIGURED_PROVIDER}"
    echo "[real_run] hosted provider=${PROVIDER} (from env/.env); skipping local probe"
    ;;
  mock)
    PROVIDER="mock"
    EMBEDDER="hashing"
    echo "[real_run] provider=mock requested explicitly"
    ;;
  *)
    # Local OpenAI-compatible endpoint (Ollama default). Override by exporting
    # AEGIS_LOCAL_BASE_URL before calling this script.
    export AEGIS_LOCAL_BASE_URL="${AEGIS_LOCAL_BASE_URL:-http://localhost:11434/v1}"
    export AEGIS_PROVIDER="local"
    PROVIDER="local"
    if [[ "${EMBEDDER}" == "hashing" ]]; then
      EMBEDDER="st"
    fi
    # Reachability probe: is the local model server up?
    BASE_ROOT="${AEGIS_LOCAL_BASE_URL%/v1}"
    if command -v curl >/dev/null 2>&1 && curl -sf -m 2 "${BASE_ROOT}" >/dev/null 2>&1; then
      echo "[real_run] local model server reachable at ${AEGIS_LOCAL_BASE_URL} -> provider=local, embedder=${EMBEDDER}"
    else
      if [[ "${STRICT}" -eq 1 ]]; then
        echo "[real_run] STRICT: local/API model unreachable at ${AEGIS_LOCAL_BASE_URL}; refusing to fall back to mock." >&2
        exit 1
      fi
      echo "[real_run] no local model server at ${AEGIS_LOCAL_BASE_URL}; falling back to OFFLINE mock provider + hashing embedder (use --strict to fail instead)." >&2
      echo "[real_run] (start Ollama + 'pip install -e .[embed]' for a real model + real embeddings)" >&2
      export AEGIS_PROVIDER="mock"
      PROVIDER="mock"
      EMBEDDER="hashing"
    fi
    ;;
esac

ARGS=(--traces "${TRACES}" --out "${OUT}" --provider "${PROVIDER}" --embedder "${EMBEDDER}")
if [[ "${STRICT}" -eq 1 ]]; then
  ARGS+=(--strict)
fi
if [[ -n "${ORACLE}" ]]; then
  ARGS+=(--oracle "${ORACLE}")
fi

echo "[real_run] traces=${TRACES}  out=${OUT}  provider=${PROVIDER}  embedder=${EMBEDDER}  strict=${STRICT}"
exec python3 -m aegis.real_bench "${ARGS[@]}"
