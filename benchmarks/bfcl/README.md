# BFCL v3 (bfcl-eval) smoke integration

Runs BFCL v3 against:
- **direct Groq** (baseline), and
- **AEGIS gateway** (treatment), which forwards to the same Groq model.

## Why isolated venv
`bfcl-eval==2025.6.8` (BFCL v3) pins old deps (`numpy==1.26.4`, etc.). Install it in its own venv.

## Setup
```bash
cd /Users/pranay/Pranay/DTU/BTP_Pranay
uv venv benchmarks/bfcl/.venv --python 3.11
uv pip install --python benchmarks/bfcl/.venv/bin/python -r benchmarks/bfcl/requirements.txt
```

## Run a tiny smoke subset (Groq)
Repo `.env` provides `AEGIS_API_KEY`, `AEGIS_BASE_URL` (Groq), and `AEGIS_LARGE_MODEL`.
Registered model IDs follow `groq-<model-slug>-direct-FC` / `-aegis-FC`; run `register` to see them for your `.env`:
```bash
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py register
```

Direct baseline (2 cases):
```bash
export BFCL_PROJECT_ROOT="$PWD/artifacts/bfcl_direct"
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py generate \
  --model groq-openai-gpt-oss-120b-direct-FC \
  --test-category simple --limit 2 --allow-overwrite
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py evaluate \
  --model groq-openai-gpt-oss-120b-direct-FC \
  --test-category simple
```

AEGIS treatment (start gateway first):
```bash
# terminal 1
python -m aegis.cli --config aegis.toml gateway --host 127.0.0.1 --port 8080

# terminal 2
export BFCL_PROJECT_ROOT="$PWD/artifacts/bfcl_aegis"
export AEGIS_BFCL_BASE_URL="http://127.0.0.1:8080/v1"
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py generate \
  --model groq-openai-gpt-oss-120b-aegis-FC \
  --test-category simple --limit 2 --allow-overwrite
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py evaluate \
  --model groq-openai-gpt-oss-120b-aegis-FC \
  --test-category simple
curl -s http://127.0.0.1:8080/stats
```

## Notes
- Use small `--limit` first (Groq free tier rate limits).
- BFCL v3 category names are `simple`, `parallel`, `multiple`, `multi_turn_base`, etc. (no `simple_python`).
- The AEGIS handler ignores `AEGIS_BASE_URL` on purpose; that variable points upstream, so using it would bypass the gateway.
- Repeat the AEGIS generate command to see exact-cache hits and zero upstream calls in `/stats`.
- See `docs/AGENT_AND_BFCL.md` for design choices and the smoke comparison.
