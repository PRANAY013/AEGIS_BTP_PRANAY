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

## Preregistered multi-category split (Step 5)

Generate/refresh the deterministic group-disjoint split manifest (offline, no
API calls; run from the isolated venv so BFCL prompt files are available):

```bash
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py prereg \
  --out benchmarks/bfcl/prereg_bfcl_v3.json --seed 42 --min-test 250
```

The committed manifest covers 1800 cases across 4 single-turn and 4 multi-turn
categories: train=690, cal=385, test=725, `prereg_sha256 =
1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`. Groups are
sorted tool-function names (single-turn) or `involved_classes` (multi-turn),
scoped per category, so no group crosses splits and every category appears in
each split. Do not regenerate/edit the manifest after inspecting test results.

Run only the preregistered test split:

```bash
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py generate \
  --model <registered-model-id> \
  --from-prereg benchmarks/bfcl/prereg_bfcl_v3.json --split test --allow-overwrite
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py evaluate \
  --model <registered-model-id> \
  --from-prereg benchmarks/bfcl/prereg_bfcl_v3.json
```

`--test-category` on `generate`/`evaluate` also accepts a comma-separated list
(e.g. `simple,multi_turn_base`). `--limit N` still works without a manifest.

## Notes
- Use small `--limit` first (Groq free tier rate limits).
- BFCL v3 category names are `simple`, `parallel`, `multiple`, `multi_turn_base`, etc. (no `simple_python`).
- The AEGIS handler ignores `AEGIS_BASE_URL` on purpose; that variable points upstream, so using it would bypass the gateway.
- Repeat the AEGIS generate command to see exact-cache hits and zero upstream calls in `/stats`.
- See `docs/AGENT_AND_BFCL.md` for design choices and the smoke comparison.
