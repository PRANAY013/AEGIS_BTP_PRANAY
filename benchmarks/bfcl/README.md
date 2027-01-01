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

With no `--test-category`, both commands default to the single category
`simple` (`--test-category` also accepts comma-separated lists or BFCL
collections like `multi_turn`). `--preset qwen` swaps to `qwen/qwen3.8-27b` and
applies `reasoning_effort="none"` identically to direct and AEGIS handlers; the
requested `--model` must match the registered ID for the resolved API model.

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

(`--limit` runs write `test_case_ids_to_generate.json` under the resolved
`BFCL_PROJECT_ROOT`; result files from that category are quarantined to
`.pre_run.bak` first so stale rows cannot merge into the subset.)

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

The committed manifest covers 1800 cases across 8 Python non-live categories
(4 single-turn + 4 multi-turn): train=690, cal=385, test=725, `prereg_sha256 =
1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`. **Scope:**
excludes `irrelevance`, `java`, `javascript`, and all `live_*` categories; only
the 8 concrete manifest categories are available to split runs. Groups are sorted
tool-function names (single-turn) or `involved_classes` (multi-turn), scoped per
category, so no group crosses splits and every category appears in each split.
Splits target ~40/20/40 **by group count**, not case count, so case fractions can
skew (e.g. `multi_turn_miss_func` is 61/46/93 cases = ~30.5%/23%/46.5%). Report
per-category counts. `prereg` refuses to overwrite an existing manifest unless
`--force` is passed; the manifest is verified (schema, hash, partition, counts)
before every generate/evaluate run. Do not regenerate/edit the manifest after
inspecting test results.

Run only the preregistered test split (separate `BFCL_PROJECT_ROOT` per arm;
stale category result files are quarantined before a split run because upstream
BFCL merges on `allow_overwrite + run_ids`):

```bash
export BFCL_PROJECT_ROOT="$PWD/artifacts/bfcl_aegis_test"
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py generate \
  --model <registered-model-id> \
  --from-prereg benchmarks/bfcl/prereg_bfcl_v3.json --split test --allow-overwrite
benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py evaluate \
  --model <registered-model-id> \
  --from-prereg benchmarks/bfcl/prereg_bfcl_v3.json --split test
```

`evaluate --from-prereg` requires the result file to contain exactly the
manifest IDs for that split/category (extra merged/stale IDs and missing IDs are
rejected), continues scoring other categories if one is missing, and writes
`$BFCL_PROJECT_ROOT/score/<model>/aegis_score_summary.json` with manifest
hash/model/API model/split/seed/counts/per-category accuracy/errors.
`--test-category` on `generate`/`evaluate` accepts a comma-separated list or
collection name (e.g. `simple,multi_turn_base`, `multi_turn`), restricted to
manifest categories when `--from-prereg` is used. `--limit N` works without a
manifest and cannot be combined with `--from-prereg`. `--preset qwen` sets
`reasoning_effort="none"` for both direct and AEGIS handlers; unknown presets
fail loudly. The manifest `seed` (42) is the split seed; `generate` has no
sampling-seed flag yet (temperature default 0.001), so a ≥10-seed live protocol
is not implemented.

## Notes
- Use small `--limit` first (Groq free tier rate limits).
- BFCL v3 category names are `simple`, `parallel`, `multiple`, `multi_turn_base`, etc. (no `simple_python`).
- The AEGIS handler ignores `AEGIS_BASE_URL` on purpose; that variable points upstream, so using it would bypass the gateway.
- Repeat the AEGIS generate command to see exact-cache hits and zero upstream calls in `/stats`.
- See `docs/AGENT_AND_BFCL.md` for design choices and the smoke comparison.
