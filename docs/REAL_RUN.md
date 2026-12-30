# Running AEGIS on real traces + a real model

The offline benchmark (`aegis bench`) runs on a deterministic mock provider and a
synthetic corpus, so its headline numbers are a **mechanism demonstration**, not a
real-world claim (see [RESULTS.md](RESULTS.md) and [EVALUATION.md](EVALUATION.md)).
This page is the **turnkey path to real external-validity numbers** — the one
experiment that moves AEGIS from "proven plumbing" to "proven idea." Every code
path here is built and tested; you supply a real trace file and (optionally) a real
local model.

## 1. Ingesting real traces

`aegis/datasets.py` loads real conversation/agent logs into AEGIS `Scenario`s.
Supported line formats in a JSONL file:

- OpenAI: `{"messages": [{"role": "user", "content": "..."}, ...]}`
- ShareGPT: `{"conversations": [{"from": "human", "value": "..."}, ...]}`

Duplication and difficulty are **measured from the data**, never injected:

```python
from aegis.datasets import load_trace_corpus, corpus_stats
scenarios = load_trace_corpus("your_traces.jsonl")
print(corpus_stats(scenarios))   # -> natural_duplication_rate, n_unique_prompts, ...
```

## 2. Offline dry-run (no model, no network)

A 30-conversation sample ships in `data/sample_traces.jsonl` so the whole path is
demonstrable offline:

```bash
python -m aegis.real_bench --traces data/sample_traces.jsonl --out artifacts/real
```

**Honest result on the sample** (mock provider + hashing embedder over a
*real-shaped* corpus): the sample's **natural duplication is 12.1%** (29 unique of
33 prompts), and AEGIS saves **10.6% of cost** at a **0.121 hit-rate** (all exact),
with `0/30` regressions and safety `1.0`. This is the realistic ballpark: at
real-world duplication rates, exact caching saves *~10%*, not the 93% you see on the
deliberately-repetitive synthetic Tier-B. Semantic value beyond exact matches
requires real embeddings (next section).

## 3. The real experiment (real model + real embeddings)

```bash
pip install -e ".[embed]"            # sentence-transformers (real embeddings)
# start a local model server, e.g. Ollama:  ollama serve  &&  ollama pull llama3.1:8b
bash scripts/real_run.sh your_traces.jsonl
```

`scripts/real_run.sh` points AEGIS at a local model (`provider=local`,
`AEGIS_LOCAL_BASE_URL=http://localhost:11434/v1`) with `embedder=st`, probes the
server, and **falls back to mock+hashing offline** if it's unreachable. With real
embeddings the semantic cache can capture paraphrase-level near-duplicates (not just
formatting variants), and with a real model the cost/latency numbers are **measured,
not modelled**.

## 3b. Hosted API (Groq free tier) and live checks

Put credentials in the repo-root `.env` (gitignored; existing shell env vars win):

```dotenv
AEGIS_PROVIDER=openai
AEGIS_BASE_URL=https://api.groq.com/openai/v1
AEGIS_API_KEY=gsk_...
AEGIS_SMALL_MODEL=openai/gpt-oss-20b
AEGIS_LARGE_MODEL=openai/gpt-oss-120b
```

Smoke-test the provider + gateway without running a full corpus:

```bash
python scripts/live_check.py
```

Check small/large generation, multi-turn context, tool_calls, JSON mode, and an
exact-cache hit through the gateway. For a full real-provider benchmark on a
labelled corpus (each line needs an `expected` answer for `ExactMatchOracle`):

```bash
python -m aegis.real_bench --traces data/live_eval.jsonl --out artifacts/live \
  --embedder hashing --oracle exact --strict
# or via the shell wrapper (reads AEGIS_PROVIDER from .env):
bash scripts/real_run.sh --strict --oracle exact data/live_eval.jsonl artifacts/live
```

A non-mock provider without an explicit oracle fails before any model call.
Groq free tier can return `429 Too Many Requests` under bursty use; the provider
retries 429/5xx/timeouts with bounded jittered backoff and a capped `Retry-After`,
then fails loud if retries are exhausted (never silently falling back to mock).

### Swap model family (GPT-OSS ↔ Qwen)

Named presets avoid editing `.env` each time:

```dotenv
AEGIS_MODEL_PRESET=qwen   # or gpt-oss; shell-explicit model vars still win per field
```

| Preset | small / large models | Notes |
|---|---|---|
| `gpt-oss` | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` | Groq production |
| `qwen` | `qwen/qwen3.8-27b` (both) | Groq preview; preset sets `reasoning_effort=none` for reliable tool calls |

```bash
make live-check PRESET=qwen
make tool-agent PRESET=qwen
python scripts/tool_agent_live.py --preset qwen
AEGIS_MODEL_PRESET=qwen bash scripts/real_run.sh --strict --oracle exact data/live_eval.jsonl artifacts/live
# BFCL: register/select the qwen IDs
make bfcl-register PRESET=qwen
make bfcl-direct PRESET=qwen
```

Explicit `AEGIS_SMALL_MODEL` / `AEGIS_LARGE_MODEL` in the caller's shell override
the preset per field (so you can mix families).

### Dual serving (different backends per route)

Point small and large at different stacks (local + cloud hybrid, or two vLLM
ports) without code changes:

```dotenv
AEGIS_SMALL_PROVIDER=local
AEGIS_LARGE_PROVIDER=openai
AEGIS_SMALL_BASE_URL=http://localhost:11434/v1
AEGIS_LARGE_BASE_URL=https://api.groq.com/openai/v1
```

Equivalent `aegis.toml` keys: `small_provider`, `large_provider`,
`small_base_url`, `large_base_url`. Per-model hosted rates can override the
built-in table via a `[pricing]` table (USD per 1k tokens; local stays $0):

```toml
[pricing]
"openai/gpt-oss-120b" = { input = 0.00033, output = 0.00071 }
```

Ops endpoints: `GET /health` (bounded 1s `/models` probe per backend, never
calls generation) and `GET /v1/models` (`aegis-auto` + small + large).
Control-plane budget: `AEGIS_COGNITIVE_BUDGET_MS` (default `15.0`); overruns
skip optional stages, escalate to large, and are flagged in `Decision`.

Caveat (verified live): `reasoning_effort` is global per config. The qwen
preset sets `"none"`, which GPT-OSS rejects (HTTP 400), so mixed-family dual
configs must leave `AEGIS_REASONING_EFFORT` empty.

### 3c. Tool agent and BFCL v3 smoke paths

```bash
make live-check     # provider + gateway smoke (6 checks)
make tool-agent     # real calculator tool call through AEGIS Gateway
make bfcl-register  # list BFCL v3 direct/AEGIS model IDs
make bfcl-direct    # tiny direct-Groq BFCL smoke
```

The AEGIS-proxied BFCL arm and the direct-vs-AEGIS comparison are documented in
[AGENT_AND_BFCL.md](AGENT_AND_BFCL.md) and [benchmarks/bfcl/README.md](../benchmarks/bfcl/README.md).

## 4. What this does and does not claim

| Run | Corpus | Model | Embedder | Numbers mean |
|---|---|---|---|---|
| `aegis bench` | synthetic (Tier-B) | mock | hashing | mechanism demo (not real savings) |
| `real_bench` (sample, offline) | real-shaped | mock | hashing | realistic *ballpark* (~10% at 12% dup) |
| `real_run.sh` + your traces + Ollama | **real** | **real** | **real** | **external-validity result** |

Only the third row is a real efficiency claim. Duplication is always reported as
*measured*; false-hit labels don't exist for unlabelled real traces, so that KPI is
reported only on the adversarial set (`aegis bench`).
