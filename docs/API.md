# AEGIS — API Reference

Three surfaces: an **HTTP gateway** (OpenAI-shaped), a **Python API** (the in-process contract), and a **CLI**. Plus the full **configuration** reference.

---

## 1. HTTP API

Served by `aegis/gateway.py::build_app(gateway)` (FastAPI, lazy import; needs the `serve` extra). Start it with `aegis gateway --host 127.0.0.1 --port 8080`. The server forces `default_cache_mode="semantic"`. This is a thin translation layer: all work is done by `Gateway.chat`.

### `POST /v1/chat/completions`

OpenAI-shaped. Request body fields (all except `messages` optional):

| Field | Type | Meaning |
|---|---|---|
| `messages` | `list[{role, content}]` | Chat messages (only field actually required). |
| `model` | `str` | Requested model → passed as `requested_model`; defaults to `config.large_model`. |
| `trace_id` | `str` | Trace to attach the span to; auto-generated (`tr_…`) if omitted. |
| `session_id` | `str` | Session id; auto-generated (`se_…`) if omitted. |
| `agent_id` | `str` | Caller id; defaults to `"http"`. |
| `cache_mode` | `str` | Per-request override: `"off"` \| `"exact"` \| `"semantic"`. |
| `tools` | `list[dict]` | Tool definitions (folded into the cache key). |

Response — standard OpenAI completion plus an `aegis` metadata block:

```json
{
  "id": "sp_…",                       // the LLM span id
  "object": "chat.completion",
  "model": "mock-large",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "ANS::…"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
  "aegis": {
    "cache_result": "miss",           // exact_hit | semantic_hit | miss
    "route_chosen": "large",          // small | large
    "similarity": 0.0,
    "verifier_pass": null,            // true | false | null
    "fail_open": false,
    "policy_applied": null,           // comma-joined policy ids, or null
    "cost": 0.0004,
    "latency_ms": 800.0               // on a HIT: measured embed+lookup overhead only
  }
}
```

**Errors & validation** (client errors are 4xx, never a masked 200 or a 500):

| Status | Condition |
|---|---|
| `400` | `messages` missing / not a non-empty list of `{role, content}` dicts; or `stream: true` (streaming is not supported). |
| `413` | total message-content length exceeds `config.max_request_chars` (default 1,000,000). |
| `422` | body is not a JSON object (FastAPI). |
| `200` | well-formed request. Fail-open applies **only** to internal faults on well-formed requests (`aegis.fail_open=true`, never masking a client error). |

`curl` example:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-large","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

> `model` is optional (defaults to `large_model`) — a deliberate divergence from OpenAI, which returns 400 on a missing model.

### `GET /metrics`

**Prometheus text exposition** (`Content-Type: text/plain; version=0.0.4`) — scrapeable:

```
# HELP aegis_requests Total requests served
aegis_requests 42
aegis_exact_hits 18
aegis_semantic_hits 6
aegis_misses 18
aegis_fail_open_count 0
aegis_fail_open_rate 0.0
aegis_cache_hit_rate 0.571
aegis_cost_saved 0.0123
```

### `GET /stats`

The same counters as a JSON object (superset, incl. `fail_open_rate` and `cache_hit_rate`):

```json
{"requests":42,"exact_hits":18,"semantic_hits":6,"misses":18,"small_routes":10,
 "large_routes":8,"fail_open_count":0,"fail_open_rate":0.0,"cache_hit_rate":0.571,"cost_saved":0.0123}
```

### `GET /admin/policies`

```json
{"enforce": false, "policies": [ { "policy_id": "…", "scope": "…", "condition": {…},
  "action": "cache-eligible", "expected_effect": {…}, "confidence": 0.75, "enabled": true } ]}
```

### `POST /admin/policies`

Replaces the engine's policy list. Body: `{"policies": [ <policy dict>, … ]}` (a bare list is also accepted). Returns `{"ok": true, "count": <n>}`. Each policy dict matches `Policy.to_dict()`.

**Auth:** if the env var `AEGIS_ADMIN_TOKEN` is set, POST requires `Authorization: Bearer <token>` (else `401`); if it is unset, POST is allowed but logs a warning. A malformed policy body returns `400` (never 500). `GET` is always open (read-only).

---

## 2. Python API

Import from the `aegis` package. All signatures below are verbatim from source.

### Configuration & store

```python
AegisConfig.load(path: str | None = None) -> AegisConfig     # TOML or defaults
AegisConfig().to_dict() -> dict
TraceStore(db_path: str = "aegis.sqlite")                    # SQLite spans/edges/decisions
```

### Gateway (the hot path)

```python
Gateway(config, store, provider=None, embedder=None, index=None, policy_engine=None)

Gateway.chat(
    messages: list[dict], *, trace_id: str, session_id: str, agent_id: str,
    requested_model: str | None = None, parent_id: str | None = None,
    cache_mode: str | None = None, tools: list[dict] | None = None,
) -> ChatResult

Gateway.metrics() -> dict
```

`ChatResult` fields: `response: ChatResponse`, `span_id`, `cache_result`, `route_chosen`, `similarity`, `verifier_pass: Optional[bool]`, `fail_open: bool`, `policy_applied: Optional[str]`.

### Providers

```python
get_provider(config) -> LLMProvider          # "mock" (default) | "local"/"ollama" | "openai"/…
MockProvider()                                # deterministic, offline, free
OpenAICompatibleProvider(base_url, api_key="", timeout=60.0, client=None)
LocalLLMProvider(base_url="http://localhost:11434/v1", timeout=120.0, client=None)   # _free=True (cost 0)
provider.complete(request: ChatRequest) -> ChatResponse
```

### Agent & workload (M0)

```python
MockAgent(gateway, store, agent_id="mock").run(scenario, session_id=None) -> str  # trace_id
run_workload(agent: MockAgent, scenarios) -> list[str]

generate_workload(n, seed=42, duplication=0.3, hard_frac=0.3, failure_frac=0.1, tier="A") -> list[Scenario]
generate_tier_b(n, seed=42, paraphrase_rate=0.45) -> list[Scenario]   # emergent Zipf duplication
adversarial_pairs(n, seed=42) -> list[tuple[str, str, bool]]          # (a, b, same_answer)
```

### Miner (M3)

```python
miner.mine_policies(store, min_support=3) -> list[Policy]     # interpretable arm
miner.run(store, config) -> list[Policy]                      # mine + persist to config.policy_path
miner.compare_methods(store, config, min_support=3) -> dict   # RQ1: interpretable vs learned + overlap
miner.failure_report(store) -> dict
miner.build_graph(store) -> dict
miner.node2vec_ablation(store, dim=32, k_clusters=4, seed=42) -> dict
```

### Eval (M4)

```python
# Plane A — free, deterministic, reuses recorded traces
replay_decision_layer(baseline_store, config) -> dict         # cost saved %, hit rates, honest latency
safety_invariants(store) -> dict                              # illegal_tool / schema / non_terminate / loop / pass_rate
harness_regression(store_a, store_b, tolerance=0.0) -> dict   # normalized-trajectory diff (determinism)

# Plane B — bounded, paid-once generation
quality_eval(scenarios_or_prompts, config, provider=None) -> dict   # down-route quality delta
false_hit_eval(pairs, config, verifier=None) -> dict                # semantic-cache correctness risk

# Distilled judge
DistilledJudge(embedder, dim=None, epochs=200, lr=0.5, seed=42, l2=1e-4)
  .train(texts, labels) -> DistilledJudge
  .score(text) -> float           # P(good)
  .score_batch(texts) -> list[float]
  .calibration(texts, labels, bins=10) -> {"ece":…, "brier":…}
three_way_eval(student_preds, teacher_preds, gold) -> dict          # student/teacher/gold kappas
quality_label_from_answer(answer: str) -> int                       # 1 canonical, 0 degraded

# KPI assembly (M4 -> M5)
compute_kpis(baseline_store, treatment_store, gateway_metrics=None,
             plane_a=None, quality=None, false_hit=None, config=None) -> dict
```

### Common flows

**Run a workload into a store:**

```python
from aegis.config import AegisConfig
from aegis.store import TraceStore
from aegis.gateway import Gateway
from aegis.mock_agent import MockAgent, run_workload
from aegis.workload import generate_workload

cfg = AegisConfig.load("aegis.toml")
store = TraceStore("run.sqlite")
gw = Gateway(cfg, store)                       # provider/embedder/index auto-built from cfg
ids = run_workload(MockAgent(gw, store), generate_workload(200, seed=42))
```

**Call the gateway in-process:**

```python
res = gw.chat(
    [{"role": "user", "content": "What is the capital of France?"}],
    trace_id="tr_demo", session_id="se_demo", agent_id="demo",
)
print(res.cache_result, res.route_chosen, res.response.text, res.response.cost)
```

**Mine policies, then evaluate:**

```python
from aegis import miner
from aegis.eval_plane_a import replay_decision_layer, safety_invariants
from aegis.eval_plane_b import quality_eval

policies = miner.run(store, cfg)               # -> cfg.policy_path
rq1      = miner.compare_methods(store, cfg)
plane_a  = replay_decision_layer(store, cfg)   # free cost/latency counterfactual
safety   = safety_invariants(store)
quality  = quality_eval(["What is the capital of France?"], cfg)
```

---

## 3. CLI reference

From `aegis/cli.py::build_parser`. Global option (before the subcommand): `--config PATH` (default `aegis.toml`). Invoke as `aegis <cmd>` or `python -m aegis.cli <cmd>`.

| Command | Flag | Default | Meaning |
|---|---|---|---|
| **bench** — full pipeline → `artifacts/{kpis.json, report.html}` | `--n` | `300` | scenarios per corpus (Tier-A + Tier-B) |
| | `--seed` | `42` | RNG seed (reproducibility) |
| | `--duplication` | `0.35` | Tier-A planted exact-duplicate probability |
| | `--hard-frac` | `0.3` | Tier-A fraction of hard prompts |
| | `--failure-frac` | `0.12` | Tier-A injected-failure probability |
| | `--gold` | `None` | optional human gold-label file (json/csv) for the judge |
| | `--out` | `artifacts` | output directory |
| **mock** — generate + run a workload into a db | `--n` | `200` | scenarios |
| | `--seed` | `42` | RNG seed |
| | `--db` | `aegis.sqlite` | output trace db |
| | `--cache-mode` | `semantic` | gateway cache mode (`off`/`exact`/`semantic`) |
| **mine** — mine policies + print failure report | `--db` | `aegis.sqlite` | input trace db (writes `config.policy_path`) |
| **report** — render HTML from a kpis bundle | `--kpis` | `artifacts/kpis.json` | input bundle |
| | `--out` | `artifacts/report.html` | output HTML |
| **gateway** — serve the OpenAI-compatible gateway (needs `.[serve]`) | `--host` | `127.0.0.1` | bind host |
| | `--port` | `8080` | bind port |
| **test** — run the test suite | — | — | `pytest -q` |

---

## 4. Configuration reference

`AegisConfig` (`aegis/config.py`) is the single source of truth. `AegisConfig.load(path)` reads `aegis.toml` (one level of `[section]` tables is flattened onto the flat dataclass; unknown keys ignored) and returns defaults if the file is absent. Every field has a default, so AEGIS runs with zero config.

| Field | Default | Meaning |
|---|---|---|
| `db_path` | `"aegis.sqlite"` | SQLite trace store path |
| `artifacts_dir` | `"artifacts"` | output directory for artifacts |
| `embedder` | `"hashing"` | `"hashing"` (offline default, no deps) \| `"st"` (sentence-transformers, extra `embed`) |
| `embedding_dim` | `256` | hashing embedder dimension |
| `ann` | `"brute"` | ANN backend: `"brute"` (default) \| `"hnsw"` (extra `fast`) |
| `cache_store` | `"memory"` | exact-cache store: `"memory"` (default) \| `"redis"` (extra `cache`) |
| `redis_url` | `"redis://localhost:6379/0"` | Redis URL when `cache_store="redis"` |
| `default_cache_mode` | `"exact"` | per-route default: `"off"` \| `"exact"` \| `"semantic"` |
| `similarity_threshold` | `0.83` | semantic-cache cosine threshold (fixed default prior; not dev-tuned in this release) |
| `cache_ttl_s` | `3600.0` | cache entry TTL (seconds) |
| `cache_max_entries` | `10000` | exact-cache LRU cap |
| `provider` | `"mock"` | `"mock"` (offline) \| `"local"`/`"ollama"` \| `"openai"`/`"anthropic"`/`"azure"` |
| `provider_base_url` | `""` | base URL for hosted OpenAI-compatible endpoints |
| `local_base_url` | `"http://localhost:11434/v1"` | local LLM server URL (Ollama/LM Studio/llama.cpp/vLLM) |
| `small_model` | `"mock-small"` | cheap model name (down-route target) |
| `large_model` | `"mock-large"` | strong model name (default) |
| `router` | `"heuristic"` | `"heuristic"` (default) \| `"judge_gated"` \| `"learned"` (stretch, falls back to heuristic) |
| `router_escalate_on_uncertainty` | `True` | `judge_gated`: escalate low-confidence small routes to large |
| `policy_path` | `"artifacts/policies.json"` | mined-policy file (read by gateway, written by miner) |
| `policy_enforce` | `False` | **shadow by default**; `True` lets policies change behavior (DESIGN §9.3) |
| `judge_dim` | `256` | distilled-judge feature dimension |
| `judge_epochs` | `200` | judge GD epochs |
| `judge_lr` | `0.5` | judge learning rate |
| `seed` | `42` | global RNG seed |

### Environment overrides

`AegisConfig.load` overlays these over the TOML file (env wins), so containers/CI can reconfigure without editing files:

| Env var | Overrides | Notes |
|---|---|---|
| `AEGIS_PROVIDER` | `provider` | `mock` / `local` / `ollama` / `openai` / … |
| `AEGIS_CACHE_STORE` | `cache_store` | `memory` / `redis` (consumed by docker-compose) |
| `AEGIS_REDIS_URL` | `redis_url` | Redis URL |
| `AEGIS_LOCAL_BASE_URL` | `local_base_url` | local LLM server |
| `AEGIS_BASE_URL` | `provider_base_url` | hosted endpoint |

Also read directly (not config fields):

| Env var | Applies | Effect |
|---|---|---|
| `AEGIS_API_KEY` | hosted provider | bearer token (empty ⇒ no auth header) |
| `AEGIS_ADMIN_TOKEN` | gateway `POST /admin/policies` | when set, requires `Authorization: Bearer <token>` (else 401); unset ⇒ 401 unless `AEGIS_ALLOW_INSECURE_LOCAL_ADMIN=true` |

Local/hosted providers speak the OpenAI `/v1/chat/completions` shape; `LocalLLMProvider` requires no key and reports `cost = 0.0` (the negligible-runtime-cost path AEGIS is built around).
