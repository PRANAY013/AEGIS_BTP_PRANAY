# AEGIS — API Reference

Three surfaces: an **HTTP gateway** (OpenAI-shaped), a **Python API** (the in-process contract), and a **CLI**. Plus the full **configuration** reference.

---

## 1. HTTP API

Served by `aegis/gateway.py::build_app(gateway)` (FastAPI, lazy import; needs the `serve` extra). Start it with `aegis gateway --host 127.0.0.1 --port 8080`. The server forces `default_cache_mode="semantic"`. This is a thin translation layer: all work is done by `Gateway.chat`.

### `POST /v1/chat/completions`

OpenAI-shaped. Request body fields (all except `messages` optional):

| Field | Type | Meaning |
|---|---|---|
| `messages` | `list[{role, content, …}]` | Chat messages (only field actually required). `content` may be a string, `null`, or OpenAI content-parts list; optional `tool_calls` must be a list. |
| `model` | `str` | Requested model → passed as `requested_model`; defaults to `config.large_model`. |
| `trace_id` | `str` | Trace to attach the span to; auto-generated (`tr_…`) if omitted. |
| `session_id` | `str` | Session id; auto-generated (`se_…`) if omitted. |
| `agent_id` | `str` | Caller id; defaults to `"http"`. |
| `cache_mode` | `str` | Per-request override: `"off"` \| `"exact"` \| `"semantic"`. |
| `tools` | `list[dict]` | Tool definitions (folded into the cache key). |
| `tool_choice` | `str \| dict` | Tool-selection hint passed through (e.g. `"auto"`, forced function). |
| `temperature` | `float` | Sampling temperature; default `0.0` (part of request identity). |
| `top_p` | `float` | Nucleus sampling; default `1.0`. |
| `max_tokens` | `int` | Completion cap; default `512`. |
| `stop` | `list[str]` | Stop sequences (optional). |
| `response_format` | `dict` | OpenAI response format (e.g. JSON mode), passed through. |
| `seed` | `int` | Sampling seed passed through (if provider supports it). |
| `reasoning_effort` | `str` | Per-request override; otherwise `config.reasoning_effort` is used. |

Response — standard OpenAI completion plus an `aegis` metadata block:

```json
{
  "id": "sp_…",                       // the LLM span id
  "object": "chat.completion",
  "model": "mock-large",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "ANS::…",
      "tool_calls": [ /* present when the model emits tool calls */ ]
    },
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
    "latency_ms": 800.0,              // on a HIT: measured embed+lookup overhead only
    "cognitive_latency_ms": 0.4,      // measured control-plane overhead
    "budget_exceeded": false,
    "stage_latency_ms": {},           // measured per-stage timings when available
    "atp_risk_score": null,           // calibrated only; null when uncalibrated
    "atp_small_prob": null,
    "atp_conformal_set": null,
    "ger_lesson_ids": [],             // injected/considered context ids (or placebo/flat ids)
    "agent_tier": "standard"          // probation | standard | trusted
  }
}
```

On a tool-call message with no text, `message.content` is `null` and
`message.tool_calls` is included.

**Errors & validation** (client errors are 4xx, never a masked 200 or a 500):

| Status | Condition |
|---|---|
| `400` | `messages` missing / not a non-empty list of `{role, content}` dicts (role string; content string/null/content-parts; optional `tool_calls` list); or `stream: true` (streaming is not supported). |
| `413` | serialized request-size proxy exceeds `max_request_chars` (default 1,000,000): message text + serialized `tool_calls` + **all other request fields** (`tools`, `response_format`, model, etc.). |
| `422` | body is not a JSON object / malformed JSON (FastAPI). |
| `502` / `503` | upstream provider failure mapped from `ProviderError.status_code` (e.g. 429/5xx after bounded retries; never an empty 200). |
| `200` | well-formed request. Fail-open applies **only** to internal AEGIS faults on well-formed requests (`aegis.fail_open=true`, never masking a client error). |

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
aegis_cognitive_latency_p95_ms 0.4
aegis_budget_exceeded_count 0
aegis_budget_exceeded_rate 0.0
```

### `GET /stats`

The full metrics dict as JSON (superset of the Prometheus gauges): base counters
plus per-route/tier counters, `fail_open_rate`, `cache_hit_rate`, `cost_saved`,
`budget_exceeded_count`, `budget_exceeded_rate`, and cognitive latency
percentiles/mean/max over a bounded 4096-sample ring buffer (`cognitive_latency_p50_ms`,
`cognitive_latency_p95_ms`, `cognitive_latency_mean_ms`, `cognitive_latency_max_ms`).
A fail-open rate above the warning threshold logs a WARNING.

### `GET /health`

Liveness + readiness snapshot. Never calls generation: for HTTP backends it issues
one bounded (default 1s) `GET /models` probe per backend and reports whether the
configured model is listed. Fields: `status` (`"ok"` or `"degraded"` if any backend
is unreachable), `backends` (list of `{backend, provider_type, reachable,
model_listed, detail, base_url?}`), `small_model`, `large_model`, `provider`,
`small_provider`, `large_provider`, `cognitive_budget_ms`, and `metrics` (the
`/stats` dict). Mock/injected providers report `reachable=true`/`detail="mock_offline"`
or `reachable=null`/`detail="probe_not_supported"` rather than faking a network probe.

### `GET /v1/models`

OpenAI-shaped list: `{"object": "list", "data": [{"id": ..., "object": "model",
"owned_by": "aegis", "created": 0}]}` containing `aegis-auto` plus configured
`small_model` and `large_model` (deduplicated).

### `GET /admin/policies`

```json
{"enforce": false, "policies": [ { "policy_id": "…", "scope": "…", "condition": {…},
  "action": "cache-eligible", "expected_effect": {…}, "confidence": 0.75, "enabled": true } ]}
```

### `POST /admin/policies`

Replaces the engine's policy list. Body: `{"policies": [ <policy dict>, … ]}` (a bare list is also accepted). Returns `{"ok": true, "count": <n>}`. Each policy dict matches `Policy.to_dict()`.

**Auth:** if the env var `AEGIS_ADMIN_TOKEN` is set, POST requires `Authorization: Bearer <token>` (else `401`). If it is unset, POST is **fail-closed** (`401`) unless the config field `allow_insecure_local_admin` is explicitly enabled via `AEGIS_ALLOW_INSECURE_LOCAL_ADMIN=true` (also settable as the TOML field); in that explicit local-dev opt-in POST is accepted and logs a warning. A malformed policy body returns `400` (never 500). `GET` is always open (read-only).

---

## 2. Python API

Import from the `aegis` package. All signatures below are verbatim from source.

### Configuration & store

```python
AegisConfig.load(path: str | None = None) -> AegisConfig     # TOML or defaults
AegisConfig().to_dict() -> dict
TraceStore(db_path: str = "aegis.sqlite")                    # SQLite spans/edges/decisions
MODEL_PRESETS: dict; ARM_PRESETS: dict                       # named model / B0–B5 arm presets
resolve_model_preset(preset: str | None) -> str
apply_model_preset(config, preset: str | None) -> AegisConfig
apply_arm_preset(config, arm: str | None) -> AegisConfig     # "B0".."B5" (case-insensitive)
```

### Gateway (the hot path)

```python
Gateway(config, store, provider=None, embedder=None, index=None, policy_engine=None)

Gateway.chat(
    messages: list[dict], *, trace_id: str, session_id: str, agent_id: str,
    requested_model: str | None = None, parent_id: str | None = None,
    cache_mode: str | None = None, tools: list[dict] | None = None,
    tool_choice: Any = None, temperature: float = 0.0, top_p: float = 1.0,
    max_tokens: int = 512, stop: list[str] | None = None,
    response_format: Any = None, seed: int | None = None,
    reasoning_effort: str | None = None,
) -> ChatResult

Gateway.metrics() -> dict
Gateway.health(*, probe_timeout_s: float = 1.0) -> dict
Gateway.models() -> dict
```

`ChatResult` fields: `response: ChatResponse`, `span_id`, `cache_result`,
`route_chosen`, `similarity`, `verifier_pass: Optional[bool]`, `fail_open: bool`,
`policy_applied: Optional[str]`, `origin_route`, `ger_lessons`, `ger_lesson_ids`,
`atp_risk_score`, `atp_small_prob`, `atp_conformal_set`, `cognitive_latency_ms`,
`budget_exceeded`, `stage_latency_ms`, `agent_tier`.

### Providers

```python
get_provider(config) -> LLMProvider          # "mock" (default) | "local"/"ollama" | "openai"/…
MockProvider()                                # deterministic, offline, free
OpenAICompatibleProvider(base_url, api_key="", timeout=60.0, client=None, *,
                         max_retries=3, retry_backoff_s=0.5, retry_max_s=8.0,
                         sleep=None, rand=None, pricing=None)
LocalLLMProvider(base_url="http://localhost:11434/v1", timeout=120.0,
                 client=None, **retry_kwargs)   # _free=True (cost 0)
DualProvider(small: LLMProvider, large: LLMProvider,
             small_model: str = "", large_model: str = "")
DualProvider.complete_route(request: ChatRequest, *, route: str | None = None) -> ChatResponse
provider.complete(request: ChatRequest) -> ChatResponse
ChatRequest(model, messages, tools=[], tool_choice=None, temperature=0.0,
            top_p=1.0, max_tokens=512, stop=None, response_format=None,
            seed=None, reasoning_effort=None)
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

### ATP + GER + ablation arms (M3 / Step 6)

```python
TrajectoryPredictor(featurizer=None, *, l2=1e-4, epochs=1000, lr=0.8, alpha=0.1)
  .predict(prefix_spans, request_text, tools=None, request_embedding=None) -> TrajectoryPrediction
  .save(path) / .load(path)
fit_and_evaluate_atp(store, *, config=None, seed=42, alpha=0.1, embedder=None,
                     small_label_fn=None, min_groups=8) -> dict
build_atp_dataset(store, config=None, embedder=None, small_label_fn=None) -> dict
leakage_audit(...) -> dict

ExperienceStore(config=None, *, embedder=None, max_per_session=25,
                max_per_user=25, lam=0.7, alpha=0.05, lcb_min=0.05,
                k_motif=3, top_k_raw=10)
  .query(prefix_spans, request_text, *, namespace, toolset_fingerprint,
         schema_version, t, source_task_id) -> list[ContrastiveLesson]
  .save(path) / .load(path, config=None, embedder=None)
LessonCompiler(max_tokens=96); placebo_lesson_text(max_tokens=96) -> str
build_experience_from_store(store, *, config=None, namespace="default") -> dict

FlatRAGStore(config=None, *, embedder=None, top_k=3, max_tokens=96)
  .query(prefix_spans, request_text, *, namespace, toolset_fingerprint,
         schema_version, t, source_task_id, top_k=None) -> list[FlatRAGExcerpt]
  .save(path) / .load(path, config=None, embedder=None)
compile_flat_excerpt(spans, max_tokens=96) -> str
build_flat_rag_from_store(store, *, config=None, namespace="default",
                          max_per_session=25, max_per_user=25) -> dict
```

### Eval (M4)

```python
# Plane A — free, deterministic, reuses recorded traces
replay_decision_layer(baseline_store, config) -> dict         # cost saved %, hit rates, honest latency
safety_invariants(store) -> dict                              # illegal_tool / schema / non_terminate / loop / pass_rate
harness_regression(store_a, store_b, tolerance=0.0) -> dict   # normalized-trajectory diff (determinism)

# Plane B — bounded, paid-once generation
quality_eval(scenarios_or_prompts, config, provider=None, oracle=None) -> dict   # down-route quality delta; non-mock needs explicit TaskOracle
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

# Step-6 offline ablation harness (real_bench.py)
run_arm_bench(scenarios, config, out_dir: str, *,
              arms=("B0","B1","B2","B3","B4","B5"),
              label="arms", oracle=None) -> dict
```

### Common flows

**Run a workload into a store:**

```python
from aegis.config import AegisConfig
from aegis.store import TraceStore
from aegis.gateway import Gateway
from aegis.workload import MockAgent, run_workload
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
from aegis.eval import replay_decision_layer, safety_invariants
from aegis.eval import quality_eval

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
| **sweep** — multi-seed Tier-B sweep with across-seed t-based CIs | `--n` | `200` | scenarios per seed |
| | `--seed` | `42` | first seed; uses `seed..seed+seeds-1` |
| | `--seeds` | `10` | number of seeds |
| | `--out` | `artifacts` | output directory |
| **atp-fit** — fit/audit ATP on group-disjoint splits | `--db` | `aegis.sqlite` | input trace db |
| | `--config` | `aegis.toml` | config path |
| | `--out` | `""` | save `TrajectoryPredictor` JSON here |
| | `--seed` | `42` | RNG seed |
| | `--alpha` | `0.1` | conformal miscoverage |
| | `--min-groups` | `8` | minimum group count |
| **ger-build** — build partitioned GER index | `--db` | `aegis.sqlite` | input trace db |
| | `--config` | `aegis.toml` | config path |
| | `--namespace` | `default` | experience namespace |
| | `--out` | `""` | save `ExperienceStore` JSON here |
| **test** — run the test suite | — | — | `pytest -q` |

(There is no CLI subcommand for the Step-6 arm grid; call
`aegis.real_bench.run_arm_bench(...)` or `real_bench` `--arms B0,...,B5`.)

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
| `namespace` | `"default"` | cache/experience partition namespace |
| `default_cache_mode` | `"exact"` | per-route default: `"off"` \| `"exact"` \| `"semantic"` |
| `similarity_threshold` | `0.83` | semantic-cache cosine threshold (fixed default prior; not dev-tuned in this release) |
| `cache_ttl_s` | `3600.0` | cache entry TTL (seconds) |
| `cache_max_entries` | `10000` | exact-cache LRU cap |
| `allow_insecure_local_admin` | `False` | explicit opt-in for `POST /admin/policies` without `AEGIS_ADMIN_TOKEN` (logs warning) |
| `provider` | `"mock"` | `"mock"` (offline) \| `"local"`/`"ollama"` \| `"openai"`/`"anthropic"`/`"azure"` |
| `provider_base_url` | `""` | base URL for hosted OpenAI-compatible endpoints |
| `local_base_url` | `"http://localhost:11434/v1"` | local LLM server URL (Ollama/LM Studio/llama.cpp/vLLM) |
| `small_provider` / `large_provider` | `""` | optional dual-serving backend overrides (`""` falls back to `provider`) |
| `small_base_url` / `large_base_url` | `""` | optional dual-serving base URLs (`""` falls back to provider base) |
| `pricing` | `{}` | nested `[pricing]` table: `model -> (input_per_1k, output_per_1k)` USD, overrides built-in `PRICING` |
| `small_model` | `"mock-small"` | cheap model name (down-route target) |
| `large_model` | `"mock-large"` | strong model name (default) |
| `model_preset` | `""` | `""` \| `"gpt-oss"` \| `"qwen"` (see `MODEL_PRESETS`; aliases `gpt`, `qwen3`) |
| `reasoning_effort` | `""` | forwarded to provider when non-empty (e.g. `"none"` for Qwen) |
| `provider_max_retries` | `3` | bounded retries on 429/5xx/timeout (no retry on other 4xx) |
| `provider_retry_backoff_s` | `0.5` | initial retry backoff seconds (jittered exponential) |
| `provider_retry_max_s` | `8.0` | retry backoff cap (`Retry-After` honored and capped) |
| `cognitive_budget_ms` | `15.0` | hot-path control-plane budget; overruns skip optional stages/escalate to large |
| `router` | `"heuristic"` | `"heuristic"` (default) \| `"judge_gated"` \| `"atp_conformal"` \| `"large_only"` |
| `router_escalate_on_uncertainty` | `True` | `judge_gated`: escalate low-confidence small routes to large |
| `atp_model_path` | `""` | trained `TrajectoryPredictor` JSON (fail-closed when absent/uncalibrated) |
| `experience_path` | `""` | GER `ExperienceStore` JSON for coaching |
| `ger_enforce` | `False` | legacy GER-enforce alias (ORed with `context_enforce`) |
| `context_mode` | `"ger"` | ablation context arm: `"none"` \| `"placebo"` \| `"flat_rag"` \| `"ger"` |
| `context_enforce` | `False` | inject context into the prompt/cache key (default shadow-only) |
| `ger_risk_gate` | `False` | B5 gate: enrich only on calibrated ATP failure conformal set containing `1`; fail-closed otherwise |
| `flat_rag_path` | `""` | `FlatRAGStore` JSON for `context_mode="flat_rag"` |
| `context_token_budget` | `96` | per-block whitespace-token cap for GER/placebo/flat-RAG context |
| `agent_tiering` | `True` | enable deterministic Wilson-LCB promotion/quarantine tiers |
| `agent_recent_limit` | `50` | completed traces in rolling tier window |
| `agent_min_promote` | `8` | clean traces required before promotion |
| `agent_promote_lcb` | `0.65` | Wilson 95% LCB threshold for trusted tier |
| `agent_min_probation` | `5` | traces before low-rate demotion can fire |
| `agent_probation_rate` | `0.5` | clean-success rate below which an agent moves to probation |
| `policy_path` | `"artifacts/policies.json"` | mined-policy file (read by gateway, written by miner) |
| `policy_enforce` | `False` | **shadow by default**; `True` lets policies change behavior (DESIGN §9.3) |
| `judge_dim` | `256` | distilled-judge feature dimension |
| `judge_epochs` | `200` | judge GD epochs |
| `judge_lr` | `0.5` | judge learning rate |
| `seed` | `42` | global RNG seed |

Gateway also honors optional attributes not present in the default dataclass:
`max_request_chars` default `1_000_000` (HTTP 413 cap) and
`fail_open_warn_threshold` default `0.25` (WARNING when `fail_open_rate` exceeds it).

### Environment overrides

`AegisConfig.load` overlays these over the TOML file (env wins), so containers/CI can reconfigure without editing files:

| Env var | Overrides |
|---|---|
| `AEGIS_PROVIDER` | `provider` |
| `AEGIS_SMALL_PROVIDER` / `AEGIS_LARGE_PROVIDER` | `small_provider` / `large_provider` |
| `AEGIS_SMALL_BASE_URL` / `AEGIS_LARGE_BASE_URL` | `small_base_url` / `large_base_url` |
| `AEGIS_LOCAL_BASE_URL` | `local_base_url` |
| `AEGIS_BASE_URL` | `provider_base_url` |
| `AEGIS_CACHE_STORE` | `cache_store` |
| `AEGIS_REDIS_URL` | `redis_url` |
| `AEGIS_EMBEDDER` | `embedder` |
| `AEGIS_NAMESPACE` | `namespace` |
| `AEGIS_MODEL_PRESET` | `model_preset` |
| `AEGIS_SMALL_MODEL` / `AEGIS_LARGE_MODEL` | `small_model` / `large_model` |
| `AEGIS_REASONING_EFFORT` | `reasoning_effort` |
| `AEGIS_PROVIDER_MAX_RETRIES` | `provider_max_retries` |
| `AEGIS_PROVIDER_RETRY_BACKOFF_S` / `AEGIS_PROVIDER_RETRY_MAX_S` | retry backoff / cap |
| `AEGIS_COGNITIVE_BUDGET_MS` | `cognitive_budget_ms` |
| `AEGIS_ATP_MODEL_PATH` | `atp_model_path` |
| `AEGIS_EXPERIENCE_PATH` | `experience_path` |
| `AEGIS_GER_ENFORCE` | `ger_enforce` |
| `AEGIS_CONTEXT_MODE` | `context_mode` |
| `AEGIS_CONTEXT_ENFORCE` | `context_enforce` |
| `AEGIS_GER_RISK_GATE` | `ger_risk_gate` |
| `AEGIS_FLAT_RAG_PATH` | `flat_rag_path` |
| `AEGIS_CONTEXT_TOKEN_BUDGET` | `context_token_budget` |
| `AEGIS_AGENT_TIERING` | `agent_tiering` |
| `AEGIS_AGENT_MIN_PROMOTE` | `agent_min_promote` |
| `AEGIS_AGENT_PROMOTE_LCB` | `agent_promote_lcb` |
| `AEGIS_AGENT_MIN_PROBATION` | `agent_min_probation` |
| `AEGIS_AGENT_PROBATION_RATE` | `agent_probation_rate` |
| `AEGIS_ALLOW_INSECURE_LOCAL_ADMIN` | `allow_insecure_local_admin` |

Also read directly (not config fields):

| Env var | Applies | Effect |
|---|---|---|
| `AEGIS_API_KEY` | hosted provider | bearer token (empty ⇒ no auth header) |
| `AEGIS_ADMIN_TOKEN` | gateway `POST /admin/policies` | when set, requires `Authorization: Bearer <token>` (else 401); when unset, fail-closed 401 unless `AEGIS_ALLOW_INSECURE_LOCAL_ADMIN=true` (logs warning) |
| `BFCL_PROJECT_ROOT` | BFCL adapter only | resolved absolute output root before any `bfcl_eval` import; holds `result/`, `score/`, `test_case_ids_to_generate.json` |
| `GROQ_BASE_URL` / `GROQ_API_KEY` | BFCL direct arm fallbacks | direct handler checks `GROQ_*` then `AEGIS_BASE_URL`/`AEGIS_API_KEY` then `OPENAI_BASE_URL`/`OPENAI_API_KEY` |
| `AEGIS_BFCL_BASE_URL` / `AEGIS_GATEWAY_API_KEY` | BFCL AEGIS arm only | gateway base URL (default `http://127.0.0.1:8080/v1`) and key; never reads upstream `AEGIS_BASE_URL` for the AEGIS arm |

Local/hosted providers speak the OpenAI `/v1/chat/completions` shape; `LocalLLMProvider` requires no key and reports `cost = 0.0` (the negligible-runtime-cost path AEGIS is built around).
