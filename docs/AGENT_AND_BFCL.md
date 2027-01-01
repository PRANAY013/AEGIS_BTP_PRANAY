# Simple Tool Agent and BFCL v3 Integration

This note records the design choices for the small in-repo tool-calling agent and the BFCL v3 benchmark integration.

## 1. Simple in-repo tool-calling agent

### Goal
Prove the AEGIS gateway works with real tool-calling loops (not only single-turn mock prompts): tool schemas in, `tool_calls` out, tool results appended, final answer produced, with trace spans recorded.

### Choice
Build a small `ToolLoopAgent` in `aegis/tool_agent.py` with a local tool registry in the same module.

Why this over an external agent framework (LangChain/LangGraph/smolagents):
- **Fits the repo:** uses the existing `Gateway.chat(...)` contract and `TraceStore` directly; no new runtime dependency.
- **Deterministic/offline testable:** local tools are pure Python and deterministic, so tests run with `MockProvider` and no network.
- **Small enough to audit:** the loop is ~150 lines; easy to explain in a BTP report.
- **Measures what AEGIS owns:** caching/routing/trace decisions happen in the gateway; the agent only exercises them.

What we did not choose:
- **LangGraph/smolagents as the main path:** useful frameworks, but they add dependencies and hide the exact request/response shape we need to validate. They can be added later as adapters.
- **Only mock scripted steps:** `MockAgent` already does that; it cannot execute real `tool_calls` returned by a model.

### Design
- `ToolSpec`: name, description, JSON-schema parameters, deterministic handler.
- `default_tools()`: small local tools (`calculator`, `lookup_fact`, `utc_clock`) with no network and stable outputs.
- `ToolLoopAgent.run(task, ...)`:
  1. builds messages (`system` + `user`)
  2. calls `gateway.chat(..., tools=..., tool_choice="auto")`
  3. if the model returns `tool_calls`, executes each tool locally, records a `tool` span, appends assistant tool-call message + tool results
  4. repeats until the model returns a normal answer or `max_steps` is reached
  5. records trace edges and final trace outcome
- `max_steps` is a hard guard against loops.
- Tool argument parsing is strict JSON; malformed args produce a tool error result (recorded) instead of crashing the agent.
- The agent passes full conversation history on every call, so AEGIS cache keys see the real multi-turn/tool context.

### Oracle / verification
- Offline tests use a scripted fake gateway/provider response sequence and assert tool spans, tool-result messages, final answer, and max-step failure.
- Live check uses Groq through `Gateway` with deterministic tools and asserts a completed tool-call loop.

## 2. BFCL v3 integration

### Goal
Use an external, published tool-calling benchmark for real-model evaluation, while keeping AEGIS as the system under test.

### Choice
Use **BFCL v3** via `bfcl-eval` (pinned to the v3 release line, `2025.6.8`) as the primary external benchmark.

Why BFCL v3:
- **Matches AEGIS scope:** tests function/tool calling, including multi-turn stateful categories.
- **Deterministic evaluation:** AST/state-based checking; no judge-model cost for core scoring.
- **Published baseline:** leaderboard/results exist, so our runs have an external reference.
- **OpenAI-compatible path:** BFCL handlers use OpenAI-style chat/completions; AEGIS already exposes `/v1/chat/completions`.
- **Small-subset first:** we can run a few categories/cases on Groq free tier before larger runs.

What we did not choose first:
- **Tau-bench / τ²-bench:** stronger agentic user-simulation benchmark, but heavier setup and more moving parts than needed for first tool-call validation.
- **MCP-Bench / MCP-Mark:** useful for MCP ecosystem coverage, but less direct for validating our OpenAI-compatible gateway path.
- **Only custom tests:** necessary for regression, but not enough for external credibility.

### How AEGIS is evaluated with BFCL
Run the same BFCL model/config twice:

1. **Direct baseline:** BFCL model handler points at Groq/OpenAI-compatible base URL.
2. **AEGIS treatment:** BFCL model handler points at AEGIS gateway (`http://127.0.0.1:8080/v1`) which forwards to the same underlying model.

This isolates AEGIS overhead/caching/routing effects because the benchmark, prompts, and checker stay the same.

### Integration details
- BFCL v3 upstream `OpenAIHandler` hardcodes `OpenAI(api_key=...)` with default base URL, so Groq/AEGIS needs a small wrapper handler.
- We add `benchmarks/bfcl/aegis_bfcl.py` to:
  - register BFCL model configs for direct Groq and AEGIS-proxied Groq;
  - override only the OpenAI client's `base_url` / `api_key` and force the real API model ID (BFCL's `OpenAIHandler` otherwise sends the registry ID);
  - keep URL lookup separate: direct uses `GROQ_BASE_URL` / `AEGIS_BASE_URL`, while AEGIS uses only `AEGIS_BFCL_BASE_URL` (default `http://127.0.0.1:8080/v1`) so the upstream `.env` URL cannot silently bypass the gateway;
  - run `bfcl generate` / `bfcl evaluate` with `BFCL_PROJECT_ROOT` set to an output dir and score only the generated subset.
- We keep BFCL in an isolated virtualenv (`benchmarks/bfcl/.venv`, Python 3.11) because `bfcl-eval==2025.6.8` pins old dependencies (notably `numpy==1.26.4`) that conflict with this repo's environment.
- With no `--test-category`, `generate`/`evaluate` default to the single category `simple`. `--test-category` accepts comma-separated lists or BFCL collection names (`multi_turn`, `single_turn`, etc.); `prereg` defaults to the 8-category Step-5 pool. `--limit N` still works without a manifest for small free-tier smoke runs.
- The adapter resolves `BFCL_PROJECT_ROOT` (absolute, expanding `~`) **before** importing `bfcl_eval`, so upstream `result/`, `score/`, and `test_case_ids_to_generate.json` never land in site-packages and relative roots are not double-prefixed; `result/`+`score/` directories are created only for generate/evaluate.
- Manifest loads verify schema, canonical `prereg_sha256`, split partition integrity, and counts; tampered or missing-split manifests are rejected. `prereg` refuses to overwrite an existing manifest unless `--force` is passed.
- `generate` and `evaluate` support `--preset` (`gpt-oss`/`qwen`), validate the requested registered model ID against the resolved API-model mapping, and apply Qwen's `reasoning_effort="none"` identically to **both** direct and AEGIS handlers. Unknown presets fail loudly. Slugs sanitize all non-alphanumeric characters (BFCL unescapes `_` to `/`).
- `--from-prereg` cannot be combined with `--limit`; `--test-category` must name categories present in the manifest. Before a split/limited run, existing result files for affected categories are quarantined (`.pre_run.bak`) because upstream BFCL merges when `allow_overwrite=True` + `run_ids=True`.
- `evaluate --from-prereg ... --split test` scores strictly the manifest IDs for that split: extra IDs (e.g. merged train/cal rows) and missing IDs are rejected, one failed/missing category does not abort the others, and a machine-readable `score/aegis_score_summary.json` (under `score/<model>/`) records manifest path/hash, model/API model, split, seed, expected/scored counts, per-category accuracy/n/errors, and total counts.

### Small comparison (smoke only, not a benchmark claim)
BFCL v3 `simple` cases `simple_0`, `simple_1` with `openai/gpt-oss-120b` on Groq:

| Path | Accuracy | AEGIS cache | AEGIS routing | Notes |
| --- | --- | --- | --- | --- |
| Direct Groq | 2/2 | n/a | n/a | 2 upstream calls |
| AEGIS cold | 2/2 | 0 exact hits | 2 `small_routes` | 2 upstream calls (routed to `openai/gpt-oss-20b`) |
| AEGIS repeat | 2/2 | 2 exact hits | 2 `small_routes` | 0 upstream calls, cost saved > 0 |

This only validates that the direct-vs-AEGIS wiring preserves BFCL correctness and that AEGIS routing/caching are exercised; 2 cases cannot support quality or savings claims.

### Preregistered Step-5 split
`benchmarks/bfcl/aegis_bfcl.py` includes an offline `prereg` command that builds
a per-category group-disjoint train/cal/test manifest over BFCL v3 prompt files
(groups: sorted tool-function names for single-turn, `involved_classes` for
multi-turn; target ~40/20/40 **by group count**, with stable SHA-256 ordering) and
records a canonical SHA-256. The committed `benchmarks/bfcl/prereg_bfcl_v3.json`
covers 1800 cases across 8 Python non-live categories: `simple`, `parallel`,
`multiple`, `parallel_multiple`, `multi_turn_base`, `multi_turn_miss_func`,
`multi_turn_miss_param`, and `multi_turn_long_context` (train 690 / cal 385 /
test 725; `prereg_sha256 =
1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`).

**Scope and skew:** the manifest excludes `irrelevance`, the `java`/`javascript`
non-Python rows, and all `live_*` categories; the `single_turn`/`multi_turn`/
`non_live` collection names expand to BFCL's own mappings, but only the 8 concrete
categories above are preregistered. Because each
category is split independently into groups (~40/20/40 by group count), category
case fractions can skew substantially from 40/20/40 — e.g.
`multi_turn_miss_func` is 61/46/93 cases (~30.5%/23%/46.5%). Report per-category
counts alongside aggregate results.

`generate` and `evaluate` accept `--from-prereg benchmarks/bfcl/prereg_bfcl_v3.json
--split test` (plus comma-separated `--test-category` subsets within the manifest);
`generate` quarantines stale result files, and `evaluate` requires exact split IDs
and writes `score/<model>/aegis_score_summary.json`. The manifest is verified on
load and cannot be overwritten without `--force`. The test split must not be used
for tuning. Note: the manifest `seed` (42) is the split seed; `generate` currently
has no sampling `--seed` flag (temperature is fixed by `--temperature`, default
0.001), so a ≥10-seed live protocol is not implemented yet and must be defined
without touching the fixed manifest hash.

### Limitations / honesty
- Groq pricing for `openai/gpt-oss-20b` ($0.17/$0.36 per 1M tokens) and `openai/gpt-oss-120b` ($0.33/$0.71) is added to `aegis/providers.py` from Groq's published rates; unknown real models must get explicit rates before reporting cost KPIs.
- BFCL v3 prompt/response generation still consumes model tokens; run small subsets first.
- AEGIS semantic cache is only useful when requests repeat or are near-duplicates; BFCL is primarily a correctness benchmark, not a cache-hit benchmark.
- Some BFCL categories require stateful execution/environment handling; this manifest intentionally scopes to the 8 Python non-live categories above and records exclusions (`irrelevance`, `java`, `javascript`, `live_*`).
- The committed manifest is preregistered but no ≥250-case live test-split run has been executed yet; offline tests verify manifest integrity, split-exact scoring, CLI conflicts, and preset/handler parity only.
- BFCL `generate` currently has no per-run sampling seed option; only manifest split seed 42 exists. Do not claim ≥10-seed live BFCL evidence until that protocol is implemented and run.
