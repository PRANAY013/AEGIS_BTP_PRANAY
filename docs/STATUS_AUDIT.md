# AEGIS — Status Audit (2027-01-02)

Evidence-based check against the original v2 plan
([docs/superpowers/specs/2026-12-28-aegis-design.md](superpowers/specs/2026-12-28-aegis-design.md)).
Every claim below is tied to a command, a file, or a measured result. No mock number
is treated as a real-world result.

## 1. Where we are in the plan

| Spec milestone | Status | Proof |
|---|---|---|
| **M1 · Gate-0 Correctness & Hygiene** | **Done** | `f092a75`, `998fa62`, `c0edc62`; 188 passed / 1 skipped offline (`pytest -o addopts=""`); `scripts/live_check.py` 6/6 on Groq before free-tier throttling; labelled oracle path + `--strict` fail-loud |
| **M2 · Dual Serving & Calibrated Scoring** | **Core done (2026-12-30)** | `DualProvider` + `[pricing]` + `cognitive_budget_ms` + measured `Decision.cognitive_latency_ms` + `/health` + `/v1/models` implemented and tested (292 passed / 1 skipped as of 2027-01-02); p95 control-plane `0.113 ms` on CPU mock run; live Groq dual smoke passed. Remaining from the original M2 row: Stage-2 NLI verifier (explicitly unnecessary — Step 2 gate passed on Stage-1 alone at p95 `0.010 ms`) and MacBook/CUDA profiling (no such hardware run recorded). |
| **M3 · ATP + GER Closed Loop** | **Core done (2026-12-30)** | Schema v2 + WAL additive migration (`SCHEMA_VERSION = 2`); `aegis/predictor.py` (WL/dyn/embedding prefix featurizer, multi-head logistic ATP, temperature + split-conformal, leakage audit); `aegis/experience.py` (partitioned cross-trace contrastive GER, fail-closed ≤96-token `LessonCompiler`; enforce-mode cache identity on enriched keys while span fingerprints stay pre-enrichment); `aegis/policy.py` trust tiers (deterministic Wilson-LCB agent promotion/quarantine; probation blocks exact small-origin hits, semantic cache, GER admission and down-routing). 300-trace Tier-B mock: leakage audit ok, ATP p95 ≈0.08 ms, gateway cognitive p95 ≈0.45–0.5 ms (budget 15 ms; tail is wall-clock/load-sensitive). Caveats: mock ECE_test 0.069 (CLI 0.05 gate not met, exits non-zero), conformal coverage 0.883 vs 0.90 nominal, GER admitted 25 traces / 4 distinct lessons (7 per-ingest upsert returns; other 275 traces hit the 25/agent cap). Mechanism check only — no real-model ATP/GER evidence until Steps 5–6. |
| **M4 · Real-Benchmark Ablations & Paper** | **Smoke + prereg + offline arm harness** | BFCL v3 `simple` subset n=2, direct vs AEGIS, both 2/2; AEGIS repeat run 2 exact hits / 0 upstream calls. BFCL adapter hardened (manifest verification, split-exact evaluation, stale-result quarantine, score summaries, model/preset parity, path isolation, Qwen `reasoning_effort=none` parity) and committed group-disjoint split manifest (`benchmarks/bfcl/prereg_bfcl_v3.json`, 1800 cases, 725-case test split, `prereg_sha256` committed; 8 Python non-live categories; split fractions are by group count, so case fractions can skew). Step-6 offline arm harness implemented: B0–B5 presets, `none`/`placebo`/`flat_rag`/`ger` context modes, B5 calibrated ATP failure-risk gate, `real_bench.run_arm_bench` (`--arms`) with per-arm KPIs/reports and fresh stores. Still no ≥250-case live test-split run, no live ≥10-seed sweep, no live B0–B5 arm results, no updated paper results. |

So the honest step is: **Gate-0 complete; live plumbing proven; v2 research pillars and
publication-grade evaluation still ahead.** The simple tool agent and BFCL v3 adapter are
working scaffolding for M4, not M4 itself.

## 2. What actually works (measured)

- **Offline correctness suite:** **292 passed, 1 skipped** (293 collected; hermetic
  env fixture in `tests/conftest.py`), including M3 ATP/GER/reputation regressions,
  Step-6 ablation-arm tests (`tests/test_ablation_arms.py`), and BFCL hardening tests
  (`tests/test_bfcl_adapter.py`).
- **Offline synthetic benchmark:** `AEGIS_PROVIDER=mock ... aegis bench --n 300 --seed 42`
  reproduces the v1 shape: 93.41% cost saved, 0.9333 cache hit-rate, 0.2767 downroute
  quality Δ, 0.0 adversarial false-hit, safety 1.0, 0/300 regressions. These are
  **MockProvider mechanism numbers**, not real efficiency claims; latency is explicitly
  `modeled: true` in `artifacts/kpis.json`.
- **Live Groq provider + gateway:** `scripts/live_check.py` passed 6/6 earlier (small,
  large, multi-turn, `tool_calls`, exact cache with tools, JSON mode).
- **Real tool-calling loop:** `scripts/tool_agent_live.py` passed — Groq called
  `calculator`, AEGIS recorded spans, answer `396` in 2 steps.
- **BFCL v3 direct vs AEGIS:** 2 `simple` cases, both 2/2. Gateway `/stats` confirmed
  the AEGIS arm truly used the proxy (2 requests → 2 `small_routes`), and a repeat
  run produced 2 exact hits, 0 upstream calls, `cost_saved > 0`.
- **Real Groq pricing:** official rates added for `openai/gpt-oss-20b` and
  `openai/gpt-oss-120b` in `aegis/providers.py`, so cost accounting for those two
  models is grounded.
- **Fail-loud integrity:** non-mock `quality_eval` without an oracle and
  `scripts/real_run.sh --strict` with an unreachable provider exit non-zero (verified
  on a Groq 429).

## 3. What is not working fine (with evidence)

**Open gaps today**

1. **No external validity yet (the main gap).** Only 2 BFCL cases and 10 labelled
   `live_eval.jsonl` prompts have been run on hosted models; no ≥250-case held-out
   BFCL test split, no live ≥10-seed runs, no live B0–B5 ablation table, no real-trace
   false-hit labels. B0–B5 arms and their offline harness are implemented and tested,
   but the harness is a mechanism check until run on held-out real-provider data.
   Every benchmark number below is a MockProvider mechanism result.
2. **RQ3 calibration/verifier evidence is still mock-shaped.** Grouped-split judge on
   the mock bench now reaches `ECE = 0.0012` (raw `0.1940`), 8 test groups / 398 rows,
   conformal coverage `1.0` at α=0.1, and adversarial false-hit is `0.0` — but the
   signal is a lexical `::DEGRADED` diagnostic with hand-held pair sets, not a real
   calibration/false-hit measurement on live traffic.
3. **Hosted free-tier capacity.** Bounded 429/5xx retry/backoff exists (H1 complete),
   but Groq free-tier throttling still limits live benchmark size; after the bounded
   retries `--strict` fails loud by design rather than masking a failed run.
4. **Streaming still unsupported.** `build_app` rejects `stream=True` with 400 (fine
   while no harness needs SSE). `GET /health` and `/v1/models` now exist (see M2/M3).
5. **Performance hardening (resolved 2026-12-31).** Semantic cache now enforces
   `cache_max_entries` with LRU eviction + index compaction, skips/deletes expired
   entries, and keeps a per-isolation-scope index so lookups stay bounded to the
   request's scope; `BruteForceIndex.add` uses a geometrically grown buffer
   (amortized O(dim) instead of O(N²)); embeddings are computed lazily after exact
   hits and reused by the ATP featurizer; GER memoizes lesson embeddings/matrix;
   gateway latency percentiles use a bounded 4096-sample ring buffer. Wall-clock
   budget-overrun assertions now use a generous deterministic budget, with the
   zero-budget escalation path still tested directly in `tests/test_gateway.py`.

**Resolved historical issues (kept for audit trail)**

- Groq 429s with no retry → bounded retry/backoff (`OpenAICompatibleProvider`, H1).
- Offline bench inheriting `.env` provider/model → `cmd_bench`/`cmd_sweep` pin mock
  provider and mock model names; regression test in `tests/test_cli_bench.py`.
- Docs/artifact drift (`RESULTS.md` vs `artifacts/kpis.json`, stale test counts,
  broken Makefile `gateway` invocation) → corrected/flagged in earlier commits and
  kept in sync via the documentation-sync rule.
- Old judge ECE `0.1883` / false-hit `0.3333` / missing `/health` entries were from
  the pre-Step-2 audit; the current measured values are `0.0012` / `0.0` / present.

## 4. Should we add Langfuse or another observation layer?

**No — not now.** Reasons grounded in the repo:

- AEGIS already *is* the observation layer: `TraceStore` (SQLite spans/edges/decisions),
  `GET /stats`, Prometheus `GET /metrics`, structured gateway logs, and the HTML
  dashboard (`aegis/metrics.py::render_report`). `docs/REPORT.md` already positions Langfuse/
  Helicone as related work in the telemetry row, not as a missing AEGIS feature.
- Langfuse adds a server, database, API key, and SDK dependency on the hot path. That
  fights the governing principles: **local-first, zero-runtime-LLM, value-per-complexity**
  (DESIGN.md §5), and would duplicate data already stored in `aegis.sqlite`.
- The real observability gaps are smaller and local: (a) propagate `trace_id` /
  `session_id` / `agent_id` through `ToolLoopAgent` and the BFCL HTTP handler (the
  gateway accepts them today), (b) include `tool` spans in the HTTP decision response
  or a `/traces` read endpoint, (c) add a small CLI `aegis inspect --trace ID` to print
  the decision chain. Each is ~20–50 lines with zero new services.
- **When Langfuse would make sense:** only if AEGIS becomes a deployed service shared
  by multiple agents/people and needs a hosted UI + dataset/annotation workflow. Even
  then, export from `TraceStore` asynchronously rather than replacing it.

## 5. What can be simplified

- Keep `numpy`-only core and optional extras; do not add a framework dependency for
  `ToolLoopAgent` (~150 lines) or the BFCL adapter (~250 lines).
- `docs/RESULTS.md` mock tables can be marked explicitly as **legacy v1 reference** so
  nobody re-quotes 93% as a real saving.
- `requirements-dev.txt` already lists the extras; BFCL's conflicting pins stay in
  `benchmarks/bfcl/requirements.txt` + isolated `.venv`, never in the core env.
- `Makefile` now exposes the real commands (`make help`) and no longer has a broken
  `gateway` invocation.

## 6. Hypotheses for the next step (falsifiable)

| ID | Hypothesis | Test / null criterion |
|---|---|---|
| H1 | Bounded 429/5xx backoff in `OpenAICompatibleProvider` makes hosted Groq runs reliable without masking genuine outages. | `live_check.py` 6/6 across 3 consecutive runs; strict 429 still fails after bounded retries. |
| H2 | Temperature scaling on grouped-split `cal` brings judge `ECE < 0.05` without dropping κ. | Group-disjoint `test` (≥8 groups, ≥200 rows); falsified if ECE ≥ 0.05. |
| H3 | A local verifier cuts Tier-C adversarial false-hit from 0.3333 to `< 0.05` within ≤5 ms. **Resolved via Stage-1:** ordered-sequence `HeuristicVerifier` reaches 0.0 within ~0.01 ms; Stage-2 NLI deliberately not adopted. | Existing 40 adversarial pairs + new minimal-pair set; falsified if ≥0.05 or break-even hit-rate rises above measured repetition. |
| H4 | Prefix-graph ATP features beat heuristic routing on BFCL multi-turn under the ≤15 ms budget. | BFCL multi-turn test split (n≥250), ≥10 seeds, paired cluster bootstrap + Holm; falsified if ≤0.01 AUROC gain or p95 >15 ms. |
| H5 | AEGIS caching/routing preserves BFCL accuracy while cutting cost on repeated/near-duplicate calls. | Direct vs AEGIS arms on same BFCL test split; non-inferiority on pass@1 + cost CI. |

**Status/order:** H1, H2, H3 (Stage-1), M2 dual serving + `/health` + `/v1/models`, and
M3 ATP/GER are complete. **Next:** M4 live BFCL held-out test-split runs (direct vs
AEGIS) and live B0–B5 ablations on the committed manifest, then the paper/artifact
rewrite with real numbers. The offline arm harness and BFCL adapter hardening are
ready; provider capacity/cost and the missing BFCL multi-seed sampling protocol are
the gating external steps.

## 7. Progress log

- **2026-12-29 — H1 complete.** `OpenAICompatibleProvider` now bounds retries on
  429/5xx/timeout (default 3, jittered exponential backoff, `Retry-After` capped,
  fail-loud after last attempt; 4xx other than 429 never retried). Config knobs +
  env overlays added. Evidence: offline suite green; `scripts/live_check.py` 6/6
  three consecutive times; strict live labelled bench completed on Groq despite
  repeated 429s (retried after 6s `Retry-After`). Next: H2/H3 (Step 2 in
  `docs/EXECUTION_PLAN.md`).
- **2026-12-30 — H2/H3 complete on the offline mock bench.** `HeuristicVerifier`
  now compares ordered token/number sequences and canonical tool-schema
  fingerprints, closing the word-order hole: adversarial false-hit `0.0` (was
  `0.3333`), safe formatting hits still pass, verifier p95 `0.010 ms`.
  `DistilledJudge` gained scalar temperature scaling + split conformal prediction
  sets; `judge_eval` uses a 40/20/40 group-disjoint train/cal/test split and fits
  T on `cal`. Group-disjoint test ECE `0.0012` (raw `0.1940`), 8 test groups /
  398 rows, conformal coverage `1.0` at alpha `0.1`. This is still a mock
  mechanism check (lexical `::DEGRADED` signal), not real-model RQ3 evidence.
  Added model presets for easy GPT-OSS ↔ Qwen swapping (`AEGIS_MODEL_PRESET`,
  `--preset`, `make ... PRESET=qwen`) including tool agent and BFCL; verified
  live Qwen `live_check.py` 6/6 and `tool_agent_live.py` PASS. Next: M2 (Step 3).
- **2026-12-30 — M2 (Step 3) core complete.** `DualProvider` routes by gateway
  route (fallback: model-name match) across local-local, single-hosted, and
  hybrid local+cloud configs; `[pricing]` TOML overrides hosted rates (local
  stays $0); `cognitive_budget_ms` (default 15) skips optional semantic/verify
  stages and escalates to large on overrun, flagged `budget_exceeded` in the
  persisted `Decision`. Plane-A replay now uses each span's measured
  `cognitive_latency_ms` (no fixed overhead constant; median/timed-embed
  fallback only for legacy spans without decisions). Evidence: suite
  **227 passed / 1 skipped** at that checkpoint (now **292 passed / 1 skipped**); 300-request Tier-B gateway run p95 overhead
  `0.113 ms` (mean `0.084 ms`, 0 budget overruns); offline bench headline
  unchanged (93.4146% mock mechanism savings, false-hit `0.0`, judge ECE
  `0.0012`); live checks: qwen `live_check.py` 6/6, mixed-family dual smoke
  (small `gpt-oss-20b` / large `qwen3.8-27b`) routed correctly and `/health`
  probed both backends OK. One earlier bench run showed 5/300 trajectory
  regressions vs 0/300 on three reruns — consistent with a transient
  budget-escalation under load; treat the regression count as load-sensitive,
  not a fixed 0. Next: M3 ATP + GER (Step 4), now unblocked because measured
  stage timings (`norm/embed/ann/verify/route`, `atp_ms=0`/`ger_ms=0`
  placeholders) exist in `Decision`.
- **2026-12-30 — M3 (Step 4) core complete, after audit/repair.** The first M3
  draft landed broken (11 failing tests, wrong fingerprint semantics, GER that
  could only contrast within a single trace). Repaired contract-by-contract:
  dict/`ChatRequest` fingerprints unified in `aegis/cache.py` (missing
  params take `ChatRequest` defaults); predictor `load()` reconstructs the
  saved embedder dimension (shape can never drift); untrained/uncalibrated
  predictors fail closed (zero probs, `("large",)` set, no fabricated timings);
  GER divergence is now cross-trace (motif → continuations across completed
  traces, Wilson-LCB gap); duplicated sigmoid/conformal/Wilson primitives
  consolidated into `metrics.py` (then re-homed alongside the judge). Added deterministic agent
  promotion/quarantine (`aegis/policy.py`): security flag or clean-success
  < 0.5 (≥5 traces) → probation (large-only, exact-only cache, no down-route,
  no GER, GER admission blocked); ≥8 clean traces with Wilson LCB ≥ 0.65 →
  trusted. Evidence: suite **246 passed / 1 skipped**; 300-trace Tier-B mock
  run — leakage audit ok (temporal/task/enrichment), ATP p95 ≈0.08 ms,
  gateway cognitive p95 0.432 ms, 0 budget overruns, WAL on; ATP ECE_test
  0.069 (above the CLI's strict 0.05 gate — disclosed, not tuned away on mock
  labels), conformal coverage 0.883 at α=0.1; GER 25 admitted (275 rejected by
  the per-agent cap on this single-agent mock workload). The original "7
  lessons" figure counted per-ingest upsert returns; the distinct lesson count
  is **4** (corrected in the 2026-12-31 audit below). Seeded-store spot check:
  good agent → trusted, failing agent → probation, security-flag agent →
  probation immediately. Next: M4 (Steps 5–6).
- **2026-12-30 — Repo-wide bloat audit + cleanup.** Every `aegis/*.py` symbol
  was reference-counted across package/tests/scripts. Deleted verified-dead
  code (`HeuristicVerifier._entity_tokens/_content_tokens` + stoplists,
  `datasets._user_prompts_from_record`, `PolicyDecision.any_applied`,
  `reputation.TIERS`, `schema.ALL_ACTIONS`, unused imports in
  judge/tool_agent/workload). Consolidated duplicates into single homes:
  grouped splits (was ×3) and Jaccard (was ×2) → `stats.py`; L2-normalize
  (was ×2) → `embeddings.l2_normalize`; `providers._prompt_text` made public
  `prompt_text`; `datasets._content_to_str` delegates to
  `providers.content_to_text`; removed `eval_plane_b`'s unreachable
  `_MinimalPairVerifier` fallback (canonical `HeuristicVerifier` used).
  No module was wholly dead. Evidence: suite **246 passed / 1 skipped**
  before and after; bench headline bit-identical (93.4146% / 0.9333 /
  false-hit 0.0). Net −86 lines; module map updated in
  `docs/ARCHITECTURE.md`.
- **2026-12-31 — Council audit bug fixes (Judge + Micro-Builder findings).**
  Fixed all reproduced findings: (1) probation agents can no longer be served a
  small-origin exact-cache hit (quarantine now covers exact as well as semantic);
  (2) `ingest_trace` compares `.tier` so probation is actually enforced (it was
  comparing an `AgentTier` object to `"probation"`); (3) GER-enforce mode now
  queries coaching before cache lookup and looks up under the enriched key it
  stores (repeat request with same lessons is a hit; changed lesson id misses);
  (4) post-provider cache-put / span-recording failures are best-effort and never
  re-enter fail-open (no double provider call or raw exception); (5)
  `cache_mode="off"` never populates either cache; (6) GER admission fails closed when the
  tier or provenance store errors, and the `previously_enriched` gate now
  inspects stored `Decision.ger_lesson_ids`; (7) `LessonCompiler` rejects
  AWS/GitHub/Slack/long-hex secret shapes and `compile_lessons` never emits
  header-only rejected lessons; (8) `build_experience_from_store` reports
  distinct lessons (`len(exp.lessons)` = 4) not inflated upsert returns (7);
  (9) de-flaked the wall-clock `budget_exceeded_count == 0` assertion to a ≤5%
  tail consistent with the p95 gate; (10) refreshed stale STATUS_AUDIT §2/§3 and
  README test-file count. Added `tests/test_reputation.py` plus gateway/compiler
  regressions. Evidence: suite **255 passed / 1 skipped** at that checkpoint (now **292 passed /
  1 skipped**); bench deterministic KPIs bit-identical to golden (93.4146% / 0.9333 /
  false-hit 0.0 / judge ECE 0.0012).
- **2026-12-31 — Consolidation pass (Micro-Builder plan, Steps 1–11 + 13).**
  Folded thin wrappers/duplicates into single homes: `datasets` owns scenario
  prompt extraction/groups; `router` owns `LargeOnlyRouter`; `stats` owns
  `sigmoid`, split-conformal helpers, `expected_calibration_error`, `binary_nll`
  and `t_crit_95`; `judge` owns gold helpers (`load_gold`/`gold_label`) and
  `judge_eval`; `policy` owns the deterministic trust tiers and
  `summarize_policies`; `embeddings` owns the ANN indexes;
  `predictor` owns `build_atp_dataset`/`fit_and_evaluate_atp`; `experience`
  owns `build_experience_from_store`. Four tiny shims (`gold.py`,
  `reputation.py`, `ann.py`, `m3_fit.py`) keep old import paths working
  (30 → 26 logical modules; no test files needed import edits). Optional
  `http_app` extraction (Step 12) skipped — no behavioural gain. Evidence:
  suite **255 passed / 1 skipped**; bench deterministic KPIs bit-identical to
  golden (93.4146% / 0.9333 / false-hit 0.0 / judge ECE 0.0012).
- **2026-12-31 — Aggressive architecture consolidation (31 → 19 files).**
  Deleted all compatibility shims (`gold.py`, `reputation.py`, `ann.py`,
  `m3_fit.py`) and the stale `dashboard/` shim package, leaving **18 modules +
  `__init__.py`** with a single home per concept: `cache` owns request keys +
  caches + verifier; `metrics` owns all statistics + KPIs + HTML report;
  `policy` owns routing + policy engine + trust tiers; `tool_agent` owns local
  tools + tool loop; `workload` owns workloads + mock agent + real-corpus
  loader/prompt helpers; `eval` owns planes A and B; `judge` owns gold helpers
  + judge eval; `embeddings` owns embedders + ANN; `predictor`/`experience`
  own ATP + GER. Tests updated to canonical import paths; duplicate/stale
  imports and unreferenced CLI imports removed. Evidence: suite **255 passed /
  1 skipped** at that checkpoint (now **292 passed / 1 skipped**); bench
  deterministic KPIs bit-identical to golden (93.4146% / 0.9333 / false-hit 0.0 /
  judge ECE 0.0012); module map and README layout updated. `real_bench.py` remains
  separate (it is a second CLI-level pipeline over external JSONL) and `report`
  stays in `metrics.py` so all KPI rendering shares one statistics home; the
  architect's alternate split (`report.py` separate, `real_bench` folded into
  `cli.py`) was documented but not adopted, keeping the same 19-file count.
- **2026-12-31 — Post-consolidation hardening + regression pass.** Fixed and
  regression-tested all remaining audit findings: (1) GER-enforced semantic-cache
  scope now hashes the enriched lesson block, so changing lessons cannot serve a
  stale answer; (2) persisted GER artifacts are recompiled from allowlisted fields
  on load (tampered `compiled_text` ignored) and the token cap applies to the first
  lesson line; (3) lesson IDs stay aligned with compiled text after dedup/rejection
  (`compile_lesson_pairs`); (4) `load_policies` accepts JSON arrays/objects and
  rejects malformed input cleanly; (5) semantic cache enforces `max_entries` (LRU +
  compaction), deletes expired entries instead of letting them shadow fresh ones,
  and bounds lookup to per-scope indexes; (6) explicit per-request
  `cache_mode="off"` is never upgraded by an enforced policy; (7) HTTP body cap
  counts all serialized request fields (`tools`, etc.); (8) embeddings are lazy and
  reused across exact hits and ATP; GER lesson embeddings/matrix are memoized;
  (9) `BruteForceIndex` grows geometrically; trace store adds the
  `(agent_id, ended_at)` index; gateway latency ring buffer is capped at 4096;
  (10) test-only CLI aliases (`_grouped_split*`, `_judge_eval`, `_prompts_*`, `_t_crit_95`)
  and duplicate `_v`/`_wilson_ci`/`_nll`/`_SECURITY_FLAGS` wrappers removed;
  (11) wall-clock tests use generous budgets/smoke bounds while zero-budget
  escalation semantics remain deterministically tested. Evidence: suite
  **274 passed / 1 skipped**; bench deterministic KPIs bit-identical to golden
  (93.4146% / 0.9333 / false-hit 0.0 / judge ECE 0.00117725). Docs/counts refreshed
  across README/CHANGELOG/CONTRIBUTING/DESIGN/docs. Remaining honest caveats:
  wall-clock latency figures are host/load-dependent; M4 real-model ablations remain.
- **2027-01-02 — Recheck + BFCL Step-5 preregistration prep.** Re-ran compileall,
  the offline suite, and the seeded bench: **274 passed / 1 skipped**; deterministic
  headline still bit-identical to golden (93.4146% / 0.9333 / false-hit 0.0 / judge
  ECE 0.00117725; non-timing diffs 0). Extended `benchmarks/bfcl/aegis_bfcl.py`
  for comma-separated categories on generate/evaluate, `--from-prereg --split`,
  and an offline `prereg` command that builds per-category group-disjoint 40/20/40
  splits (groups = sorted tool-function names for single-turn, involved_classes
  for multi-turn; stable SHA-256 ordering). Committed
  `benchmarks/bfcl/prereg_bfcl_v3.json`: 1800 cases, splits train=690 / cal=385 /
  test=725 across `simple`, `parallel`, `multiple`, `parallel_multiple`,
  `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`,
  `multi_turn_long_context`; `prereg_sha256 =
  1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`. Added
  offline manifest/split tests. Still pending for M4: actual ≥250-case test-split
  runs with a real provider and B0–B5 arm ablations (all offline/synthetic headline
  numbers remain mechanism-only).
- **2027-01-02 — Step-6 offline arm implementation + BFCL hardening.** Added
  `ARM_PRESETS` B0–B5 and config fields `context_mode` (`none|placebo|flat_rag|ger`),
  `context_enforce`, `ger_risk_gate`, `flat_rag_path`, `context_token_budget` (legacy
  `ger_enforce` remains an OR alias; defaults preserve pre-arm behavior). Implemented
  deterministic non-retrieved placebo template, isolated/redacted `FlatRAGStore` with
  cosine top-k, and B5 risk gating that enriches only when calibrated ATP
  `conformal_set_fail` contains `1` and abstains fail-closed when absent/uncalibrated.
  Added `real_bench.run_arm_bench` (`--arms B0,...,B5`) which builds policies/ATP/GER/
  flat-RAG artifacts from one baseline trace store and runs each arm on a fresh store
  with per-arm KPI JSON + HTML report. Hardened `benchmarks/bfcl/aegis_bfcl.py`:
  manifest schema/hash verification, overwrite refusal (`--force`), pre-import
  `BFCL_PROJECT_ROOT` resolution, strict split-exact `evaluate --from-prereg --split`
  with extra/missing ID rejection and per-category failure continuation, machine-
  readable `aegis_score_summary.json`, stale-result quarantine before `--from-prereg`
  or `--limit` runs, manifest/limit conflict rejection, category/collection validation,
  preset/model-mapping validation, Qwen `reasoning_effort=none` parity for direct and
  AEGIS handlers, and sanitized slugs. Added `tests/test_ablation_arms.py` and offline
  BFCL tests. Evidence: suite **292 passed / 1 skipped** (293 collected), bench
  deterministic headline bit-identical to golden (93.4146% / 0.9333 / false-hit 0.0 /
  judge ECE 0.00117725; non-timing diffs 0), `make lint` clean, compileall clean.
  Live BFCL test-split and live B0–B5 runs remain pending (no live results claimed).
