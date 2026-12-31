# AEGIS v2 — Execution Plan (from `docs/STATUS_AUDIT.md`)

Scope: close the v2 research milestones in dependency order. Each step has a
measurable gate; a step is only checked off when its gate passes on the repo.

## Step 1 · H1 — Bounded retry/backoff for real providers  ✅ DONE (2026-12-29)
- [x] `OpenAICompatibleProvider`: retry only on 429 / 5xx / timeout, bounded
      (`max_retries=3`), exponential backoff with jitter, `Retry-After` honored
      and capped; fail loud after the last attempt (original exception raised).
- [x] No retry on other 4xx (400/401/403).
- [x] Config knobs: `[provider] provider_max_retries`, `provider_retry_backoff_s`,
      `provider_retry_max_s` + env overlays.
- [x] Tests: retry-then-success, bounded failure, no-retry on 400, timeout retry,
      `Retry-After` cap, config wiring.
- Gate: ✅ offline suite passes; `scripts/live_check.py` 6/6 on 3 consecutive
  runs; `scripts/real_run.sh --strict --oracle exact data/live_eval.jsonl`
  completed (observed `HTTP 429` retries with 6.00s `Retry-After` wait, then
  success, no silent fallback).

## Step 2 · H2/H3 — Fix measured RQ3 failures  ✅ DONE (2026-12-30)
- [x] **2a** `HeuristicVerifier`: ordered token/number sequence check (word order,
      numeric order), negation, tool-schema fingerprint. Zero new deps.
- [x] **2b** `DistilledJudge`: temperature scaling fit on group-disjoint `cal`;
      split conformal abstention; report ECE on group-disjoint `test`.
      `_judge_eval` now uses a deterministic 40/20/40 group-disjoint split.
- [x] **2c** Stage-2 NLI verifier not needed: Stage-1 false-hit is 0.0 (< 0.05)
      at p95 0.010 ms (far below the 5 ms budget), so keep the stack local/numpy.
- Gate: ✅ adversarial false-hit `0.0` (< 0.05); judge ECE `0.0012` post-scaling
  (raw `0.1940`) on group-disjoint test (8 test groups, 398 rows); verifier p95
  `0.010 ms`. **Disclosure:** this is still the offline mock bench (`::DEGRADED`
  lexical signal), a mechanism check, not real-model RQ3 evidence.
- Bonus: named model presets (`AEGIS_MODEL_PRESET=gpt-oss|qwen`, CLI `--preset`,
  `make ... PRESET=qwen`) for live scripts + tool agent + BFCL; Qwen preset sets
  `reasoning_effort=none` (needed for reliable forced tool calls on Groq).

## Step 3 · M2 — Dual serving + measured overhead  ✅ DONE (2026-12-30)
- [x] `DualProvider` (`small_provider`/`large_provider`, bases), nested
      `[pricing]` config, `cognitive_budget_ms`.
- [x] Per-stage `cognitive_latency_ms` measured in `Decision` (persisted via
      additive SQLite migration); hardcoded `HIT_OVERHEAD_MS` removed —
      `eval_plane_a` replays each span's measured overhead (median/timed-embed
      fallbacks only for legacy spans with no recorded decision).
- [x] `GET /health` (bounded 1s `/models` probe per backend, no generation),
      `GET /v1/models` (`aegis-auto`, small, large; deduped when equal).
- Gate: ✅ p95 control-plane overhead `0.113 ms` (300-request Tier-B gateway
  run; budget 15 ms, 0 overruns). Live dual smoke on Groq (small
  `gpt-oss-20b` → easy prompt, large `qwen3.8-27b` → budget-forced) passed;
  `/health` reported both backends reachable + listed.
- Caveat: `reasoning_effort` is global per config (Qwen preset sets `"none"`);
  mixed-family dual serving must leave it empty — GPT-OSS rejects `"none"`
  with HTTP 400 (verified live). Per-route effort is a possible refinement.

## Step 4 · M3 — ATP + GER closed loop  ✅ DONE (2026-12-30)
- [x] Schema v2 migration (SQLite WAL): Span/Edge/Decision fields from spec §7;
      `ACTION_ENRICH` shadow-only.
- [x] `aegis/predictor.py`: WL/dynamic/embedding prefix featurizer + multi-head
      logistic ATP (≤ 1–2 ms).
- [x] `aegis/experience.py`: partitioned `ExperienceStore`, contrastive branch
      divergence, deterministic ≤96-token `LessonCompiler`. Cache identity is
      lesson-isolated in enforce mode (lookup+store on the enriched key) while
      the recorded span fingerprint stays on pre-enrichment messages; shadow
      mode keeps pre-enrichment keys.
- [x] Deterministic agent promotion/quarantine (`aegis/reputation.py`):
      Wilson-LCB trust tiers from completed traces. Poor agents (clean-success
      rate < 0.5 over ≥5 traces, or any security flag) are quarantined to
      probation — large-model only, semantic cache downgraded to exact, no
      down-routing, no GER coaching, GER admission blocked. Consistently clean
      agents (≥8 traces, Wilson LCB ≥ 0.65) are promoted to trusted and keep
      full privileges. Tier is causal (prior completed traces only), exposed in
      `ChatResult.agent_tier`, metrics, and the HTTP `aegis` payload.
- Gate: ✅ zero temporal / task-ID / enrichment leakage in automated audit
  tests (`leakage_audit` ok on all three invariants); end-to-end p95 ≤ 15 ms
  (gateway cognitive p95 ≈ `0.45–0.5 ms`, ATP predict p95 ≈ `0.08 ms` on the
  300-trace Tier-B mock run; wall-clock budget overruns are load-sensitive and
  the end-to-end test allows ≤5% tail instead of asserting exact zero).
  **Caveats, measured not hidden:** mock ATP calibration is weak — ECE_test
  `0.069` (the `atp-fit` CLI's strict 0.05 threshold is *not* met and it exits
  non-zero; conformal coverage `0.883` vs 0.90 nominal at α=0.1); GER admitted
  25 traces and produced **4 distinct lessons** (7 per-ingest upsert returns;
  the other 275 traces hit the 25/agent anti-Sybil cap because the mock
  workload is a single agent). All of this is the offline mock mechanism check,
  not real-model ATP/GER evidence (Step 5/6).

## Step 5 · M4 — Real benchmark split + baselines
- [ ] Expand BFCL v3 adapter to multi-turn categories; group-disjoint
      train/cal/test (n_test ≥ 250); commit `prereg_sha256` before final test.
- [ ] B0 vanilla and B1 AEGIS-v1 with ≥ 10 seeds; decide provider capacity
      (throttled hosted vs. small local model) before the full grid.
- Gate: reproducible scripts + artifact provenance.

## Step 6 · M4 — Full ablation + paper artifacts
- [ ] B2 placebo, B3 flat RAG, B4 GER, B5 full cognitive AEGIS.
- [ ] Paired trace-clustered bootstrap + Holm–Bonferroni; Pareto plots; rewrite
      `docs/RESULTS.md` and `artifacts/kpis.json` with real numbers.
- Gate: complete tables/CI + reproducible scripts.

## Explicitly deferred
Langfuse/telemetry servers, agent frameworks, SWE-bench Docker, prefix-GRU,
SSE streaming, distributed serving. Optional small local `aegis inspect --trace ID`
only if debugging real traces becomes painful.

## Documentation sync rule
Whenever a gate passes, update `docs/STATUS_AUDIT.md` (evidence table) and this
checklist in the same commit.
