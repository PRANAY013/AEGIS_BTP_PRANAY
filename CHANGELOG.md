# Changelog

All notable changes to AEGIS are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow SemVer.

## [Unreleased]

### Added
- **M3 ATP + GER + trust tiers (v2 pillars):** causal prefix `TrajectoryPredictor`
  with WL/dynamics/embedding features, temperature scaling + split-conformal sets
  (fail closed when untrained/uncalibrated), leakage audit, and offline `atp-fit`;
  partitioned cross-trace `ExperienceStore` with admission quotas, temporal/task
  isolation, fail-closed ≤96-token allowlist `LessonCompiler`, shadow-by-default
  (opt-in enforce) coaching; deterministic Wilson-LCB agent promotion/quarantine
  with probation revocation of small-origin cache hits, semantic cache, GER, and
  down-routing.
- **Schema v2** additive WAL migration and Decision fields for ATP/GER/tier/latency.
- **HTTP hardening:** `/health`, `/v1/models`, validated `/admin/policies` bearer
  auth, Prometheus `/metrics` + JSON `/stats`, request caps covering all serialized
  fields, structured fail-open logging.
- **BFCL v3 preregistration:** `benchmarks/bfcl/aegis_bfcl.py` now accepts
  multi-category lists, supports `--from-prereg --split`, and has an offline
  `prereg` generator producing per-category group-disjoint 40/20/40 splits with
  a canonical SHA-256; committed `benchmarks/bfcl/prereg_bfcl_v3.json` (test
  split 725 cases across 4 single-turn + 4 multi-turn Python non-live categories,
  SHA-256 `1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`;
  excludes `irrelevance`, `java`, `javascript`, and `live_*`, and splits are
  ~40/20/40 by group count so case fractions can skew).
- **Step-6 ablation arms + offline harness:** `ARM_PRESETS` B0–B5 and config
  fields `context_mode` (`none|placebo|flat_rag|ger`), `context_enforce`,
  `ger_risk_gate`, `flat_rag_path`, `context_token_budget` (defaults preserve
  pre-Step-6 behavior; legacy `ger_enforce` is ORed with `context_enforce`).
  Deterministic token-capped non-retrieved placebo block, isolated/redacted
  `FlatRAGStore` with cosine top-k, B5 calibrated ATP failure-risk gate (enrich
  only when `conformal_set_fail` contains `1`; fail-closed when missing or
  uncalibrated), `LargeOnlyRouter`, and `real_bench.run_arm_bench` / `--arms`
  writing per-arm KPIs/HTML plus fresh-store artifacts built from a baseline
  trace store.
- **BFCL adapter hardening:** manifest schema/hash/partition verification;
  `prereg` overwrite refusal (`--force`); `BFCL_PROJECT_ROOT` resolved and
  created before any `bfcl_eval` import; stale-result quarantine for
  manifest/limit runs; `--from-prereg`/`--limit` conflict rejection; exact
  split-ID evaluation (extra/missing/duplicate rejection, per-category failure
  continuation) with `aegis_score_summary.json`; model-preset/ID-mapping
  validation; sanitized slugs; Qwen `reasoning_effort="none"` parity for direct
  and AEGIS handlers.
- **Tests:** `tests/test_reputation.py`, `tests/test_bfcl_adapter.py` (split +
  manifest integrity + hardening) and `tests/test_ablation_arms.py` (B0–B5/context
  arms) plus gateway/HTTP/compiler/experience/cache regressions; suite is
  **293 tests (292 passed, 1 skipped)** fully offline.

### Changed
- **Architecture consolidation 31 → 19 files (18 modules + `__init__.py`):** removed
  all compatibility shims and the stale `dashboard/` package; merged
  normalize→cache, stats/report→metrics, eval planes→eval, router→policy,
  tools→tool_agent, mock_agent/datasets→workload, gold→judge, reputation→policy,
  ann→embeddings, m3_fit→predictor/experience. Tests and docs use canonical imports.
- Bench deterministic headline is unchanged (93.4146% cost saved, 0.9333 hit rate,
  0.0 false hit, judge ECE ~0.001177); only wall-clock/timing fields vary.

### Fixed
- Semantic-cache scope now includes the GER-enriched lesson block, so changing the
  lesson set cannot serve a stale answer.
- GER artifacts are recompiled from allowlisted fields on load (ignoring tampered
  `compiled_text`); the lesson token cap applies to the first line too; lesson IDs
  stay aligned with compiled texts through dedup/filtering.
- `load_policies` handles JSON arrays and rejects malformed payloads cleanly.
- Semantic cache enforces capacity (LRU + compaction), deletes expired entries, and
  bounds lookup to the per-scope index.
- Explicit per-request `cache_mode="off"` is not upgraded by an enforced policy.
- Embedding work is lazy and reused (no embedding before exact-hit/off path; ATP
  miss embeds once), lesson embeddings/matrix are memoized, trace store adds the
  `(agent_id, ended_at)` index, and gateway latency samples are bounded.
- Removed test-only CLI aliases and duplicate helpers; de-flaked wall-clock tests
  while preserving deterministic zero-budget semantics.
- `pyproject.toml` pytest `pythonpath = ["."]` so bare `pytest` resolves `aegis`.
- Docs/config synced to implementation: `aegis.toml` comment, `Makefile` compile
  target covers `benchmarks/bfcl/aegis_bfcl.py`, README/API/ARCHITECTURE/
  EXECUTION_PLAN/AGENT_AND_BFCL/ROADMAP/STATUS_AUDIT/REPORT/DESIGN refreshed
  (HTTP endpoints, config/env tables, BFCL manifest scope/skew, Step-6 arms).
  Legacy v1 false-hit 0.33 / 5 ms claims in `docs/REPORT.md` explicitly labelled
  superseded; no live BFCL or live arm results claimed.

## [0.1.0] — 2026-07-31

Initial complete release. Local-first agent-efficiency platform; runs fully
offline on the deterministic MockProvider. (Historical: 22 modules, ~4,000 LOC,
137 tests at release; current tree is 19 files / 293 tests — see Unreleased.)

### Added
- **M0 Mock Agent + Workload** — deterministic ReAct agent; Tier-A planted
  corpus (`generate_workload`) and Tier-B realistic corpus with emergent Zipf
  duplication (`generate_tier_b`); adversarial minimal-pair set.
- **M1 Trace Store** — SQLite spans/edges/decisions, schema-versioned.
- **M2 AgentGate** — exact + verifier-gated semantic cache, cascade router,
  shadow policy engine, fail-open; in-process API + OpenAI-compatible HTTP.
- **M3 TraceGraph Miner** — interpretable subpath mining → policies, plus a
  Node2Vec/cluster ablation (real when the `graph` extra is installed).
- **M4 Eval Suite** — Plane A (free deterministic cost/latency/safety/regression,
  incl. break-even hit-rate) + Plane B (bounded quality) + distilled judge vs
  gold (`aegis/judge.py`; formerly `aegis/gold.py`), with numpy stats (bootstrap CIs, Cohen's κ, Holm–Bonferroni).
- **M5 Dashboard** — self-contained HTML report with CIs and tier labels.
- **Providers** — `MockProvider` (offline default), `LocalLLMProvider`
  (Ollama/LM Studio/llama.cpp/vLLM, zero-cost), `OpenAICompatibleProvider`.
- **CLI** — `aegis bench|sweep|mock|mine|report|gateway|test`; dual-tier benchmark;
  `sweep` runs ≥10 seeds over a per-seed-varied corpus with an across-seed t-95% CI.
- **Docs** — DESIGN, README, ARCHITECTURE, API, EVALUATION, RESULTS, ROADMAP,
  REPORT (+ LaTeX `docs/thesis.tex`); Makefile, Dockerfile, docker-compose, CI, LICENSE (MIT).

- **Real-trace path** — `aegis/workload.py` (OpenAI/ShareGPT JSONL loader; formerly `aegis/datasets.py`), `aegis/real_bench.py`,
  and `scripts/real_run.sh`: point AEGIS at real traces + a real local model (Ollama) for
  external-validity numbers. Offline sample gives a realistic ~10% saving at 12% natural duplication.

### Hardening & honesty (adversarial-review passes)
Five independent Google-principal-level adversarial reviews (correctness, research
rigour, production) were run; every must-fix was implemented and re-audited (GO):
- **Gateway:** HTTP input validation (400) + body cap (413) + streaming rejected;
  `/admin/policies` bearer auth (`AEGIS_ADMIN_TOKEN`, 401) + payload validation (400);
  structured logging incl. fail-open WARNING; Prometheus `/metrics` + JSON `/stats`
  with `fail_open_rate`/`cache_hit_rate`.
- **Robustness:** config env overlay + per-field type coercion + clear TOML/JSON
  errors; `cohen_kappa`→NaN on single class; bootstrap non-finite filtering; ANN
  dim-guard; `_jaccard(∅,∅)=0`.
- **Honesty surface:** dashboard headline correctly tagged **Tier-B** (real Tier-A
  mechanism block rendered); distilled-judge κ demoted to **diagnostic** with a
  disclosure (mock lexical-separability, not RQ3); latency labelled **modelled**;
  false-hit gains a Wilson CI; Holm–Bonferroni actually applied (pseudo-p floored);
  pre-registration hash embedded; Tier-B relabelled **emergent-structure synthetic**.
- **Packaging:** renderer moved into `aegis/metrics.py` (formerly `aegis/report.py`); non-editable `pip install .`
  verified in CI.

### Notes
- Test count grew from 92 → **137** through the hardening passes.
- Headline numbers are Tier-B (emergent-structure *synthetic*); Tier-A is a labelled
  mechanism check; the false-hit rate is a deliberate adversarial worst case; all
  offline figures use the deterministic MockProvider (cost/latency are modelled).
