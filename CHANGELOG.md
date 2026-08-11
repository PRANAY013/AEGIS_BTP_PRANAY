# Changelog

All notable changes to AEGIS are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow SemVer.

## [0.1.0] — 2026-07-31

Initial complete release. Local-first agent-efficiency platform; runs fully
offline on the deterministic MockProvider. 22 modules, ~4,000 LOC, 137 tests.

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
  gold (`aegis/gold.py`), with numpy stats (bootstrap CIs, Cohen's κ, Holm–Bonferroni).
- **M5 Dashboard** — self-contained HTML report with CIs and tier labels.
- **Providers** — `MockProvider` (offline default), `LocalLLMProvider`
  (Ollama/LM Studio/llama.cpp/vLLM, zero-cost), `OpenAICompatibleProvider`.
- **CLI** — `aegis bench|sweep|mock|mine|report|gateway|test`; dual-tier benchmark;
  `sweep` runs ≥10 seeds over a per-seed-varied corpus with an across-seed t-95% CI.
- **Docs** — DESIGN, README, ARCHITECTURE, API, EVALUATION, RESULTS, ROADMAP,
  REPORT (+ LaTeX `docs/thesis.tex`); Makefile, Dockerfile, docker-compose, CI, LICENSE (MIT).

- **Real-trace path** — `aegis/datasets.py` (OpenAI/ShareGPT JSONL loader), `aegis/real_bench.py`,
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
- **Packaging:** renderer moved into `aegis/report.py`; non-editable `pip install .`
  verified in CI.

### Notes
- Test count grew from 92 → **137** through the hardening passes.
- Headline numbers are Tier-B (emergent-structure *synthetic*); Tier-A is a labelled
  mechanism check; the false-hit rate is a deliberate adversarial worst case; all
  offline figures use the deterministic MockProvider (cost/latency are modelled).
