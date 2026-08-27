"""M5 — self-contained HTML dashboard.

Deliberately NOT a Next.js app: a single dependency-free HTML file (inline CSS,
no build step, opens anywhere). Renders the tiered KPI bundle honestly — CIs on
every rate, corpus tier labelled, and negative/limitation notes shown, not hidden
(DESIGN.md §7 M5, §11).

Ships INSIDE the `aegis` package so a non-editable `pip install .` can render a
report (the old `dashboard.report` location is kept as a thin shim).
"""
from __future__ import annotations

import html
import json
from typing import Any


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.4f}"
    return html.escape(str(x))


def _ci(d: dict | None) -> str:
    if not isinstance(d, dict):
        return _fmt(d)
    if "value" in d and "lo" in d:
        return f"{_fmt(d['value'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}]</span>"
    if "mean_delta" in d:
        return f"{_fmt(d['mean_delta'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}], p={_fmt(d.get('p_two_sided'))}</span>"
    if "mean" in d and "lo" in d:
        return f"{_fmt(d['mean'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}]</span>"
    return _fmt(json.dumps(d))


def _kv_table(d: dict) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{_ci(v) if isinstance(v, dict) else _fmt(v)}</td></tr>"
        for k, v in d.items()
    )
    return f"<table>{rows}</table>" if rows else "<p class='muted'>(none)</p>"


def render_report(bundle: dict, out_path: str) -> str:
    kpis = bundle.get("kpis", {})
    headline = kpis.get("headline", {})
    diagnostic = kpis.get("diagnostic", {})
    mechanism = kpis.get("mechanism", {})       # Tier-B emergent-duplication recovery
    meta = kpis.get("meta", {})

    safety = bundle.get("safety", {})
    regression = bundle.get("regression", {})
    rq1 = bundle.get("rq1", {})
    failure = bundle.get("failure_report", {})
    gw = bundle.get("gateway_metrics", {})
    plane_a = bundle.get("plane_a", {})
    policies = bundle.get("policies_summary", {})
    corpus = bundle.get("corpus", {})
    tier_a_kpis = bundle.get("tier_a_kpis", {})
    tier_a_mech = tier_a_kpis.get("mechanism", {})  # the REAL Tier-A ground-truth block

    css = """
    :root{color-scheme:light dark;}
    body{font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;padding:2rem;
         background:#0f1220;color:#e8eaf2;}
    @media (prefers-color-scheme:light){body{background:#f7f8fc;color:#1a1c25;}}
    h1{font-size:1.5rem;margin:0 0 .25rem;} h2{font-size:1.05rem;margin:1.6rem 0 .5rem;border-bottom:1px solid #8884;padding-bottom:.25rem;}
    .sub{opacity:.7;margin:0 0 1rem;} .muted{opacity:.6;}
    .cards{display:flex;flex-wrap:wrap;gap:.75rem;margin:.5rem 0 1rem;}
    .card{background:#ffffff10;border:1px solid #8883;border-radius:10px;padding:.75rem 1rem;min-width:170px;}
    .card .n{font-size:1.4rem;font-weight:600;} .card .l{opacity:.7;font-size:.8rem;}
    table{border-collapse:collapse;width:100%;margin:.25rem 0;} td,th{border:1px solid #8883;padding:.35rem .6rem;text-align:left;vertical-align:top;}
    .ci{opacity:.6;font-size:.85em;} .tag{display:inline-block;font-size:.72rem;padding:.1rem .5rem;border-radius:99px;border:1px solid #8886;margin-left:.5rem;}
    .warn{background:#f5a62322;border:1px solid #f5a62366;border-radius:8px;padding:.5rem .75rem;margin:.5rem 0;font-size:.9rem;}
    code{background:#8882;padding:.05rem .3rem;border-radius:4px;}
    """

    def card(label, value):
        return f"<div class='card'><div class='n'>{value}</div><div class='l'>{html.escape(label)}</div></div>"

    cost = headline.get("cost_saved_pct", {})
    hit = headline.get("cache_hit_rate", {})
    fh = headline.get("false_hit_rate", {})
    dq = headline.get("downroute_quality_delta", {})

    cards = "".join([
        card("cost saved %", _fmt(cost.get("value", "—")) if isinstance(cost, dict) else _fmt(cost)),
        card("cache hit-rate", _fmt(hit.get("value", "—")) if isinstance(hit, dict) else _fmt(hit)),
        card("false-hit rate", _fmt(fh.get("value", "—")) if isinstance(fh, dict) else _fmt(fh)),
        card("downroute quality Δ", _fmt(dq.get("value", "—")) if isinstance(dq, dict) else _fmt(dq)),
        card("safety pass-rate", _fmt(safety.get("pass_rate", "—"))),
    ])

    ta = corpus.get("tier_a", {})
    tb = corpus.get("tier_b", {})
    tier_warn = (
        "<div class='warn'><b>Honesty note.</b> <b>Headline KPIs are Tier-B</b>, an "
        "<b>emergent-structure SYNTHETIC</b> corpus: duplication <i>emerges</i> from a fixed "
        f"intent bank under Zipf popularity (measured at <b>{_fmt(tb.get('measured_exact_dup_rate','—'))}</b>), "
        "so it is discovered rather than dialed — but it is <b>not</b> a claim of external validity. "
        "External validity requires real production traces, which are <b>not yet wired</b>. The "
        f"~{_fmt(tb.get('measured_exact_dup_rate','—'))} duplication is a property of the fixed intent bank and "
        "is <b>higher than realistic traffic</b>. Tier-A (planted duplication "
        f"{_fmt(ta.get('measured_exact_dup_rate','—'))}) is shown separately as a <b>mechanism check</b>, never as a "
        "headline. Latency is reported end-to-end (misses pay embedding overhead); it is not excluded. False-hit "
        "rate is measured on an adversarial minimal-pair set.</div>"
    )

    html_doc = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AEGIS — Benchmark Report</title><style>{css}</style></head><body>
<h1>AEGIS — Benchmark Report</h1>
<p class="sub">Agent Efficiency, Graph-Intelligence &amp; Scoring · seed={_fmt(meta.get('seed','—'))} · n_requests={_fmt(meta.get('n_requests','—'))}</p>
{tier_warn}
<div class="cards">{cards}</div>

<h2>Headline KPIs <span class="tag">Tier-B headline · 95% CIs</span></h2>
{_kv_table(headline)}

<h2>Diagnostic</h2>
{_kv_table(diagnostic)}

<h2>Tier-A mechanism (planted, held-out ground truth) <span class="tag">Tier-A ground truth (held out)</span></h2>
{_kv_table(tier_a_mech)}

<h2>Tier-B emergent duplication recovery <span class="tag">Tier-B (emergent, measured)</span></h2>
{_kv_table(mechanism)}

<h2>RQ1 — graph-mined policies: interpretable vs learned</h2>
{_kv_table(rq1)}

<h2>Safety invariants (Plane A, free)</h2>
{_kv_table(safety)}

<h2>Harness regression (determinism)</h2>
{_kv_table(regression)}

<h2>Failure-mode report</h2>
{_kv_table(failure)}

<h2>Policies mined <span class="tag">applied in shadow / enforce; prune = recommend-only</span></h2>
{_kv_table(policies)}

<h2>Gateway runtime counters</h2>
{_kv_table(gw)}

<h2>Plane-A counterfactual (free replay)</h2>
{_kv_table({k: v for k, v in plane_a.items() if not isinstance(v, list)})}

<p class="muted" style="margin-top:2rem">Generated by <code>aegis.report</code>. Self-contained; no external assets.</p>
</body></html>"""

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html_doc)
    return out_path
