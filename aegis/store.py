"""M1 — Trace & Decision store (SQLite).

Single-file, zero-config, thread-safe-enough for the gateway. Stores full spans
(incl. cache keys + embeddings), trajectory edges, and AEGIS decision metadata.
`schema_version` is recorded per trace so older traces are detectable on replay.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from typing import Iterator, Optional

from .schema import Decision, Edge, Span, Trace

_CREATE = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY, session_id TEXT, agent_id TEXT, schema_version INTEGER,
    started_at REAL, ended_at REAL, outcome TEXT, total_cost REAL, total_latency_ms REAL,
    task TEXT, meta TEXT
);
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY, trace_id TEXT, kind TEXT, parent_id TEXT, model TEXT,
    tool_name TEXT, request_fingerprint TEXT, exact_key TEXT, embedding TEXT,
    request_params TEXT, input TEXT, output TEXT, tokens_in INTEGER, tokens_out INTEGER,
    cost REAL, latency_ms REAL, ts REAL, flags TEXT
);
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, from_span TEXT, to_span TEXT,
    transition_type TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    span_id TEXT PRIMARY KEY, trace_id TEXT, cache_result TEXT, similarity REAL,
    verifier_pass INTEGER, route_chosen TEXT, policy_applied TEXT, shadow INTEGER,
    fail_open INTEGER, cognitive_latency_ms REAL, budget_exceeded INTEGER,
    stage_latency_ms TEXT
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_edges_trace ON edges(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_exact ON spans(exact_key);
"""


# Columns added after the original v1 decisions schema (additive migration).
_DECISION_ADDED_COLUMNS = {
    "cognitive_latency_ms": "REAL",
    "budget_exceeded": "INTEGER",
    "stage_latency_ms": "TEXT",
}


def _dumps(x) -> Optional[str]:
    return None if x is None else json.dumps(x)


def _loads(x):
    return None if x is None else json.loads(x)


class TraceStore:
    def __init__(self, db_path: str = "aegis.sqlite"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_CREATE)
            self._migrate_decisions()
            self._conn.commit()

    def _migrate_decisions(self) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(decisions)").fetchall()
        }
        for name, decl in _DECISION_ADDED_COLUMNS.items():
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE decisions ADD COLUMN {name} {decl}"
                )

    # --- writes ---
    def add_trace(self, t: Trace) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (t.trace_id, t.session_id, t.agent_id, t.schema_version, t.started_at,
                 t.ended_at, t.outcome, t.total_cost, t.total_latency_ms, t.task,
                 _dumps(t.meta)),
            )
            self._conn.commit()

    def add_span(self, s: Span) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO spans
                   (span_id, trace_id, kind, parent_id, model, tool_name,
                    request_fingerprint, exact_key, embedding, request_params,
                    input, output, tokens_in, tokens_out, cost, latency_ms, ts, flags)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (s.span_id, s.trace_id, s.kind, s.parent_id, s.model, s.tool_name,
                 s.request_fingerprint, s.exact_key, _dumps(s.embedding),
                 _dumps(s.request_params), _dumps(s.input), _dumps(s.output),
                 s.tokens_in, s.tokens_out, s.cost, s.latency_ms, s.ts, _dumps(s.flags)),
            )
            self._conn.commit()

    def add_edge(self, e: Edge) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO edges (trace_id, from_span, to_span, transition_type) VALUES (?,?,?,?)",
                (e.trace_id, e.from_span, e.to_span, e.transition_type),
            )
            self._conn.commit()

    def add_decision(self, d: Decision) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO decisions
                   (span_id, trace_id, cache_result, similarity, verifier_pass,
                    route_chosen, policy_applied, shadow, fail_open,
                    cognitive_latency_ms, budget_exceeded, stage_latency_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (d.span_id, d.trace_id, d.cache_result, d.similarity,
                 None if d.verifier_pass is None else int(d.verifier_pass),
                 d.route_chosen, d.policy_applied, int(d.shadow), int(d.fail_open),
                 float(getattr(d, "cognitive_latency_ms", 0.0) or 0.0),
                 int(bool(getattr(d, "budget_exceeded", False))),
                 _dumps(getattr(d, "stage_latency_ms", {}) or {})),
            )
            self._conn.commit()

    def update_span_flags(self, span_id: str, flags: list[str]) -> None:
        with self._lock:
            self._conn.execute("UPDATE spans SET flags=? WHERE span_id=?",
                               (_dumps(flags), span_id))
            self._conn.commit()

    # --- reads ---
    def _row_to_span(self, r: sqlite3.Row) -> Span:
        return Span(
            span_id=r["span_id"], trace_id=r["trace_id"], kind=r["kind"],
            parent_id=r["parent_id"], model=r["model"], tool_name=r["tool_name"],
            request_fingerprint=r["request_fingerprint"], exact_key=r["exact_key"],
            embedding=_loads(r["embedding"]), request_params=_loads(r["request_params"]) or {},
            input=_loads(r["input"]), output=_loads(r["output"]),
            tokens_in=r["tokens_in"], tokens_out=r["tokens_out"], cost=r["cost"],
            latency_ms=r["latency_ms"], ts=r["ts"], flags=_loads(r["flags"]) or [],
        )

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
        if not r:
            return None
        return Trace(
            trace_id=r["trace_id"], session_id=r["session_id"], agent_id=r["agent_id"],
            schema_version=r["schema_version"], started_at=r["started_at"],
            ended_at=r["ended_at"], outcome=r["outcome"], total_cost=r["total_cost"],
            total_latency_ms=r["total_latency_ms"], task=r["task"], meta=_loads(r["meta"]) or {},
        )

    def spans_for(self, trace_id: str) -> list[Span]:
        with self._lock:
            rows = self._conn.execute(
                # Insertion order (rowid) IS the trajectory order and is
                # deterministic; ts jitter between sub-ms spans is not.
                "SELECT * FROM spans WHERE trace_id=? ORDER BY rowid", (trace_id,)
            ).fetchall()
        return [self._row_to_span(r) for r in rows]

    def edges_for(self, trace_id: str) -> list[Edge]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM edges WHERE trace_id=? ORDER BY id", (trace_id,)
            ).fetchall()
        return [Edge(trace_id=r["trace_id"], from_span=r["from_span"],
                     to_span=r["to_span"], transition_type=r["transition_type"]) for r in rows]

    def decision_for(self, span_id: str) -> Optional[Decision]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM decisions WHERE span_id=?", (span_id,)).fetchone()
        if not r:
            return None
        keys = set(r.keys())
        vp = r["verifier_pass"]
        return Decision(
            span_id=r["span_id"], trace_id=r["trace_id"], cache_result=r["cache_result"],
            similarity=r["similarity"], verifier_pass=None if vp is None else bool(vp),
            route_chosen=r["route_chosen"], policy_applied=r["policy_applied"],
            shadow=bool(r["shadow"]), fail_open=bool(r["fail_open"]),
            cognitive_latency_ms=float(r["cognitive_latency_ms"] or 0.0)
            if "cognitive_latency_ms" in keys else 0.0,
            budget_exceeded=bool(r["budget_exceeded"])
            if "budget_exceeded" in keys else False,
            stage_latency_ms=(_loads(r["stage_latency_ms"]) or {})
            if "stage_latency_ms" in keys else {},
        )

    def all_trace_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT trace_id FROM traces ORDER BY started_at").fetchall()
        return [r["trace_id"] for r in rows]

    def all_traces(self) -> list[Trace]:
        return [t for tid in self.all_trace_ids() if (t := self.get_trace(tid))]

    def iter_llm_spans(self) -> Iterator[Span]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM spans WHERE kind='llm' ORDER BY ts, rowid").fetchall()
        for r in rows:
            yield self._row_to_span(r)

    def all_decisions(self) -> list[Decision]:
        with self._lock:
            rows = self._conn.execute("SELECT span_id FROM decisions").fetchall()
        return [d for r in rows if (d := self.decision_for(r["span_id"]))]

    def counts(self) -> dict:
        with self._lock:
            def c(tbl):
                return self._conn.execute(f"SELECT COUNT(*) AS n FROM {tbl}").fetchone()["n"]
            return {"traces": c("traces"), "spans": c("spans"),
                    "edges": c("edges"), "decisions": c("decisions")}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
