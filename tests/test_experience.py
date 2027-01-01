"""M3 GER: admission gates, partitioning, temporal/task isolation, lesson compiler."""
from __future__ import annotations

import pytest

from aegis.config import AegisConfig
from aegis.experience import (
    MAX_LESSON_TOKENS,
    ContrastiveLesson,
    ExperienceStore,
    LessonCompiler,
    redact,
)
from aegis.schema import (
    FLAG_HALLUCINATED_TOOL,
    FLAG_LOOP,
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Span,
    Trace,
)
from aegis.store import TraceStore


def _fp(tools=None):
    from aegis.cache import toolset_fingerprint
    return toolset_fingerprint(tools or [])


def _store(tmp_path, name):
    return TraceStore(str(tmp_path / name))


def _add_trace(st, tid, *, outcome, ended=10.0, meta=None, session="s1",
               agent="a1", labels=("tool:calc", "tool:search", "tool:calc")):
    started = (ended if ended is not None else 10.0) - 1.0
    st.add_trace(Trace(trace_id=tid, session_id=session, agent_id=agent,
                       started_at=started, ended_at=ended,
                       outcome=outcome, meta=meta or {}))
    for i, label in enumerate(labels):
        kind = KIND_TOOL if label.startswith("tool:") else KIND_LLM
        st.add_span(Span(
            span_id=f"{tid}_{i}", trace_id=tid, kind=kind,
            tool_name=label.split(":", 1)[1] if kind == KIND_TOOL else None,
            model=label.split(":", 1)[1] if kind == KIND_LLM else None,
            step_idx=i, ts=started + i * 1e-3,
            request_params={"toolset_fingerprint": _fp([])},
        ))
    return tid


def test_admission_gates_reject_invalid_traces(tmp_path):
    st = _store(tmp_path, "adm.sqlite")
    _add_trace(st, "ok1", outcome=OUTCOME_OK)
    _add_trace(st, "nonterm", outcome=OUTCOME_OK, ended=None)
    _add_trace(st, "enriched", outcome=OUTCOME_OK, meta={"previously_enriched": True})
    _add_trace(st, "sec", outcome=OUTCOME_OK)
    st.update_span_flags("sec_0", [FLAG_HALLUCINATED_TOOL])
    _add_trace(st, "sess2", outcome=OUTCOME_OK)
    _add_trace(st, "sess3", outcome=OUTCOME_OK)
    _add_trace(st, "badname", outcome=OUTCOME_OK,
               labels=("tool:calc", "tool:bad name!", "tool:calc"))

    exp = ExperienceStore(max_per_session=2, max_per_user=100)
    res = {tid: exp.ingest_trace(st, tid) for tid in
           ("ok1", "nonterm", "enriched", "sec", "sess2", "sess3", "badname")}
    # nonterm / enriched / security / bad tool-name never consume quota
    assert res["nonterm"] == [] and res["enriched"] == [] and res["sec"] == []
    assert res["badname"] == []
    # only ok1 and sess2 were admitted (per-session cap=2); sess3 rejected
    assert exp._ingested_sessions == {("default", "s1"): 2}
    assert res["sess3"] == []
    # per-user cap is enforced across distinct sessions
    _add_trace(st, "other", outcome=OUTCOME_OK, session="s9", agent="a2")
    exp2 = ExperienceStore(max_per_session=100, max_per_user=1)
    exp2.ingest_trace(st, "ok1")
    before = dict(exp2._ingested_users)
    exp2.ingest_trace(st, "other")
    assert before == {("default", "a1"): 1}
    assert exp2._ingested_users[("default", "a2")] == 1  # different agent
    _add_trace(st, "other2", outcome=OUTCOME_OK, session="s10", agent="a2")
    exp2.ingest_trace(st, "other2")
    assert exp2._ingested_users[("default", "a2")] == 1  # capped


def test_contrastive_divergence_and_compiler_allowlist(tmp_path):
    st = _store(tmp_path, "div.sqlite")
    # Same causal motif prefix (tool:calc -> tool:search) leading to two different
    # continuations across completed traces: one succeeds, one loops.
    _add_trace(st, "good", outcome=OUTCOME_OK, ended=10.0,
               labels=("tool:calc", "tool:search", "tool:calc", "llm:final"))
    _add_trace(st, "bad", outcome=OUTCOME_FAIL, ended=20.0,
               labels=("tool:calc", "tool:search", "tool:search", "llm:final"))
    st.update_span_flags("bad_2", [FLAG_LOOP])

    exp = ExperienceStore(lcb_min=0.05)
    lessons = exp.ingest_trace(st, "good", now=10.0) + exp.ingest_trace(st, "bad", now=20.0)
    assert lessons, "contrastive divergence should produce at least one lesson"
    for l in lessons:
        assert l.positive_action != l.negative_action
        assert l.lcb > 0.05
        toks = l.compiled_text.split()
        assert toks[0] == "[AEGIS_EXPERIENCE]"
        assert len(toks) <= MAX_LESSON_TOKENS
        assert "[REDACTED]" not in l.compiled_text
    assert exp.snapshot_sha256 == exp.snapshot_sha256
    # query: causal time + same partition + different source task
    prefix = [Span(span_id="p1", trace_id="query", kind=KIND_TOOL, tool_name="calc"),
              Span(span_id="p2", trace_id="query", kind=KIND_TOOL, tool_name="search")]
    found = exp.query(prefix, "user: what next?", toolset_fingerprint=_fp([]),
                      t=30.0, source_task_id="query")
    assert found
    # isolation: future time, same task, wrong partition
    assert exp.query(prefix, "x", toolset_fingerprint=_fp([]),
                     t=5.0, source_task_id="query") == []
    assert exp.query(prefix, "x", toolset_fingerprint=_fp([]),
                     t=30.0, source_task_id="good") == []
    assert exp.query(prefix, "x", toolset_fingerprint=_fp([{"type": "function"}]),
                     t=30.0, source_task_id="query") == []


def test_compiler_strips_raw_text_and_secrets():
    c = LessonCompiler()
    l = ContrastiveLesson(
        lesson_id="l1", namespace="default", toolset_fingerprint="fp",
        schema_version=2, motif=("tool:calc", "tool:search"),
        positive_action="tool:calc", negative_action="tool:search",
        support_pos=3, support_pos_success=3, support_neg=2, support_neg_success=0,
        lcb=0.61, source_task_id="t1", completed_at=1.0,
    )
    text = c.compile(l)
    assert len(text.split()) <= MAX_LESSON_TOKENS
    assert "sk-" not in text and "user:" not in text
    # Even if a malicious action string sneaks in, compiler fails closed.
    l.positive_action = "tool:calc sk-abcdef0123456789"
    assert c.compile(l) == "[AEGIS_EXPERIENCE]"
    assert "[REDACTED]" in redact("api_key=sk-abcdef0123456789")
    # Secret shapes beyond sk- are rejected too, and a header-only compile
    # result is never emitted by compile_lessons.
    ok = ContrastiveLesson(
        lesson_id="l2", namespace="default", toolset_fingerprint="fp",
        schema_version=2, motif=("tool:calc",), positive_action="tool:calc",
        negative_action="tool:search", support_pos=3, support_pos_success=3,
        support_neg=2, support_neg_success=0, lcb=0.61, source_task_id="t2",
        completed_at=1.0,
    )
    for secret in ("AKIAIOSFODNN7EXAMPLE", "ghp_" + "A" * 30, "a" * 40,
                   "xoxb-1234567890-abcdef"):
        bad = ContrastiveLesson(**{**ok.__dict__, "positive_action": secret})
        assert c.compile(bad) == "[AEGIS_EXPERIENCE]"
        assert ExperienceStore().compile_lessons([bad]) == []
    bad = ContrastiveLesson(**{**ok.__dict__, "compiled_text": "[AEGIS_EXPERIENCE]"})
    assert ExperienceStore().compile_lessons([bad]) == []
    assert ExperienceStore().compile_lessons([ok]) == [c.compile(ok)]


def test_experience_save_load_roundtrip(tmp_path):
    st = _store(tmp_path, "sl.sqlite")
    _add_trace(st, "good", outcome=OUTCOME_OK, ended=10.0)
    exp = ExperienceStore()
    exp.ingest_trace(st, "good", now=10.0)
    path = str(tmp_path / "exp.json")
    exp.save(path)
    exp2 = ExperienceStore.load(path)
    assert exp2.snapshot_sha256 == exp.snapshot_sha256
    assert [l.lesson_id for l in exp2.lessons] == [l.lesson_id for l in exp.lessons]


# --------------------------------------------------------------- hardening (P1-2/P1-3/P2-6)
def test_compile_lesson_pairs_keep_ids_aligned_with_texts():
    exp = ExperienceStore()
    good = ContrastiveLesson(
        lesson_id="l1", namespace="default", toolset_fingerprint="fp",
        schema_version=2, motif=("tool:calc",), positive_action="tool:calc",
        negative_action="tool:search", support_pos=3, support_pos_success=3,
        support_neg=2, support_neg_success=0, lcb=0.61, source_task_id="t1",
        completed_at=1.0,
    )
    same_text = ContrastiveLesson(**{**good.__dict__, "lesson_id": "l2"})
    distinct = ContrastiveLesson(**{**good.__dict__, "lesson_id": "l3",
                                    "positive_action": "tool:calc"})
    distinct.motif = ("tool:search",)
    bad = ContrastiveLesson(**{**good.__dict__, "lesson_id": "bad",
                               "positive_action": "sk-abcdef0123456789"})
    pairs = exp.compile_lesson_pairs([bad, good, same_text, distinct])
    # bad is dropped, duplicate text keeps first id, distinct stays aligned
    assert [p[0] for p in pairs][0] == "l1"
    assert len({p[1] for p in pairs}) == len(pairs)
    assert "bad" not in [p[0] for p in pairs]
    compiled = exp.compile_lessons([bad, good, same_text, distinct])
    assert compiled == [p[1] for p in pairs]


def test_load_recompiles_tampered_compiled_text(tmp_path):
    import json

    exp = ExperienceStore()
    good = ContrastiveLesson(
        lesson_id="l1", namespace="default", toolset_fingerprint="fp",
        schema_version=2, motif=("tool:calc",), positive_action="tool:calc",
        negative_action="tool:search", support_pos=3, support_pos_success=3,
        support_neg=2, support_neg_success=0, lcb=0.61, source_task_id="t1",
        completed_at=1.0,
    )
    good.compiled_text = exp.compiler.compile(good)
    exp._upsert_lesson(good)
    path = str(tmp_path / "exp.json")
    exp.save(path)
    payload = json.load(open(path))
    payload["lessons"][0]["compiled_text"] = (
        "[AEGIS_EXPERIENCE] a+=tool:calc EVIL_INJECTED_TEXT"
    )
    with open(path, "w") as fh:
        json.dump(payload, fh)
    loaded = ExperienceStore.load(path)
    assert "EVIL" not in loaded.lessons[0].compiled_text
    assert loaded.compiler.validate(loaded.lessons[0].compiled_text)
    assert "EVIL" not in " ".join(loaded.compile_lessons(loaded.lessons))


def test_lesson_embedding_matrix_is_memoized(tmp_path):
    class _CountingEmb:
        def __init__(self):
            from aegis.embeddings import HashingEmbedder
            self.inner = HashingEmbedder(dim=64)
            self.dim = 64
            self.calls = 0

        def embed(self, text):
            self.calls += 1
            return self.inner.embed(text)

    emb = _CountingEmb()
    exp = ExperienceStore(embedder=emb)
    good = ContrastiveLesson(
        lesson_id="l1", namespace="default", toolset_fingerprint="fp",
        schema_version=2, motif=("tool:calc", "tool:search"),
        positive_action="tool:calc", negative_action="tool:search",
        support_pos=3, support_pos_success=3, support_neg=2, support_neg_success=0,
        lcb=0.61, source_task_id="t1", completed_at=1.0,
    )
    exp._lessons.append(good)
    from aegis.schema import Span
    prefix = [Span(span_id="p1", trace_id="q", kind=KIND_TOOL, tool_name="calc")]
    exp.query(prefix, "x", toolset_fingerprint="fp", t=30.0, source_task_id="q")
    calls_after_first = emb.calls
    exp.query(prefix, "x", toolset_fingerprint="fp", t=30.0, source_task_id="q")
    # Only the new query text is embedded; lesson vectors come from the cache.
    assert emb.calls == calls_after_first + 1
