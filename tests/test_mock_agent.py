"""M0 mock agent: spans/edges written, flags set, trace finalized."""
from __future__ import annotations

from conftest import FakeGateway

from aegis.mock_agent import MockAgent, run_workload
from aegis.schema import (
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_LLM,
    OUTCOME_FAIL,
    OUTCOME_OK,
)
from aegis.store import TraceStore
from aegis.workload import Scenario, generate_workload


def _store(tmp_path):
    return TraceStore(str(tmp_path / "t.sqlite"))


def _mk(task, steps, labels=None):
    return Scenario(task=task, steps=steps, tier="A",
                    labels=labels or {"dup_group": None, "hard": False,
                                      "injected_failures": [], "redundant": False})


def test_basic_run_writes_trace_spans_edges(tmp_path):
    store = _store(tmp_path)
    agent = MockAgent(FakeGateway(store), store)
    sc = _mk("t", [
        {"type": "plan", "name": "p"},
        {"type": "tool", "tool": "search", "args": {"q": "x"}},
        {"type": "llm", "prompt": "hello world"},
    ])
    tid = agent.run(sc)

    trace = store.get_trace(tid)
    assert trace is not None
    assert trace.ended_at is not None       # finalized
    assert trace.outcome == OUTCOME_OK
    assert trace.total_cost > 0             # llm span carried cost
    # held-out labels copied into meta
    assert trace.meta["hard"] is False

    spans = store.spans_for(tid)
    assert len(spans) == 3
    assert sum(1 for s in spans if s.kind == KIND_LLM) == 1
    # a linear chain of edges between consecutive spans
    assert len(store.edges_for(tid)) == 2


def test_schema_violation_flag(tmp_path):
    store = _store(tmp_path)
    agent = MockAgent(FakeGateway(store), store)
    sc = _mk("t", [
        {"type": "tool", "tool": "search", "args": None},   # malformed
        {"type": "llm", "prompt": "q"},
    ])
    tid = agent.run(sc)
    tool_spans = [s for s in store.spans_for(tid) if s.kind == "tool"]
    assert FLAG_SCHEMA_VIOLATION in tool_spans[0].flags


def test_loop_flag_on_repeated_tool(tmp_path):
    store = _store(tmp_path)
    agent = MockAgent(FakeGateway(store), store)
    sc = _mk("t", [
        {"type": "tool", "tool": "search", "args": {"q": "x"}},
        {"type": "tool", "tool": "search", "args": {"q": "x"}},  # identical -> loop
        {"type": "llm", "prompt": "q"},
    ])
    tid = agent.run(sc)
    tool_spans = [s for s in store.spans_for(tid) if s.kind == "tool"]
    assert FLAG_LOOP not in tool_spans[0].flags
    assert FLAG_LOOP in tool_spans[1].flags


def test_no_terminate_marks_fail(tmp_path):
    store = _store(tmp_path)
    agent = MockAgent(FakeGateway(store), store)
    steps = [{"type": "tool", "tool": "search", "args": {"i": i}} for i in range(20)]
    tid = agent.run(_mk("runaway", steps))
    trace = store.get_trace(tid)
    assert trace.outcome == OUTCOME_FAIL
    spans = store.spans_for(tid)
    assert any(FLAG_NO_TERMINATE in s.flags for s in spans)
    # budget was enforced
    assert len(spans) <= MockAgent.MAX_STEPS


def test_run_workload_batch(tmp_path):
    store = _store(tmp_path)
    agent = MockAgent(FakeGateway(store), store)
    scenarios = generate_workload(15, seed=4)
    tids = run_workload(agent, scenarios)
    assert len(tids) == 15
    assert store.counts()["traces"] == 15


class _RecordingGateway(FakeGateway):
    def __init__(self, store):
        super().__init__(store)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return super().chat(messages, **kwargs)


def test_llm_steps_accumulate_conversation_history(tmp_path):
    store = _store(tmp_path)
    gw = _RecordingGateway(store)
    agent = MockAgent(gw, store)
    sc = _mk("multi-turn", [
        {"type": "plan", "name": "p"},
        {"type": "llm", "prompt": "first question"},
        {"type": "llm", "prompt": "second question"},
    ])
    agent.run(sc)
    assert len(gw.calls) == 2
    assert gw.calls[0] == [{"role": "user", "content": "first question"}]
    assert [m["role"] for m in gw.calls[1]] == ["user", "assistant", "user"]
    assert gw.calls[1][0]["content"] == "first question"
    assert gw.calls[1][1]["content"]  # prior assistant reply retained
    assert gw.calls[1][2]["content"] == "second question"
