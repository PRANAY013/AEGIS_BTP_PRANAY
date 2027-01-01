from __future__ import annotations

import json

from aegis.config import AegisConfig
from aegis.gateway import Gateway
from aegis.providers import ChatRequest, ChatResponse
from aegis.schema import KIND_TOOL, OUTCOME_FAIL, OUTCOME_OK
from aegis.store import TraceStore
from aegis.tool_agent import ToolLoopAgent
from aegis.tool_agent import ToolSpec, calculator, default_tools, execute_tool, tool_schemas


class ScriptedProvider:
    """Deterministic provider for offline tool-loop tests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(ChatRequest(
            model=request.model,
            messages=json.loads(json.dumps(request.messages)),
            tools=list(request.tools or []),
            tool_choice=request.tool_choice,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            stop=request.stop,
            response_format=request.response_format,
            seed=request.seed,
        ))
        if not self.responses:
            raise AssertionError("ScriptedProvider ran out of responses")
        next_item = self.responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _tool_call(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_execute_tool_and_schema():
    tools = [ToolSpec("calculator", "calc", {"type": "object", "properties": {"expression": {"type": "string"}}}, calculator)]
    out = json.loads(execute_tool(tools, "calculator", '{"expression":"2+3*4"}'))
    assert out["value"] == 14
    schemas = tool_schemas(default_tools())
    assert any(s["function"]["name"] == "calculator" for s in schemas)


def test_tool_loop_executes_tool_and_returns_answer(tmp_path):
    provider = ScriptedProvider([
        ChatResponse(
            text="",
            model="mock-large",
            tool_calls=[_tool_call("calculator", {"expression": "2 + 2"})],
            raw_message={"role": "assistant", "content": None, "tool_calls": [_tool_call("calculator", {"expression": "2 + 2"})]},
        ),
        ChatResponse(text="4", model="mock-large", raw_message={"role": "assistant", "content": "4"}),
    ])
    cfg = AegisConfig(db_path=str(tmp_path / "t.sqlite"), default_cache_mode="off")
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=provider)
    agent = ToolLoopAgent(gw, store, max_steps=4)

    result = agent.run("What is 2+2? Use the calculator.")

    assert result.outcome == OUTCOME_OK
    assert result.answer == "4"
    assert result.tool_calls_made == 1
    # second request should include the tool result from the first turn.
    assert len(provider.requests) == 2
    assert provider.requests[1].messages[-2]["role"] == "assistant"
    assert provider.requests[1].messages[-1]["role"] == "tool"
    tool_payload = json.loads(provider.requests[1].messages[-1]["content"])
    assert tool_payload["value"] == 4
    spans = store.spans_for(result.trace_id)
    assert any(s.kind == KIND_TOOL and s.tool_name == "calculator" for s in spans)
    trace = store.get_trace(result.trace_id)
    assert trace is not None and trace.outcome == OUTCOME_OK


def test_tool_loop_max_steps_fails_safely(tmp_path):
    provider = ScriptedProvider([
        ChatResponse(text="", model="mock-large", tool_calls=[_tool_call("calculator", {"expression": "1+1"}, call_id=f"c{i}")],
                     raw_message={"role": "assistant", "content": None, "tool_calls": [_tool_call("calculator", {"expression": "1+1"}, call_id=f"c{i}")]})
        for i in range(3)
    ])
    cfg = AegisConfig(db_path=str(tmp_path / "t.sqlite"), default_cache_mode="off")
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=provider)
    agent = ToolLoopAgent(gw, store, max_steps=3)

    result = agent.run("loop forever")

    assert result.outcome == OUTCOME_FAIL
    assert result.steps == 3
    assert result.tool_calls_made == 3
    assert store.get_trace(result.trace_id).outcome == OUTCOME_FAIL


def test_malformed_tool_args_are_reported_not_crash(tmp_path):
    bad_call = {"id": "call_bad", "type": "function", "function": {"name": "calculator", "arguments": "{not json"}}
    provider = ScriptedProvider([
        ChatResponse(text="", model="mock-large", tool_calls=[bad_call], raw_message={"role": "assistant", "content": None, "tool_calls": [bad_call]}),
        ChatResponse(text="tool failed", model="mock-large", raw_message={"role": "assistant", "content": "tool failed"}),
    ])
    cfg = AegisConfig(db_path=str(tmp_path / "t.sqlite"), default_cache_mode="off")
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=provider)
    agent = ToolLoopAgent(gw, store)

    result = agent.run("bad args")

    assert result.outcome == OUTCOME_OK
    tool_msg = [m for m in result.messages if m.get("role") == "tool"][0]
    payload = json.loads(tool_msg["content"])
    assert "invalid JSON arguments" in payload["error"]
