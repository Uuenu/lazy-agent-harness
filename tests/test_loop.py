import json

from harness.llm import LLMAuthError, LLMContextOverflow, LLMError
from harness.compaction import SUMMARY_MARKER

from .helpers import call, make_agent, resp

LAZY_FLOW = [
    resp("loading", [call("load_skill", {"name": "demo"}, "c1")]),
    resp(None, [call("call_tool", {"name": "add", "arguments": {"a": 2, "b": 3}}, "c2")]),
    resp(None, [call("bash", {"command": "echo hi"}, "c3")]),
    resp("all done"),
]


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=False)


# ---- invariant 1: tools and system prompt fixed for the session ----
def test_tools_and_system_are_byte_identical_across_requests(tmp_path):
    agent, llm = make_agent(tmp_path, LAZY_FLOW)
    assert agent.run("task").status == "done"
    first = llm.payloads[0]
    for p in llm.payloads[1:]:
        assert dumps(p["tools"]) == dumps(first["tools"])
        assert dumps(p["messages"][0]) == dumps(first["messages"][0])
        assert p["tool_choice"] == first["tool_choice"]
    assert [t["function"]["name"] for t in first["tools"]] == ["bash", "load_skill", "call_tool"]


def test_system_prompt_is_deterministic(tmp_path):
    a1, _ = make_agent(tmp_path / "a", [])
    a2, _ = make_agent(tmp_path / "b", [])
    assert a1.system == a2.system and "- demo: demo tools\n- extra: unused skill" in a1.system


# ---- invariant 2: append-only history => every request extends the previous one ----
def test_each_request_starts_with_previous_one(tmp_path):
    agent, llm = make_agent(tmp_path, LAZY_FLOW)
    agent.run("task")
    for prev, cur in zip(llm.payloads, llm.payloads[1:]):
        n = len(prev["messages"])
        assert dumps(cur["messages"][:n]) == dumps(prev["messages"])
        assert len(cur["messages"]) > n


def test_skill_schemas_arrive_as_tool_result(tmp_path):
    agent, llm = make_agent(tmp_path, LAZY_FLOW)
    agent.run("task")
    tool_msg = llm.payloads[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "# Skill: demo" in tool_msg["content"] and '"name": "add"' in tool_msg["content"]
    assert agent.messages[5]["content"] == "5"


# ---- invariant 4: one assistant message per reply ----
def test_multiple_tool_calls_make_one_assistant_message(tmp_path):
    agent, _ = make_agent(tmp_path, [
        resp("two at once", [call("bash", {"command": "echo a"}, "a"), call("bash", {"command": "echo b"}, "b")]),
        resp("ok")])
    agent.run("t")
    roles = [m["role"] for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert agent.messages[2]["content"] == "two at once" and len(agent.messages[2]["tool_calls"]) == 2
    assert [m["tool_call_id"] for m in agent.messages[3:5]] == ["a", "b"]


# ---- invariant 5: no invalid JSON in history ----
def test_invalid_json_arguments(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("bash", None, "x", raw='{"command": "ls')]), resp("ok")])
    res = agent.run("t")
    assert res.status == "done"
    assert agent.messages[2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert "not valid JSON" in agent.messages[3]["content"] and "Nothing was executed" in agent.messages[3]["content"]
    for m in agent.messages:
        for tc in m.get("tool_calls") or []:
            json.loads(tc["function"]["arguments"])


def test_small_fixes_without_the_model(tmp_path):
    agent, _ = make_agent(tmp_path, [
        resp(None, [call("call_tool", None, "a", raw=json.dumps(json.dumps({"name": "add", "arguments": {"a": "5", "b": 1}})))]),
        resp(None, [call("add", {"a": 1, "b": "2"}, "b")]),                        # direct call, no call_tool
        resp(None, [call("call_tool", {"name": "add", "arguments": '{"a": 1, "b": 1}'}, "c")]),  # args as string
        resp("ok")])
    agent.run("t")
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results == ["6", "3", "2"]


def test_schema_error_returns_schema(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("call_tool", {"name": "add", "arguments": {"a": "x"}})]), resp("ok")])
    agent.run("t")
    out = agent.messages[3]["content"]
    assert "invalid arguments for 'add'" in out and "missing required argument 'b'" in out and '"parameters"' in out


def test_unknown_tool_suggests_similar(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("bassh", {"command": "ls"})]),
                                     resp(None, [call("load_skill", {"name": "dem"})]), resp("ok")])
    agent.run("t")
    tools = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert "unknown tool 'bassh'" in tools[0] and "bash" in tools[0]
    assert "skill 'dem' not found" in tools[1] and "demo" in tools[1]


# ---- invariant 6: tool errors don't crash; infra errors never reach the model ----
def test_tool_exception_does_not_crash(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("call_tool", {"name": "boom", "arguments": {}})]), resp("ok")])
    res = agent.run("t")
    assert res.status == "done" and "read-only, nothing changed" in agent.messages[3]["content"]


def test_infra_error_stops_without_touching_context(tmp_path):
    agent, llm = make_agent(tmp_path, [resp(None, [call("bash", {"command": "echo 1"})]), LLMError("HTTP 500: boom")])
    res = agent.run("t")
    assert res.status == "llm_error"
    assert "HTTP 500" not in json.dumps(agent.messages)


def test_auth_error_stops(tmp_path):
    agent, llm = make_agent(tmp_path, [LLMAuthError("401")])
    assert agent.run("t").status == "auth_error" and len(llm.payloads) == 1


# ---- invariant 7: side-effecting tool not retried when outcome unknown ----
def test_side_effect_unknown_outcome_not_retried(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("call_tool", {"name": "apply", "arguments": {"x": "1"}})]), resp("ok")])
    agent.run("t")
    handler_mod = agent.skills.tools["apply"].handler.__globals__
    assert len(handler_mod["CALLS"]) == 1
    out = agent.messages[3]["content"]
    assert "UNKNOWN" in out and "not retried" in out and "Check the current state" in out


# ---- model misbehaviour handled in the loop ----
def test_empty_response_is_not_success(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(""), resp(None), resp("  ")], max_empty_retries=2)
    res = agent.run("t")
    assert res.status == "empty_response"


def test_empty_response_then_recovers(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(""), resp("real answer")])
    res = agent.run("t")
    assert res.status == "done" and res.final == "real answer"


def test_truncated_tool_call_is_not_executed(tmp_path):
    marker = tmp_path / "should_not_exist"
    agent, _ = make_agent(tmp_path, [resp(None, [call("bash", None, "x", raw='{"command": "touch %s"}' % marker)],
                                          finish="length"), resp("ok")])
    agent.run("t")
    assert not marker.exists()
    assert "Nothing was executed" in agent.messages[3]["content"]
    assert not any(m.get("tool_calls") for m in agent.messages)


def test_loop_detection(tmp_path):
    same = [resp(None, [call("bash", {"command": "echo same"})]) for _ in range(10)]
    agent, _ = make_agent(tmp_path, same, loop_hint_after=3, loop_stop_after=5)
    res = agent.run("t")
    assert res.status == "loop_detected"
    assert any("same result 3 times" in (m.get("content") or "") for m in agent.messages)


def test_secret_is_redacted_from_tool_output(tmp_path):
    (tmp_path / "f").write_text("key=sk-verysecret-42")
    agent, _ = make_agent(tmp_path, [resp(None, [call("bash", {"command": "cat f"})]), resp("ok")],
                          secrets=["sk-verysecret-42"])
    agent.run("t")
    assert "sk-verysecret-42" not in json.dumps(agent.messages) and "[REDACTED]" in agent.messages[3]["content"]


def test_usage_is_logged_per_step(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("bash", {"command": "true"})], cached=50), resp("ok")])
    res = agent.run("t")
    rows = [json.loads(l) for l in (res.run_dir / "usage.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["cached_tokens"] == 50 and rows[0]["prompt_tokens"] == 100


# ---- eager mode exposes all tools directly ----
def test_eager_mode_tools(tmp_path):
    agent, llm = make_agent(tmp_path, [resp(None, [call("add", {"a": 1, "b": 1})]), resp("ok")], lazy=False)
    agent.run("t")
    names = [t["function"]["name"] for t in llm.payloads[0]["tools"]]
    assert names == ["bash", "add", "apply", "boom", "hang"]
    assert agent.messages[3]["content"] == "2"


def test_tool_call_without_name_does_not_poison_history(tmp_path):
    agent, _ = make_agent(tmp_path, [resp(None, [call("", None, "x", raw='{"command": "ls"}')]), resp("ok")])
    res = agent.run("t")
    assert res.status == "done"
    assert agent.messages[2]["tool_calls"][0]["function"]["name"] == "unnamed_tool"
    assert "no function name" in agent.messages[3]["content"]


def test_hanging_tool_does_not_freeze_the_loop(tmp_path):
    import time
    agent, _ = make_agent(tmp_path, [resp(None, [call("call_tool", {"name": "hang", "arguments": {}})]), resp("ok")],
                          tool_timeout=0.5)
    t = time.time()
    res = agent.run("t")
    assert res.status == "done" and time.time() - t < 5
    assert "did not finish" in agent.messages[3]["content"] and "not retried" in agent.messages[3]["content"]
