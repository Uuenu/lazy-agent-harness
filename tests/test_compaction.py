import json

from harness.compaction import SUMMARY_MARKER, digest, split_tail
from harness.llm import LLMContextOverflow

from .helpers import call, make_agent, resp


def sized(payload, r):
    r["usage"]["prompt_tokens"] = len(json.dumps(payload)) // 4
    return r


def responder(n_steps, summary="SUMMARY: fact=42", summary_calls=False):
    """Many bash steps with big outputs; answers the compaction request with `summary`."""
    state = {"i": 0, "summary_payloads": []}

    def fn(payload):
        last = payload["messages"][-1]
        if last["role"] == "user" and str(last["content"]).startswith(SUMMARY_MARKER):
            state["summary_payloads"].append(payload)
            if summary_calls:
                return sized(payload, resp(None, [call("bash", {"command": "ls"})]))
            return sized(payload, resp(summary))
        state["i"] += 1
        if state["i"] == 1:
            return sized(payload, resp(None, [call("load_skill", {"name": "demo"}, "L")]))
        if state["i"] > n_steps:
            return sized(payload, resp("finished"))
        return sized(payload, resp(f"step {state['i']}", [call("bash", {"command": f"seq {state['i']} 600"}, f"c{state['i']}")]))
    return fn, state


def run(tmp_path, n=30, window=6000, **kw):
    fn, state = responder(n, **kw)
    agent, llm = make_agent(tmp_path, [fn] * 200, window=window, tool_output_limit=1500)
    res = agent.run("ORIGINAL TASK TEXT")
    return agent, llm, res, state


# ---- invariant 3 ----
def test_compaction_keeps_system_and_task_and_pairs(tmp_path):
    agent, llm, res, state = run(tmp_path)
    assert res.status == "done" and res.compactions >= 1
    sys0 = llm.payloads[0]["messages"][0]
    for p in llm.payloads:
        msgs = p["messages"]
        assert msgs[0] == sys0
        assert msgs[1]["role"] == "user" and msgs[1]["content"].startswith("ORIGINAL TASK TEXT")
        open_ids = set()
        for m in msgs[2:]:
            if m["role"] == "assistant":
                open_ids = {tc["id"] for tc in m.get("tool_calls") or []}
            elif m["role"] == "tool":
                assert m["tool_call_id"] in open_ids, "tool result without its assistant(tool_calls)"


def test_compaction_is_rare_and_large(tmp_path):
    agent, llm, res, state = run(tmp_path, n=40)
    steps = [p for p in llm.payloads if not str(p["messages"][-1]["content"]).startswith(SUMMARY_MARKER)]
    sizes = [len(json.dumps(p)) // 4 for p in steps]
    assert max(sizes) <= 6000
    # between compactions each request extends the previous one (no per-step trimming)
    breaks = sum(1 for a, b in zip(steps, steps[1:])
                 if json.dumps(b["messages"][:len(a["messages"])]) != json.dumps(a["messages"]))
    assert breaks == res.compactions
    assert res.compactions <= 40 // 6


def test_summary_request_shares_the_prefix(tmp_path):
    agent, llm, res, state = run(tmp_path)
    sp = state["summary_payloads"][0]
    idx = llm.payloads.index(sp)
    prev = llm.payloads[idx - 1]
    assert sp["tools"] == prev["tools"] and sp["tool_choice"] == prev["tool_choice"]
    # same history (+ the reply and tool results that followed) + exactly one message at the end
    assert sp["messages"][:len(prev["messages"])] == prev["messages"]
    assert sp["messages"][-1]["content"].startswith(SUMMARY_MARKER)


def test_summary_goes_into_task_message_with_history_path(tmp_path):
    agent, llm, res, state = run(tmp_path)
    task_msg = agent.messages[1]["content"]
    assert "SUMMARY: fact=42" in task_msg and "history-before-compaction-" in task_msg
    path = task_msg.split("[Full history before this compaction: ")[1].split(" ")[0]
    lines = open(path).read().splitlines()
    assert json.loads(lines[1])["content"].startswith("ORIGINAL TASK TEXT")
    assert agent.messages[2]["role"] == "assistant"          # roles still alternate


def test_recent_skill_is_reproduced_verbatim(tmp_path):
    agent, llm, res, state = run(tmp_path)
    assert "# Skill: demo" in agent.messages[1]["content"]


def test_fallback_digest_when_summary_fails(tmp_path):
    agent, llm, res, state = run(tmp_path, summary_calls=True)
    assert res.compactions >= 1
    assert "Automatic digest" in agent.messages[1]["content"] and "seq " in agent.messages[1]["content"]


def test_overflow_triggers_compaction_and_one_retry(tmp_path):
    fn, state = responder(3)
    script = [fn, fn, LLMContextOverflow("400 maximum context length"), fn, fn, fn, fn]
    agent, llm = make_agent(tmp_path, script, window=100000)
    res = agent.run("T")
    assert res.status == "done" and res.compactions == 1


def test_overflow_without_compaction_stops_cleanly(tmp_path):
    agent, llm = make_agent(tmp_path, [LLMContextOverflow("400 too long")], compaction=False)
    assert agent.run("T").status == "context_overflow"


def test_split_tail_never_starts_with_tool():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(10):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"a{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
            {"id": f"b{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
        msgs += [{"role": "tool", "tool_call_id": f"a{i}", "content": "x" * 400},
                 {"role": "tool", "tool_call_id": f"b{i}", "content": "y" * 400}]
    for budget in (1, 50, 300, 1000, 10**6):
        cut = split_tail(msgs, budget)
        assert msgs[cut]["role"] == "assistant"


def test_digest_is_deterministic():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"make"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "Exit code: 2\nerror: x"}]
    assert digest(msgs) == digest(msgs) and "Exit code: 2" in digest(msgs)


def test_sliding_window_breaks_prefix(tmp_path):
    fn, _ = responder(30)
    agent, llm = make_agent(tmp_path, [fn] * 100, window=6000, tool_output_limit=1500,
                            compaction=False, context="sliding")
    agent.run("T")
    breaks = sum(1 for a, b in zip(llm.payloads, llm.payloads[1:])
                 if b["messages"][:len(a["messages"])] != a["messages"])
    assert breaks > 10


def test_large_summary_does_not_cause_compaction_on_every_step(tmp_path):
    fn, state = responder(40, summary="S" * 20000)          # ~5k-token summary in an 8k window
    agent, llm = make_agent(tmp_path, [fn] * 400, window=8000, tool_output_limit=3000)
    res = agent.run("T")
    assert res.status == "done"
    steps = [json.loads(l)["step"] for l in (res.run_dir / "events.jsonl").read_text().splitlines()
             if json.loads(l)["event"] == "compaction"]
    assert len(steps) >= 2 and min(b - a for a, b in zip(steps, steps[1:])) >= 3, steps   # was: every step
    assert "[summary truncated to fit the window" in agent.messages[1]["content"]


def test_compaction_result_is_below_target(tmp_path):
    agent, llm, res, state = run(tmp_path, n=40)
    rows = [json.loads(l) for l in (res.run_dir / "events.jsonl").read_text().splitlines()]
    for r in rows:
        if r["event"] == "compaction":
            overhead = len(json.dumps(llm.payloads[0]["tools"])) // 4
            assert r["after_est"] + overhead <= 0.375 * 6000 + 1


def test_truncated_summary_is_flagged_and_backed_by_digest(tmp_path):
    def fn(payload):
        last = payload["messages"][-1]
        if last["role"] == "user" and str(last["content"]).startswith(SUMMARY_MARKER):
            return sized(payload, resp("half a summ", finish="length"))
        return base(payload)
    base, _ = responder(30)
    agent, llm = make_agent(tmp_path, [fn] * 200, window=6000, tool_output_limit=1500)
    res = agent.run("T")
    assert res.compactions >= 1
    task_msg = agent.messages[1]["content"]
    assert "half a summ" in task_msg and "cut off by max_tokens" in task_msg and "Automatic digest" in task_msg
