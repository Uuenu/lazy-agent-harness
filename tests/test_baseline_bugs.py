"""Reproduces the defects of baseline/agent_original.py listed in docs/DESIGN.md.
The baseline file is not modified; only its `requests` reference is swapped for a fake."""
import json
import os

import pytest
import requests

import baseline.agent_original as orig

from .helpers import call, resp


class FakeRequests:
    def __init__(self, script):
        self.script, self.payloads, self.kwargs = list(script), [], []

    def post(self, url, json=None, headers=None, **kw):
        self.payloads.append(__import__("json").loads(__import__("json").dumps(json)))
        self.kwargs.append(kw)
        item = self.script.pop(0)
        return _Resp(*item) if isinstance(item, tuple) else _Resp(200, item)


class _Resp:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


@pytest.fixture
def fake(monkeypatch, capsys):
    def make(script):
        f = FakeRequests(script)
        monkeypatch.setattr(orig, "requests", f)
        return f
    return make


def test_multiple_tool_calls_split_into_several_assistant_messages(fake):
    f = fake([resp("thinking", [call("bash", {"command": "true"}, "a"), call("bash", {"command": "true"}, "b")]),
              resp("done")])
    orig.agent_loop("t")
    msgs = f.payloads[1]["messages"]
    assistants = [m for m in msgs if m["role"] == "assistant"]
    assert len(assistants) == 2 and all(m["content"] == "thinking" for m in assistants)


def test_invalid_json_arguments_crash(fake):
    fake([resp(None, [call("bash", None, "a", raw='{"command": "ls')])])
    with pytest.raises(json.JSONDecodeError):
        orig.agent_loop("t")


def test_http_429_crashes_without_retry(fake):
    f = fake([(429, {"error": "rate"}), resp("ok")])
    with pytest.raises(requests.HTTPError):
        orig.agent_loop("t")
    assert len(f.payloads) == 1


def test_context_overflow_400_crashes(fake):
    fake([(400, {"error": "maximum context length"})])
    with pytest.raises(requests.HTTPError):
        orig.agent_loop("t")


def test_no_timeout_on_post(fake):
    f = fake([resp("ok")])
    orig.agent_loop("t")
    assert "timeout" not in f.kwargs[0]


def test_empty_answer_counts_as_success(fake, capsys):
    fake([resp("")])
    orig.agent_loop("t")
    assert "Agent finished" in capsys.readouterr().out


def test_truncated_reply_is_accepted(fake, capsys):
    fake([resp("half of the ans", finish="length")])
    orig.agent_loop("t")
    assert "Agent finished" in capsys.readouterr().out


def test_unbounded_tool_output():
    out = orig.run_bash("seq 1 400000")
    assert len(out) > 2_000_000


def test_llm_key_visible_from_bash(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-leak-me")
    assert "sk-leak-me" in orig.run_bash("echo $LLM_API_KEY")


def test_runs_sh_not_bash():
    assert "/bin/sh" in orig.run_bash("echo $0")


def test_baseline_file_is_untouched():
    """AGENTS.md: the original is the "before" reference point and must not change."""
    import hashlib
    from pathlib import Path
    data = (Path(orig.__file__)).read_bytes()
    assert hashlib.sha256(data).hexdigest() == "781193f35da448999081d32af813d574f9929590ae4235630fddd767e9966b8d"
