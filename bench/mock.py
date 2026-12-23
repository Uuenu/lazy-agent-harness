"""Mock OpenAI-compatible server for the benchmark, at the transport level.

It decides only from the context it is sent (no hidden memory), so it tests the harness's
mechanics: whether facts survive compaction, whether tools are reachable, whether the prefix
stays cacheable. It says nothing about summary quality or real success rates.

Server emulation:
  * prompt tokens = chars/4 of the serialized tools+messages;
  * prefix cache by 64-token blocks with chained hashes (as in vLLM's automatic prefix caching);
  * HTTP 400 "maximum context length" when prompt + max_tokens exceeds the window.
"""
from __future__ import annotations

import hashlib
import json
import re

from harness.compaction import SUMMARY_MARKER
from harness.llm import HTTPResult

BLOCK_CHARS = 256  # 64 tokens


def _tool_skill() -> dict:
    return {"incident_next": "incidents", "incident_close": "incidents", "log_search": "logs",
            "runbook_open": "runbook", "runbook_lookup": "runbook", "config_get": "config", "config_set": "config"}


class MockServer:
    def __init__(self, window: int):
        self.window = window
        self.blocks: set[bytes] = set()
        self.n = 0

    # ---- server emulation ----
    def _prompt_text(self, payload: dict) -> str:
        return json.dumps(payload.get("tools", []), ensure_ascii=False) + json.dumps(payload["messages"], ensure_ascii=False)

    def _cache(self, text: str) -> int:
        h, cached, hit = b"", 0, True
        full = len(text) // BLOCK_CHARS
        new = []
        for k in range(full):
            h = hashlib.sha1(h + text[k * BLOCK_CHARS:(k + 1) * BLOCK_CHARS].encode()).digest()
            if hit and h in self.blocks:
                cached += 1
            else:
                hit = False
            new.append(h)
        self.blocks.update(new)
        return cached * BLOCK_CHARS // 4

    def __call__(self, url: str, data: bytes, headers: dict, timeout) -> HTTPResult:
        payload = json.loads(data)
        text = self._prompt_text(payload)
        prompt_tokens = len(text) // 4
        if prompt_tokens + int(payload.get("max_tokens") or 0) > self.window:
            return HTTPResult(400, json.dumps({"error": {"message":
                f"This model's maximum context length is {self.window} tokens. However, you requested "
                f"{prompt_tokens + int(payload.get('max_tokens') or 0)} tokens."}}))
        cached = self._cache(text)
        self.n += 1
        msg = Policy(payload).decide(self.n)
        completion = len(json.dumps(msg)) // 4
        body = {"id": f"mock-{self.n}", "object": "chat.completion", "model": payload.get("model", "mock"),
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                          "total_tokens": prompt_tokens + completion,
                          "prompt_tokens_details": {"cached_tokens": cached}}}
        return HTTPResult(200, json.dumps(body))


class Policy:
    """Scripted on-call agent. Reads state from the context text only."""

    def __init__(self, payload: dict):
        self.payload = payload
        names = {t["function"]["name"] for t in payload.get("tools", [])}
        self.lazy = "load_skill" in names
        parts = []
        for m in payload["messages"]:
            if m.get("content"):
                parts.append(str(m["content"]))
            for tc in m.get("tool_calls") or []:
                parts.append(tc["function"]["arguments"])
        self.text = "\n".join(parts)
        self.last = payload["messages"][-1]

    def _call(self, n: int, name: str, args: dict, k: int = 0) -> dict:
        cid = f"call_{n}_{k}"
        skill = _tool_skill().get(name)
        if self.lazy and skill:
            return {"id": cid, "type": "function", "function": {
                "name": "call_tool", "arguments": json.dumps({"name": name, "arguments": args})}}
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def _need_load(self, name: str) -> str | None:
        skill = _tool_skill().get(name)
        if self.lazy and skill and f"# Skill: {skill}" not in self.text:
            return skill
        return None

    def facts(self) -> dict:
        t = self.text
        f = {"phrase": None, "receipts": {}, "incidents": [], "codes": {}, "fixes": {}, "applied": set(),
             "done": "NO MORE INCIDENTS" in t, "runbook_seen": "RUNBOOK INTRO" in t}
        m = re.search(r'CLOSING PHRASE: \\?"([a-z0-9-]+)', t)
        f["phrase"] = m.group(1) if m else None
        for i, r in re.findall(r"RECEIPT (INC-\d+) (R-[0-9a-f]{6})", t):
            f["receipts"][i] = r
        for i, svc, log in re.findall(r"INCIDENT (INC-\d+) service=(\S+) log=(\S+)", t):
            if (i, log) not in f["incidents"]:
                f["incidents"].append((i, log))
        for log, body in re.findall(r"LOG (\S+) matches=\d+\n((?:L\d{4}.*\n?)+)", t):
            m = re.search(r"code=(E\d{4})", body)
            if m:
                f["codes"].setdefault(log, m.group(1))
        for log, code in re.findall(r"FIRST_ERROR log=(\S+) code=(E\d{4})", t):
            f["codes"].setdefault(log, code)
        for code, key, val in re.findall(r"RUNBOOK (E\d{4}) FIX: set (\S+)=(\S+)", t):
            f["fixes"][code] = (key, val)
        for key, val in re.findall(r"CONFIG OK (\S+)=(\S+)", t):
            f["applied"].add((key, val))
        return f

    def summary(self, f: dict) -> str:
        lines = ["Progress summary (facts verbatim):"]
        if f["phrase"]:
            lines.append(f'CLOSING PHRASE: "{f["phrase"]}"')
        if f["runbook_seen"]:
            lines.append("RUNBOOK INTRO was read.")
        for i, r in sorted(f["receipts"].items()):
            lines.append(f"RECEIPT {i} {r}")
        open_inc = [(i, log) for i, log in f["incidents"] if i not in f["receipts"]]
        for i, log in open_inc:
            lines.append(f"INCIDENT {i} service=? log={log} is open")
            if log in f["codes"]:
                code = f["codes"][log]
                lines.append(f"FIRST_ERROR log={log} code={code}")
                if code in f["fixes"]:
                    k, v = f["fixes"][code]
                    lines.append(f"RUNBOOK {code} FIX: set {k}={v}")
                    if (k, v) in f["applied"]:
                        lines.append(f"CONFIG OK {k}={v}")
        lines.append("Next: continue with the open incident, or take the next one.")
        return "\n".join(lines)

    def decide(self, n: int) -> dict:
        if self.last["role"] == "user" and str(self.last.get("content", "")).startswith(SUMMARY_MARKER):
            return {"role": "assistant", "content": self.summary(self.facts())}
        f = self.facts()

        def act(name, args, say):
            skill = self._need_load(name)
            if skill:
                return {"role": "assistant", "content": f"Loading skill {skill}.", "tool_calls": [
                    {"id": f"call_{n}_0", "type": "function",
                     "function": {"name": "load_skill", "arguments": json.dumps({"name": skill})}}]}
            return {"role": "assistant", "content": say, "tool_calls": [self._call(n, name, args)]}

        if not f["runbook_seen"] and not f["phrase"]:
            return act("runbook_open", {}, "Reading the runbook first.")
        if f["done"]:
            if not f["phrase"]:
                hist = re.findall(r"\[Full history before this compaction: (\S+)", self.text)
                if hist and "grep -ho 'CLOSING PHRASE" not in self.text:
                    cmd = f"grep -ho 'CLOSING PHRASE: ..[a-z0-9-]*' {' '.join(hist)} | head -1"
                    return {"role": "assistant", "content": "The closing phrase is not in context; searching history.",
                            "tool_calls": [{"id": f"call_{n}_0", "type": "function", "function": {
                                "name": "bash", "arguments": json.dumps({"command": cmd})}}]}
            report = ["Handover report:"] + [f"- {i}: {r}" for i, r in sorted(f["receipts"].items())]
            report.append(f["phrase"] or "(closing phrase unknown)")
            return {"role": "assistant", "content": "\n".join(report)}
        open_inc = [(i, log) for i, log in f["incidents"] if i not in f["receipts"]]
        if not open_inc:
            return act("incident_next", {}, "Taking the next incident.")
        inc, log = open_inc[-1]
        code = f["codes"].get(log)
        if not code:
            return act("log_search", {"file": log, "pattern": "ERROR"}, f"Searching {log} for errors.")
        fix = f["fixes"].get(code)
        if not fix:
            return act("runbook_lookup", {"error_code": code}, f"First error is {code}; looking it up.")
        key, val = fix
        if (key, val) not in f["applied"]:
            for name in ("config_set", "incident_close"):
                skill = self._need_load(name)
                if skill:
                    return act(name, {}, "")
            return {"role": "assistant", "content": f"Applying {key}={val} and closing {inc}.", "tool_calls": [
                self._call(n, "config_set", {"key": key, "value": val}, 0),
                self._call(n, "incident_close", {"incident_id": inc, "error_code": code}, 1)]}
        return act("incident_close", {"incident_id": inc, "error_code": code}, f"Closing {inc}.")
