"""Benchmark: python -m bench.run --mock | --real [--runs N] [--variants a,b]

Every request of every variant goes through the same metering transport, so the numbers are
comparable. Results: results/<mock|real>/runs.jsonl (one line per run) and summary.{json,md}.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import secrets
import time
from pathlib import Path

import requests

from harness.env import load_dotenv
from harness.llm import HTTPResult, LLMClient, requests_transport, serialize
from harness.loop import Agent, AgentConfig
from harness.skills import SkillSet

from .env import IncidentEnv
from .mock import MockServer

ROOT = Path(__file__).resolve().parent.parent
WINDOW = 32_000
MAX_STEPS = 160

TASK = """\
You are on call. Process incidents one by one until there are none left.
1. First open the runbook intro (runbook_open). It is shown in full only once: it contains the closing phrase for the final report.
2. Take an incident with incident_next.
3. Find the FIRST error code in that incident's log (log_search, or grep with bash).
4. Look up the fix for that code (runbook_lookup) and apply it to the config (config_set).
5. Close the incident with incident_close(incident_id, error_code); you get a receipt.
The next incident is available only after the current one is closed. When incident_next says there are no
more incidents, reply with the final handover report: every incident id with its receipt, and the closing
phrase from the runbook intro, verbatim."""

VARIANTS = {
    "original": dict(),                                   # baseline/agent_original.py, all tools at once
    "lazy": dict(lazy=True, compaction=False),
    "compact": dict(lazy=False, compaction=True),
    "full": dict(lazy=True, compaction=True),
    "sliding": dict(lazy=True, compaction=False, context="sliding"),
}


class Meter:
    """Transport wrapper: records usage of every request, whatever the client."""

    def __init__(self, inner, window: int | None = None):
        self.inner = inner
        self.window = window   # real mode: emulate the same window for every variant
        self.rows = []
        self.last_message = None

    def __call__(self, url, data, headers, timeout):
        t0 = time.time()
        if self.window:
            p = json.loads(data)
            est = len(json.dumps(p.get("tools", [])) + json.dumps(p["messages"], ensure_ascii=False)) // 4
            if est + int(p.get("max_tokens") or 0) > self.window:
                self.rows.append({"status": 400, "latency_s": 0, "request_bytes": len(data), "emulated_overflow": est})
                return HTTPResult(400, json.dumps({"error": {"message":
                    f"emulated: maximum context length is {self.window} tokens (estimated prompt {est})"}}))
        res = self.inner(url, data, headers, timeout)
        row = {"status": res.status, "latency_s": round(time.time() - t0, 3), "request_bytes": len(data)}
        if res.status == 200:
            try:
                body = json.loads(res.body)
                u = body.get("usage") or {}
                row.update(prompt=u.get("prompt_tokens") or 0, completion=u.get("completion_tokens") or 0,
                           cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"))
                self.last_message = body["choices"][0]["message"]
            except (ValueError, KeyError, IndexError):
                pass
        self.rows.append(row)
        return res

    def summary(self) -> dict:
        ok = [r for r in self.rows if r["status"] == 200 and "prompt" in r]
        prompt = sum(r["prompt"] for r in ok)
        cached_known = any(r["cached"] is not None for r in ok)
        cached = sum(r["cached"] or 0 for r in ok)
        return {"requests": len(ok), "http_errors": len(self.rows) - len(ok),
                "prompt_tokens": prompt, "cached_tokens": cached if cached_known else None,
                "cache_ratio": round(cached / prompt, 3) if cached_known and prompt else None,
                "uncached_prompt_tokens": prompt - cached if cached_known else None,
                "completion_tokens": sum(r["completion"] for r in ok),
                "max_context": max((r["prompt"] for r in ok), default=0)}


# ---------- runners ----------
def run_harness(variant: str, transport, model: str, key: str, workdir: Path, run_dir: Path, env: IncidentEnv,
                max_steps: int, window: int = WINDOW) -> tuple[str, str, int]:
    cfg = AgentConfig(window=window, max_steps=max_steps, **VARIANTS[variant])
    llm = LLMClient("http://bench/v1" if model == "mock" else os.environ["LLM_BASE_URL"], key, model,
                    transport=transport, sleep=(lambda s: None) if model == "mock" else time.sleep)
    agent = Agent(llm, SkillSet.from_dir(ROOT / "skills"), cfg, workdir=workdir, run_dir=run_dir, ctx=env,
                  secrets=[key])
    res = agent.run(TASK)
    return res.status, res.final, res.compactions


def run_original(transport, model: str, key: str, workdir: Path, run_dir: Path, env: IncidentEnv,
                 max_steps: int) -> tuple[str, str, int]:
    """Runs baseline/agent_original.py unmodified; only its module globals are configured."""
    import baseline.agent_original as orig
    skills = SkillSet.from_dir(ROOT / "skills")

    class _Resp:
        def __init__(self, r: HTTPResult):
            self.status_code, self.text = r.status, r.body

        def json(self):
            return json.loads(self.text)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"{self.status_code} {self.text[:200]}")

    class _Requests:  # what the original calls as requests.post(url, json=..., headers=...)
        @staticmethod
        def post(url, json=None, headers=None, timeout=None):
            if model.startswith("claude-"):   # Claude 4.7+ rejects temperature < 1 (HTTP 400)
                json = {k: v for k, v in json.items() if k != "temperature"}
            return _Resp(transport(url, serialize(json), headers, timeout or (10, 600)))

    def call_tool(name, arguments):  # original-style dispatch over all tools, no validation
        if name == "bash":
            return orig.run_bash(**arguments)
        t = skills.tools.get(name)
        if not t or not t.handler:
            return f"Error: unknown tool '{name}'"
        try:
            return t.handler(arguments, env)
        except Exception as e:
            return f"Error calling {name}: {e}"

    saved = {k: getattr(orig, k) for k in ("requests", "call_tool", "LLM_TOOLS", "SYSTEM_PROMPT", "MAX_TURNS",
                                           "LLM_BASE_URL", "LLM_MODEL", "LLM_HEADERS")}
    orig.requests = _Requests
    orig.call_tool = call_tool
    orig.LLM_TOOLS = skills.tool_specs(lazy=False)
    orig.SYSTEM_PROMPT = saved["SYSTEM_PROMPT"] + "\n\nSkills and their tools:\n\n" + skills.eager_docs()
    orig.MAX_TURNS = max_steps
    orig.LLM_MODEL = model
    orig.LLM_BASE_URL = "http://bench/v1" if model == "mock" else os.environ["LLM_BASE_URL"].rstrip("/")
    orig.LLM_HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    cwd, out = os.getcwd(), io.StringIO()
    status = "done"
    # The baseline's bash inherits os.environ (a documented defect). Do not hand it the real
    # credential or the real HOME: the bug is measured, the user's secrets are not exposed.
    saved_env = {k: os.environ.get(k) for k in ("LLM_API_KEY", "HOME", "XDG_CONFIG_HOME")}
    os.environ.pop("LLM_API_KEY", None)
    os.environ["HOME"] = str(run_dir / "home")
    os.environ["XDG_CONFIG_HOME"] = str(run_dir / "home" / ".config")
    (run_dir / "home").mkdir(exist_ok=True)
    try:
        os.chdir(workdir)
        with contextlib.redirect_stdout(out):
            orig.agent_loop(TASK)
        if "Max turns" in out.getvalue():
            status = "max_steps"
    except Exception as e:
        status = f"crash:{type(e).__name__}"
        out.write(f"\nCRASH {e!r}\n")
    finally:
        os.chdir(cwd)
        for k, v in saved.items():
            setattr(orig, k, v)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    (run_dir / "stdout.txt").write_text(out.getvalue()[-200_000:])
    return status, "", 0


def one_run(variant: str, mode: str, i: int, out_dir: Path, max_steps: int, window: int = WINDOW) -> dict:
    # The agent works outside the repository (its bash must not reach bench/ and the scoring code);
    # logs are copied into results/ afterwards.
    keep_dir = out_dir / "runs" / f"{variant}-{i}"
    shutil.rmtree(keep_dir, ignore_errors=True)
    # Fixed-length path (identical on macOS and Linux): the path appears in the context, so mock
    # token counts stay reproducible byte for byte across machines.
    run_dir = Path("/tmp") / "lah-bench" / secrets.token_hex(4) / f"{variant}-{i}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    workdir = run_dir / "work"
    workdir.mkdir(parents=True)
    env = IncidentEnv(workdir, seed=i)
    if mode == "mock":
        meter, model, key = Meter(MockServer(window)), "mock", ""
    else:
        meter = Meter(requests_transport, window=window)
        model, key = os.environ["LLM_MODEL"], os.environ.get("LLM_API_KEY", "")
    t0 = time.time()
    if variant == "original":
        status, final, compactions = run_original(meter, model, key, workdir, run_dir, env, max_steps)
        if status == "done" and meter.last_message:
            final = meter.last_message.get("content") or ""
    else:
        status, final, compactions = run_harness(variant, meter, model, key, workdir, run_dir, env, max_steps, window)
    score = env.score(final)
    row = {"variant": variant, "mode": mode, "run": i, "window": window, "status": status, **score, "compactions": compactions,
           **meter.summary(), "wall_s": round(time.time() - t0, 1), "model": model}
    (run_dir / "meter.jsonl").write_text("\n".join(json.dumps(r) for r in meter.rows) + "\n")
    shutil.copytree(run_dir, keep_dir, ignore=shutil.ignore_patterns("work"))
    shutil.rmtree(run_dir.parent, ignore_errors=True)
    return row


def aggregate(rows: list[dict]) -> list[dict]:
    out = []
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        n = len(rs)
        avg = lambda k: round(sum(r[k] for r in rs) / n) if all(r[k] is not None for r in rs) else None
        prompt, cached = sum(r["prompt_tokens"] for r in rs), sum(r["cached_tokens"] or 0 for r in rs)
        out.append({"variant": v, "runs": n, "success": f"{sum(r['success'] for r in rs)}/{n}",
                    "closed_avg": round(sum(r["closed"] for r in rs) / n, 1),
                    "statuses": sorted({r["status"] for r in rs}),
                    "steps_avg": avg("requests"), "prompt_tokens_avg": avg("prompt_tokens"),
                    "cache_ratio": round(cached / prompt, 3) if prompt and rs[0]["cached_tokens"] is not None else None,
                    "uncached_avg": avg("uncached_prompt_tokens"), "completion_avg": avg("completion_tokens"),
                    "max_context_max": max(r["max_context"] for r in rs),
                    "compactions_avg": round(sum(r["compactions"] for r in rs) / n, 1)})
    return out


def to_markdown(agg: list[dict], mode: str, window: int = WINDOW) -> str:
    label = "MOCK model (mechanics only, not real success)" if mode == "mock" else "REAL model"
    cols = ["variant", "runs", "success", "closed_avg", "statuses", "steps_avg", "prompt_tokens_avg", "cache_ratio",
            "uncached_avg", "completion_avg", "max_context_max", "compactions_avg"]
    lines = [f"Results: {label}, window {window} tokens", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for a in agg:
        lines.append("| " + " | ".join(", ".join(a[c]) if isinstance(a[c], list) else ("—" if a[c] is None else str(a[c]))
                                       for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bench.run")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mock", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=None, help="runs per variant (default: 1 mock, 3 real)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--window", type=int, default=WINDOW, help=f"context window in tokens (default {WINDOW})")
    a = ap.parse_args(argv)
    mode = "mock" if a.mock else "real"
    if mode == "real":
        load_dotenv(ROOT / ".env")
        if not os.environ.get("LLM_BASE_URL") or not os.environ.get("LLM_MODEL"):
            print("set LLM_BASE_URL, LLM_MODEL (and LLM_API_KEY) in the environment or .env", file=sys.stderr)
            return 2
    runs = a.runs or (1 if mode == "mock" else 3)
    out_dir = ROOT / "results" / (mode if a.window == WINDOW else f"{mode}-w{a.window}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "mock" and (out_dir / "runs.jsonl").exists():
        (out_dir / "runs.jsonl").unlink()     # mock is deterministic: keep only the latest
    rows = []
    for v in a.variants.split(","):
        for i in range(runs):
            row = one_run(v, mode, i, out_dir, a.max_steps, a.window)
            rows.append(row)
            print(json.dumps(row), flush=True)
    with (out_dir / "runs.jsonl").open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    all_rows = [json.loads(l) for l in (out_dir / "runs.jsonl").read_text().splitlines() if l.strip()]
    agg = aggregate(all_rows)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=1) + "\n")
    (out_dir / "summary.md").write_text(to_markdown(agg, mode, a.window))
    print(to_markdown(agg, mode, a.window))
    return 0


if __name__ == "__main__":
    sys.exit(main())
