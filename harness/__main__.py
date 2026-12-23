"""python -m harness "task"  (env: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)"""
import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from .env import load_dotenv
from .llm import LLMClient
from .loop import Agent, AgentConfig
from .skills import SkillSet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="harness")
    ap.add_argument("task", nargs="+")
    ap.add_argument("--skills", default=str(Path(__file__).resolve().parent.parent / "skills"))
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--window", type=int, default=int(os.environ.get("LLM_WINDOW", 32000)))
    ap.add_argument("--eager", action="store_true", help="expose all skill tools at once")
    ap.add_argument("--no-compaction", action="store_true")
    ap.add_argument("--max-steps", type=int, default=300)
    a = ap.parse_args(argv)
    load_dotenv()
    missing = [k for k in ("LLM_BASE_URL", "LLM_MODEL") if not os.environ.get(k)]
    if missing:
        print(f"missing env: {', '.join(missing)}", file=sys.stderr)
        return 2
    key = os.environ.get("LLM_API_KEY", "")
    host = urlparse(os.environ["LLM_BASE_URL"]).hostname or ""
    if key and os.environ["LLM_BASE_URL"].startswith("http://") and host not in ("localhost", "127.0.0.1", "::1"):
        print(f"warning: LLM_API_KEY is sent over plain HTTP to {host}", file=sys.stderr)
    llm = LLMClient(os.environ["LLM_BASE_URL"], key, os.environ["LLM_MODEL"])
    cfg = AgentConfig(lazy=not a.eager, compaction=not a.no_compaction, window=a.window, max_steps=a.max_steps)
    run_dir = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    agent = Agent(llm, SkillSet.from_dir(Path(a.skills)), cfg, workdir=Path(a.workdir), run_dir=run_dir,
                  secrets=[key])
    res = agent.run(" ".join(a.task))
    print(res.final or f"[{res.status}] {res.error}")
    print(f"\nstatus={res.status} steps={res.steps} compactions={res.compactions} log={run_dir}", file=sys.stderr)
    return 0 if res.status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
