import json
from pathlib import Path

from harness.loop import Agent, AgentConfig
from harness.skills import SkillSet


def call(name, args, cid=None, raw=None):
    return {"id": cid or f"id_{name}", "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args)}}


def resp(content=None, calls=None, finish=None, prompt_tokens=100, completion_tokens=10, cached=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    u = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if cached is not None:
        u["prompt_tokens_details"] = {"cached_tokens": cached}
    return {"choices": [{"message": msg, "finish_reason": finish or ("tool_calls" if calls else "stop")}], "usage": u}


class ScriptedLLM:
    """Returns scripted responses; items may be dicts, exceptions, or callables(payload)."""
    model = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.payloads = []      # serialized at call time (history list is mutated later)

    def complete(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))
        item = self.script.pop(0) if self.script else resp("done")
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(payload)
        return item


def make_skills(root: Path, handlers_py: str = "") -> SkillSet:
    d = root / "skills" / "demo"
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text("---\nname: demo\ndescription: demo tools\n---\nUse add and apply.\n")
    (d / "tools.json").write_text(json.dumps([
        {"name": "add", "description": "add two ints",
         "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                        "required": ["a", "b"], "additionalProperties": False}},
        {"name": "apply", "description": "apply a change", "side_effect": True,
         "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}},
        {"name": "boom", "description": "read-only tool that fails",
         "parameters": {"type": "object", "properties": {}}},
    ]))
    (d / "tools.py").write_text(handlers_py or (
        "CALLS = []\n"
        "def add(args, ctx):\n    return str(args['a'] + args['b'])\n"
        "def apply(args, ctx):\n    CALLS.append(args)\n    raise TimeoutError('backend did not answer')\n"
        "def boom(args, ctx):\n    raise RuntimeError('kaput')\n"))
    e = root / "skills" / "extra"
    e.mkdir(parents=True, exist_ok=True)
    (e / "SKILL.md").write_text("---\nname: extra\ndescription: unused skill\n---\nNothing here.\n")
    (e / "tools.json").write_text(json.dumps([{"name": "hang", "description": "never returns", "side_effect": True,
                                               "parameters": {"type": "object", "properties": {}}}]))
    (e / "tools.py").write_text("def hang(args, ctx):\n    import time\n    time.sleep(30)\n")
    return SkillSet.from_dir(root / "skills")


def make_agent(tmp_path, script, secrets=None, **cfg):
    llm = ScriptedLLM(script)
    skills = make_skills(tmp_path)
    agent = Agent(llm, skills, AgentConfig(**cfg), workdir=tmp_path, run_dir=tmp_path / "run", secrets=secrets)
    return agent, llm
