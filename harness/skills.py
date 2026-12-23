"""Skills: skills/<name>/SKILL.md (+ tools.json, + tools.py with handlers).

Lazy mode keeps the `tools` array constant (bash, load_skill, call_tool); a
skill's text and schemas arrive as a *tool result* at the tail of history,
so the cached prefix (tools -> system -> earlier messages) is never touched.
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

BASH_SPEC = {"type": "function", "function": {
    "name": "bash",
    "description": "Run a bash command in the working directory. Returns exit code, stdout and stderr. "
                   "Long output is truncated; the full text is saved to a file whose path is given.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "The bash command to execute."}},
        "required": ["command"]}}}

LOAD_SKILL_SPEC = {"type": "function", "function": {
    "name": "load_skill",
    "description": "Load a skill by name from the catalog in the system prompt. Returns its instructions "
                   "and the JSON schemas of its tools. Call those tools with call_tool.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "Skill name from the catalog."}},
        "required": ["name"]}}}

CALL_TOOL_SPEC = {"type": "function", "function": {
    "name": "call_tool",
    "description": "Call a tool of a loaded skill. `arguments` must match that tool's schema.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "Tool name, as listed by load_skill."},
        "arguments": {"type": "object", "description": "Arguments for the tool."}},
        "required": ["name", "arguments"]}}}


@dataclass
class SkillTool:
    name: str
    skill: str
    description: str
    parameters: dict
    side_effect: bool
    handler: Callable[[dict, Any], str] | None

    def openai_spec(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}

    def schema_text(self) -> str:
        d = {"name": self.name, "description": self.description, "parameters": self.parameters}
        if self.side_effect:
            d["side_effect"] = True
        return json.dumps(d, ensure_ascii=False, sort_keys=True)


@dataclass
class Skill:
    name: str
    description: str
    body: str
    tools: list[SkillTool] = field(default_factory=list)

    def load_text(self) -> str:
        lines = [f"# Skill: {self.name}", self.body.strip(), ""]
        if self.tools:
            lines.append("Tools of this skill (call them via call_tool):")
            lines += [t.schema_text() for t in self.tools]
        return "\n".join(lines)


def _parse_skill_md(text: str, fallback_name: str) -> tuple[str, str, str]:
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    meta, body = {}, text
    if m:
        body = m.group(2)
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta.get("name", fallback_name), meta.get("description", "").replace("\n", " "), body


def _load_handlers(path: Path, skill: str) -> dict:
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location(f"_skill_{skill}_tools", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: v for k, v in vars(mod).items() if callable(v) and not k.startswith("_")}


class SkillSet:
    def __init__(self, skills: list[Skill]):
        self.skills = {s.name: s for s in sorted(skills, key=lambda s: s.name)}
        self.tools: dict[str, SkillTool] = {}
        for s in self.skills.values():
            for t in s.tools:
                self.tools[t.name] = t

    @classmethod
    def from_dir(cls, root: Path) -> "SkillSet":
        skills = []
        if root.exists():
            for d in sorted(p for p in root.iterdir() if (p / "SKILL.md").exists()):
                name, desc, body = _parse_skill_md((d / "SKILL.md").read_text(encoding="utf-8"), d.name)
                handlers = _load_handlers(d / "tools.py", name)
                specs = json.loads((d / "tools.json").read_text(encoding="utf-8")) if (d / "tools.json").exists() else []
                tools = [SkillTool(t["name"], name, t.get("description", ""), t.get("parameters", {"type": "object", "properties": {}}),
                                   bool(t.get("side_effect", False)), handlers.get(t["name"])) for t in specs]
                skills.append(Skill(name, desc, body, tools))
        return cls(skills)

    def catalog(self) -> str:
        return "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values())

    def similar(self, name: str, pool: list[str]) -> list[str]:
        return difflib.get_close_matches(name, pool, n=3, cutoff=0.5)

    def tool_specs(self, lazy: bool) -> list[dict]:
        if lazy:
            return [BASH_SPEC, LOAD_SKILL_SPEC, CALL_TOOL_SPEC]
        return [BASH_SPEC] + [t.openai_spec() for s in self.skills.values() for t in s.tools]

    def eager_docs(self) -> str:
        return "\n\n".join(f"## Skill: {s.name}\n{s.body.strip()}" for s in self.skills.values())
