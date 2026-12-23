"""Context compaction: rare and large, never touching system prompt or task.

Policy (see docs/DESIGN.md):
  * tool output is already limited on input (tools.limit_output);
  * between compactions nothing is rewritten (cache keeps working);
  * at ~75% of the window one pass brings the context down to ~35-40%.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SUMMARY_MARKER = "[COMPACTION REQUEST]"
SUMMARY_PROMPT = (
    f"{SUMMARY_MARKER} The context is almost full and will be compacted. Do not call tools now. "
    "Write a summary that will replace the conversation above (the task text is kept as is). Include:\n"
    "1. Progress: what is done, what is in progress, the exact next step.\n"
    "2. Every fact needed later, verbatim: identifiers, codes, file paths, values, receipts, phrases.\n"
    "3. What failed and why, so it is not repeated.\n"
    "Be complete about facts and brief about everything else."
)


def msg_chars(m: dict) -> int:
    return len(json.dumps(m, ensure_ascii=False))


def est_tokens(chars: int) -> int:
    return (chars + 3) // 4


class ContextMeter:
    """Context size = usage.prompt_tokens of the last response + estimate of what was appended since.
    No tokenizer needed."""

    def __init__(self):
        self.last_prompt_tokens: int | None = None
        self.last_len = 0

    def observe(self, prompt_tokens: int | None, n_messages_sent: int, completion_tokens: int = 0):
        if prompt_tokens:
            self.last_prompt_tokens = prompt_tokens + (completion_tokens or 0)
            self.last_len = n_messages_sent + 1  # +1: the assistant reply we are about to append

    def reset(self):
        self.last_prompt_tokens, self.last_len = None, 0

    def estimate(self, messages: list[dict], tools: list[dict]) -> int:
        if self.last_prompt_tokens is not None and self.last_len <= len(messages):
            return self.last_prompt_tokens + est_tokens(sum(msg_chars(m) for m in messages[self.last_len:]))
        return est_tokens(len(json.dumps(tools)) + sum(msg_chars(m) for m in messages))


def split_tail(messages: list[dict], budget_tokens: int, start: int = 2) -> int:
    """Index where the verbatim tail begins. The tail starts at an `assistant` message,
    so an assistant(tool_calls) -> tool group is never split, and roles still alternate
    after the user message that carries task + summary."""
    cuts = [i for i in range(start, len(messages)) if messages[i]["role"] == "assistant"]
    if not cuts:
        return len(messages)
    total, best = 0, None
    sizes = [est_tokens(msg_chars(m)) for m in messages]
    suffix = [0] * (len(messages) + 1)
    for i in range(len(messages) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + sizes[i]
    for i in cuts:  # ascending: first fit is the largest tail within budget
        if suffix[i] <= budget_tokens:
            best = i
            break
    return best if best is not None else cuts[-1]


def digest(messages: list[dict], max_items: int = 60) -> str:
    """Deterministic fallback when the model fails to summarize."""
    by_id, items = {}, []
    for m in messages:
        if m["role"] == "tool":
            by_id[m.get("tool_call_id")] = m.get("content") or ""
    for m in messages[2:]:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                res = by_id.get(tc.get("id"), "")
                lines = [ln for ln in res.splitlines() if ln.strip()][:3]
                items.append(f"- {fn['name']} {fn['arguments'][:200]} -> " + " | ".join(l[:160] for l in lines))
            if m.get("content"):
                items.append(f"- assistant said: {m['content'][:200]}")
    if len(items) > max_items:
        items = [f"- ({len(items) - max_items} earlier actions omitted)"] + items[-max_items:]
    return "Automatic digest (model summary unavailable): actions and first lines of their results:\n" + "\n".join(items)


@dataclass
class CompactionResult:
    messages: list[dict]
    history_file: Path
    used_fallback: bool
    tokens_before: int
    tokens_after_est: int


class Compactor:
    def __init__(self, window: int, threshold: float = 0.75, target: float = 0.375,
                 tail_share: float = 0.20, skills_share: float = 0.08):
        self.window = window
        self.threshold = threshold
        self.target = target
        self.tail_share = tail_share
        self.skills_share = skills_share
        self.count = 0

    def should_compact(self, est: int, floor: int = 0) -> bool:
        """floor: size right after the previous compaction plus a margin, so that a compaction that could
        not get below the threshold is not repeated on every step."""
        return est >= max(self.threshold * self.window, floor)

    def _skills_block(self, loaded_skills: list[tuple[str, str]], tail_text: str):
        budget = int(self.skills_share * self.window) * 4  # chars
        verbatim, names = [], []
        for name, text in loaded_skills:
            if f"# Skill: {name}" in tail_text:
                continue
            if len(text) <= budget:
                verbatim.append(text)
                budget -= len(text)
            else:
                names.append(name)
        return verbatim, names

    def compact(self, messages: list[dict], task: str, summarize: Callable[[list[dict]], str | None],
                history_dir: Path, loaded_skills: list[tuple[str, str]], tokens_before: int,
                overhead_tokens: int = 0) -> CompactionResult:
        """loaded_skills: (name, load_text), most recently used first."""
        self.count += 1
        history_dir.mkdir(parents=True, exist_ok=True)
        hist = history_dir / f"history-before-compaction-{self.count}.jsonl"
        with hist.open("w", encoding="utf-8") as f:
            for m in messages:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

        summary, fallback = None, False
        try:
            summary = summarize(messages + [{"role": "user", "content": SUMMARY_PROMPT}])
        except Exception:
            summary = None
        if not summary or not summary.strip():
            summary, fallback = digest(messages), True

        cut = split_tail(messages, int(self.tail_share * self.window))
        verbatim: list[str] = []
        names: list[str] = []
        summary = summary.strip()
        target = int(self.target * self.window) - overhead_tokens
        names_only = False

        def build():
            nonlocal verbatim, names
            verbatim, names = self._skills_block(loaded_skills, json.dumps(messages[cut:], ensure_ascii=False))
            if names_only:
                names, verbatim = names + [t.split("\n", 1)[0].removeprefix("# Skill: ") for t in verbatim], []
            parts = [task, "", "---", f"[Context compacted (#{self.count}). Summary of the work so far:]", summary]
            if verbatim:
                parts += ["", "[Skills in use, reproduced verbatim:]"] + verbatim
            if names:
                parts += ["", f"[Previously loaded skills, reload with load_skill if needed: {', '.join(names)}]"]
            parts += ["", f"[Full history before this compaction: {hist} — grep it if a detail is missing.]"]
            new = [messages[0], {"role": "user", "content": "\n".join(parts)}] + messages[cut:]
            return new, est_tokens(sum(msg_chars(m) for m in new))

        new, after = build()
        # Guarantee the result is below the target, or the next step would compact again (cache reset
        # on every step). Give up, in this order: older tail steps, verbatim skills, the end of the summary.
        while after > target and cut < len(messages):
            later = [i for i in range(cut + 1, len(messages)) if messages[i]["role"] == "assistant"]
            cut = later[0] if later else len(messages)
            new, after = build()
        if after > target and verbatim:
            names_only = True
            new, after = build()
        if after > target:
            keep = max(0, len(summary) - (after - target) * 4 - 200)
            summary = summary[:keep] + "\n[summary truncated to fit the window; the full history file has the rest]"
            new, after = build()
        return CompactionResult(new, hist, fallback, tokens_before, after)
