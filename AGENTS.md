# AGENTS.md

A minimal coding agent (OpenAI-compatible API) with two mechanisms: lazy loading of skills/tools and context compaction. Neither breaks the prompt cache. The reasoning behind the decisions is in `docs/DESIGN.md`; read it before the first change.

## Commands

- Tests: `python -m pytest -q`
- Run: `python -m harness "task"` (variables `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`)
- Benchmark without a model: `python -m bench.run --mock`
- Benchmark on a real model: `python -m bench.run --real`

## Layout

- `baseline/agent_original.py` — the source from the assignment. Do not change it: it is the "before" reference point.
- `harness/` — `llm.py` (HTTP, retries, usage), `tools.py` (bash, validation, output limit), `skills.py`, `compaction.py`, `loop.py`
- `skills/<name>/SKILL.md` + `tools.json` — skills
- `bench/` — the long task, variants, measurements; `tests/` — tests

## Invariants (each has a test)

1. `tools` and the system prompt do not change during a session, not by a single byte: no dates, random ids or unstable ordering.
2. History is append-only. The only exception is compaction.
3. Compaction does not touch the system prompt or the original task and never splits a `tool_calls` → `tool` pair.
4. One `assistant` message per model reply, even when it has several tool calls.
5. No invalid JSON in `arguments` in the history.
6. A tool error never crashes the loop. An infrastructure error never reaches the model's context.
7. A tool with a side effect is never retried automatically when its outcome is unknown.

## Rules

- Dependencies: only `requests`; `pytest` for development.
- Numbers in the README come only from files in `results/`. Never mix mock and real-model measurements; mock is always labelled.
- Do not commit `.env`, keys, the LLM server address or `TASK.local.md`.
- Small commits, one idea per commit; code and its test in the same commit. Run the tests before committing.
- Commit messages: Conventional Commits, `type(scope): summary` (types: feat, fix, test, docs, refactor, chore; scopes: llm, tools, skills, compaction, loop, cli, bench, results).
- CI (`.github/workflows/ci.yml`) runs the tests on Python 3.11–3.13 and checks that the mock benchmark reproduces `results/mock/summary.*` byte for byte.
