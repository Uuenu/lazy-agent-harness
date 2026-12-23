# lazy-agent-harness

[![CI](https://github.com/Uuenu/lazy-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Uuenu/lazy-agent-harness/actions/workflows/ci.yml)

A minimal coding agent for an OpenAI-compatible API with two mechanisms that do not break the prompt cache:

- **lazy loading of skills and tools** — the `tools` array is always the same three tools (`bash`, `load_skill`, `call_tool`); a skill's schemas arrive as a tool result at the tail of the history;
- **compaction** — rare and large (from ~75% of the window down to ~35–40%), never touches the system prompt or the task, never splits a `tool_calls → tool` pair.

Why it is built this way: [`docs/DESIGN.md`](docs/DESIGN.md). The "before" reference point is the untouched [`baseline/agent_original.py`](baseline/agent_original.py).

```bash
pip install -r requirements-dev.txt
python -m pytest -q                        # 78 tests
python -m bench.run --mock --runs 3        # benchmark without a model
python -m bench.run --real                 # needs LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (env or .env)
LLM_BASE_URL=... LLM_MODEL=... LLM_API_KEY=... python -m harness "task"
```

## Layout

| File | What it does |
| --- | --- |
| `harness/llm.py` | HTTP: explicit timeouts; retries on 429/5xx (incl. 529)/network with exponential backoff and jitter (honours `Retry-After`); 401/403 and window overflow are separate exceptions |
| `harness/tools.py` | `bash -c` in its own process group (the whole group is killed on timeout), allowlisted env with an empty `HOME`, memory-capped capture, head+tail truncation with the full output saved to a file, schema validation with unambiguous type coercion |
| `harness/skills.py` | catalog of `skills/*/SKILL.md`, three constant meta-tools, skill schemas as result text |
| `harness/compaction.py` | context size from `usage` + chars/4, threshold, summary over the shared prefix, a tail that never splits pairs, a result guaranteed below the target, deterministic fallback digest |
| `harness/loop.py` | the loop: one `assistant` per reply, `arguments` normalisation, `finish_reason=length`, empty replies, loop guard, tool timeouts, `usage.jsonl` log |
| `bench/` | environment with 14 incidents, mock server, runner for five variants |

The invariants from `AGENTS.md` are covered by `tests/test_loop.py` and `tests/test_compaction.py`. Every row of the "what is broken" table in DESIGN.md is reproduced on the original code in `tests/test_baseline_bugs.py`.

## Benchmark

The task: 14 incidents. The next one is handed out only after the previous one is closed. For each one: find the first error code in the log, look up the fix in the runbook, apply it to the config, close the incident and get a receipt. The final report needs every receipt and a phrase from the runbook intro, which is shown in full **only once**, at the very start. Success is decided by a script (`bench/env.py: score`). Receipts and the phrase are random per run, and the agent works in a temporary directory outside the repository, so it cannot derive them from the source.

The window is 32,000 tokens for every variant; overflow means `prompt + max_tokens > window`, as in vLLM. Every request of every variant, the original included, goes through the same metering transport (`bench/run.py: Meter`).

| Variant | Tools | Context |
| --- | --- | --- |
| `original` | all at once | original code, no compaction |
| `lazy` | on demand | no compaction |
| `compact` | all at once | compaction |
| `full` | on demand | compaction |
| `sliding` | on demand | sliding window (counter-example) |

"All at once" means `bash` plus 34 skill tool schemas: the 7 the task needs and 27 from 8 unconnected skills (git, kubernetes, metrics, …), as in a real agent.

### MOCK model: mechanics, not real success

The mock model decides only from the context it is sent. The mock server counts tokens as chars/4 and emulates a prefix cache with 64-token blocks (like vLLM's automatic prefix caching). The numbers below show **what the harness does** — where a fact gets lost, where the cache breaks, where the window overflows. They say nothing about summary quality or success on a real model. The task is sized so that it does not fit into 32k without truncation and compaction.

Source: [`results/mock/summary.md`](results/mock/summary.md), 3 runs per variant (seeds 0–2), reproducible byte for byte.

| Variant | Success | Closed | Status | Requests | Prompt tokens | Cache share | Uncached | Completion | Max context | Compactions |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 0/3 | 6.0 | crash: HTTPError | 27 | 421,672 | 0.938 | 26,280 | 1,695 | 25,852 | 0 |
| lazy | 0/3 | 13.0 | context_overflow | 59 | 824,306 | 0.965 | 29,170 | 4,404 | 27,376 | 0 |
| compact | 3/3 | 14.0 | done | 60 | 891,049 | 0.955 | 40,233 | 3,935 | 25,590 | 1.0 |
| full | 3/3 | 14.0 | done | 64 | 758,755 | 0.950 | 38,200 | 4,876 | 25,144 | 1.0 |
| sliding | 0/3 | 14.0 | done | 73 | 774,681 | 0.554 | 345,839 | 5,175 | 13,650 | 0 |

Averages over runs; "max context" is over successful requests (the original crashed on a request that no longer fit).

On mock:

- **original** crashes on the 6th incident: tool output is unbounded, the window overflows, and the loop does not handle `HTTPError` 400.
- **lazy** without compaction gets to 13 of 14 and still overflows: truncating output moves the limit but does not remove it.
- **full vs compact**: lazy loading gives −15% prompt tokens (758,755 vs 891,049) but only −5% uncached tokens (38,200 vs 40,233). The savings are mostly window space and cached tokens, not the full price of a step — the conclusion DESIGN.md predicted.
- **sliding** is the counter-example: the cache resets on every step, so it has 9× the uncached tokens of `full` (345,839 vs 38,200), and the runbook phrase falls out of the window — 0/3, although all 14 incidents were closed.
- One compaction per run: messages go from ~25k down to ~7.5–7.6k tokens (excluding `tools` schemas); the phrase and receipts survive it through the summary, and the full history is in a file whose path is in the summary.

### Real model

Model `claude-haiku-5-5` through Anthropic's OpenAI-compatible endpoint (`https://api.anthropic.com/v1`), 3 runs per variant, same seeds as mock. Source: [`results/real/summary.md`](results/real/summary.md), [`results/real/runs.jsonl`](results/real/runs.jsonl). Code at commit `99c7265` (the later commits are security hardening that does not change the task flow: the model never called `ant`, `gh` or a slow regex).

| Variant | Success | Closed | Status | Requests | Prompt tokens | Prompt tokens / request | Completion | Max context | Compactions |
|---|---|---|---|---|---|---|---|---|---|
| original | 3/3 | 14.0 | done | 73 | 936,912 | 12,834 | 5,589 | 18,391 | 0 |
| lazy | 3/3 | 14.0 | done | 74 | 855,675 | 11,563 | 7,791 | 19,394 | 0 |
| compact | 3/3 | 14.0 | done | 68 | 932,755 | 13,717 | 5,849 | 20,954 | 0 |
| full | 3/3 | 14.0 | done | 73 | 825,909 | 11,314 | 7,439 | 17,166 | 0 |
| sliding | 3/3 | 14.0 | done | 74 | 811,042 | 10,960 | 7,479 | 17,076 | 0 |

Cache columns are empty on purpose: Anthropic's OpenAI-compatible layer does not support prompt caching and always returns an empty `usage.prompt_tokens_details`. The 32k window is emulated by the meter (chars/4 of the request), because Claude's real window is 1M; no request hit it.

What this shows — and what it does not:

- **The real model did not stress the context.** Haiku searches logs economically (a narrow pattern instead of dumping all `ERROR` lines), so the largest context was ~21k tokens, below the 24k compaction threshold. No compaction ran, and the sliding window never actually slid (the whole history stayed under its 12.8k budget). That is why every variant, the original included, succeeded 3/3. Compaction is exercised by the mock and by the tests, not by this run.
- **Lazy loading still pays per request**: `full` sends 11% fewer prompt tokens than `compact` (825,909 vs 932,755) and `lazy` 9% fewer than `original`; per request that is ~2,400 tokens — the size of the unused tool schemas. Without a cache every one of those tokens is billed at full price.
- **It costs extra steps**: on-demand variants make ~73–74 requests against 68 for `compact`, the `load_skill` calls predicted in DESIGN.md.
- To exercise compaction on a real model the window has to be smaller — see the 16k run below.

### Real model, 16k window: compaction on a real model

The 32k run above never reached the compaction threshold, so the same benchmark was run with `--window 16000` (same model, seeds and code, 3 runs per variant). Source: [`results/real-w16000/summary.md`](results/real-w16000/summary.md), [`results/real-w16000/runs.jsonl`](results/real-w16000/runs.jsonl).

| Variant | Success | Closed | Status | Receipts in report | Phrase in report | Requests | Prompt tokens | Compactions |
|---|---|---|---|---|---|---|---|---|
| original | 0/3 | 11.0 | crash: HTTPError | — | — | 57 | 672,809 | 0 |
| lazy | 0/3 | 13.3 | context_overflow | — | — | 70 | 785,620 | 0 |
| compact | **3/3** | 14.0 | done | 14/14 in every run | yes ×3 | 72 | 718,801 | 2.0 |
| full | **3/3** | 14.0 | done | 14/14 in every run | yes ×3 | 75 | 646,904 | 1.7 |
| sliding | 0/3 | 14.0 | done | 9, 10, 7 of 14 | no ×3 | 78 | 703,648 | 0 |

- **Without compaction a long task hits the window**: the original crashes on the 11th incident, `lazy` stops cleanly with `context_overflow` on the 13th–14th.
- **Compaction works with real summaries**: `compact` and `full` finish 6/6 with 1–2 compactions each, and Haiku's summaries keep every receipt and the phrase shown once at the very start.
- **The sliding window loses early facts**, exactly as on mock: all 14 incidents closed, but the phrase and 4–7 receipts fell out of the window in every run.
- **Lazy loading** again sends fewer prompt tokens: `full` 10% fewer than `compact` (646,904 vs 718,801).
- The window is emulated in chars/4 units (`Meter`); Claude's tokenizer counts this content ~1.45× higher, so in real tokens the limit is ~16–17k. Cache columns are omitted for the same reason as above.

## Question 1: how not to invalidate the prompt cache

The cache only hits on an exact prefix match, and the prompt order is `tools → system → messages`. Hence the rules, each with a test:

1. **`tools` and `system` are constant, byte for byte.** No dates or random ids, the skill catalog is sorted, serialization is deterministic (`test_tools_and_system_are_byte_identical_across_requests`).
2. **New tools are never added to `tools`.** Schemas arrive as the result of `load_skill` at the tail of the history. The cost: one extra step on the first call of a skill, and argument validation in the harness instead of on the server (`test_skill_schemas_arrive_as_tool_result`).
3. **History is append-only.** Each request starts with the previous one (`test_each_request_starts_with_previous_one`); with compaction, the number of prefix breaks equals the number of compactions (`test_compaction_is_rare_and_large`).
4. **Output is truncated on input, not later.** Old messages are never rewritten; no per-step cleanup.
5. **Compaction is rare and large.** Threshold 75%, target ~35–40%, so the cache resets once every few dozen steps; the result is guaranteed to be below the target, so it never fires on consecutive steps (`test_large_summary_does_not_cause_compaction_on_every_step`). The summary request is the same history plus one message with the same `tools` and `tool_choice`, so it hits the cache itself (`test_summary_request_shares_the_prefix`). The summary is appended to the end of the task message, keeping the `system + task` prefix.

Non-obvious sources of resets: changing `tool_choice` for the summary, unstable key order, chat templates that strip reasoning from past turns, server-side LRU eviction. The counter-example in numbers is the `sliding` variant above.

## Question 2: which errors to give to the model

The criterion: **can the model fix the situation by choosing a different next action?** If yes, the error goes to the model. If not, the harness handles it, and it never reaches the context (`test_infra_error_stops_without_touching_context`).

- **To the model:** non-zero exit code and stderr; unknown tool (with similar names); arguments not matching the schema (with the schema); invalid JSON (`{}` is stored in history); command timeout (with partial output); a call truncated by `max_tokens` ("nothing executed, split it"); file or skill not found; a skill tool that did not finish in time.
- **To the harness:** 429, 5xx (incl. 529 Overloaded) and network — retry; 401/403 — stop; window overflow — compaction and one retry; output truncation, binary data; unambiguous type coercion (`"5"` → `5`); looping — first a hint, then a stop; limits; secrets (allowlisted env, empty `HOME`, the key is redacted from output).

Each error message for the model says three things: what happened, whether the action ran, and what to do next. The borderline case is a side-effecting tool with an unknown outcome: the harness does not repeat it but says "outcome UNKNOWN, check the state" (`test_side_effect_unknown_outcome_not_retried`).

## Security

The harness executes commands written by the model. **It is not a sandbox**: a command can read any file the user can read by absolute path and can reach the network. Run untrusted tasks in a container or VM.

What the harness does enforce (each item has a test):

- the command environment is built from an allowlist (`PATH`, `LANG`, …), not a denylist: an unknown variable such as `DATABASE_URL` with a password is not passed on;
- `HOME` and `XDG_*` point to an empty per-run directory, so `ant`, `gh`, `git`, `ssh`, `aws` find no stored credentials under `~`;
- the LLM key is redacted from any tool output (`[REDACTED]`);
- command output is captured with a memory cap; on timeout the whole process group is killed;
- skill tools run with a timeout; a model-written regex runs in a separate process (ReDoS protection);
- file names derived from model data are sanitized;
- a warning is printed if the key would go over plain HTTP to a remote host.

Benchmark: the agent's working directory is outside the repository, and the receipt secret is random per run. The original code runs without the real key in its environment and with an empty `HOME`: its defect ("the key is visible from bash") is reproduced by a test, but real secrets are never handed to it.

## Limitations

- Real-model numbers are one model (Haiku 5.5) on one task, 3 runs per variant, at two window sizes; prompt caching could not be measured through the compatibility layer.
- Token counts for compaction are estimated as chars/4 on top of the last `usage.prompt_tokens`; it is a threshold check, not an exact count.
- The original runs in the benchmark without code changes: only `requests` (replaced by the meter), the tool list, the system prompt (skill descriptions appended), the tool dispatcher and its environment are configured. It is also given a request timeout so the benchmark cannot hang.
