# Design

## What is broken in the original loop

Each item was reproduced by running `baseline/agent_original.py` against scripted model replies (`tests/test_baseline_bugs.py`).

| Problem | What happens | Fix |
| --- | --- | --- |
| Several `tool_calls` in one reply | The reply is split into several `assistant` messages with the text repeated | One `assistant`, then all the `tool` messages |
| Invalid JSON in `arguments` | `JSONDecodeError`, the agent crashes | Return the error to the model, store `{}` in history |
| HTTP 429/5xx, network drop | `HTTPError`, the agent crashes | Retries with backoff and jitter |
| Context window overflow (HTTP 400) | `HTTPError`, the agent crashes | Compaction and one retry |
| No timeout on `requests.post` | Possible infinite wait | Explicit timeouts |
| Unlimited tool output | `seq 1 400000` puts 2.7M characters into the context | Head and tail, full output in a file |
| Empty model reply | Treated as successful completion | Ask to continue once or twice, then an error status |
| `finish_reason=length` is ignored | A truncated reply is taken as complete | Do not execute a truncated call, ask to split the work |
| The LLM key in the environment is visible from `bash` | `echo $LLM_API_KEY` prints the key | Strip it from the child process environment |
| Command timeout | Only the shell is killed, child processes live on | Kill the process group |
| `shell=True` | Runs `sh`, although the tool is called `bash` | Explicit `bash -c` |
| No token accounting | Nothing to compare | Write `usage` of every step to JSONL |

## Lazy loading

Tool descriptions sit at the very start of the prompt: `tools → system → messages`. Adding a tool to `tools` mid-session resets the whole cache. So the `tools` array is constant, with three elements:

- `bash(command)`
- `load_skill(name)` — returns `SKILL.md` and the tool schemas **as a tool result**, i.e. at the tail of the history
- `call_tool(name, arguments)` — a dispatcher; the harness validates the arguments against the schema

The system prompt keeps a catalog: one sorted line per skill.

Cost of the decision: the server cannot constrain generation to a specific tool's schema, so validation happens in the harness, and on an error the model gets the schema back. Second limitation: the first call of a skill costs one extra step.

Small fixes without involving the model: `"5"` → `5`, `arguments` as a string instead of an object, calling `log_search` directly instead of through `call_tool`.

## Compaction

1. **On input.** Tool output is truncated before it enters the history; the full output is kept in a file. The cache does not suffer because old messages do not change.
2. **Between compactions** — nothing. No cleaning of old results on every step: it shifts the prefix and resets the cache every time.
3. **At the threshold (~75% of the window)** — one large pass down to ~35–40%. There is a wide gap between the threshold and the target, so cache resets are rare.

The pass:

- The full history is saved to a file. Its path goes into the summary: a lost detail can be found with `grep`.
- The summary request is **the same history plus one message at the end**, with the same `tools` and `tool_choice`. It hits the cache itself.
- New history: `system` (unchanged) + the task with the summary appended to its end + the latest steps verbatim (~20% of the window).
- The summary goes into the same message as the task, not a separate `user` message: some chat templates require alternating roles, and the prefix is preserved up to the end of the task text.
- Skills used recently are restored verbatim within a budget; the others are listed by name.
- If the summary fails (empty, a tool call, an error) — a deterministic digest: commands, exit codes, first lines of results.
- The result is guaranteed to be below the target (older tail steps, then verbatim skills, then the end of the summary are dropped), otherwise the next step would compact again.

Context size is computed from `usage.prompt_tokens` of the last reply plus an estimate of new messages. No model tokenizer is needed.

## Question 1: how not to invalidate the prompt cache

The cache works by exact prefix match. Hence the rules: constant `tools` and `system`; the history is append-only; new schemas arrive at the tail; compaction is rare and large. Compaction cannot be completely free of resets: the rewritten part is computed again. The goal is to pay for it once every few dozen steps while keeping the beginning.

Non-obvious sources of resets:

- unstable ordering of keys or skills, a timestamp in the system prompt;
- changing `tool_choice` or `tools` for the summary request;
- chat templates that strip reasoning from past turns: the prefix changes without the harness doing anything;
- server-side LRU eviction of the cache if a lot of time passes between steps.

Check: a test that each request starts with the previous one byte for byte (except at a compaction step), and `cached_tokens` from `usage` if the server reports it.

Sources: [prompt caching at Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching) (the `tools → system → messages` hierarchy, deferred tools are appended to the history), [prefix caching in vLLM](https://docs.vllm.ai/en/stable/design/prefix_caching/) (block-level cache, the hash depends on the whole prefix), [tool calling in vLLM](https://docs.vllm.ai/en/latest/features/tool_calling/).

## Question 2: which errors to give to the model

The criterion: **can the model fix the situation by choosing a different next action?** Yes — give it to the model. No — handle it in the harness.

| To the model | To the harness |
| --- | --- |
| Non-zero exit code, stderr | 429, 5xx, network: retry with backoff |
| Unknown tool (with similar names) | 401/403: stop immediately |
| Arguments not matching the schema (with the schema) | Window overflow: compaction and one retry |
| Invalid JSON | Output truncation, broken encoding, binary data |
| Command timeout (with partial output) | Type coercion when it is unambiguous |
| Call truncated by `max_tokens`: "nothing executed, split it" | Looping: first a hint, then a stop |
| File or skill not found | Step and token limits, secrets, an exception inside the harness itself |

The borderline case is a timeout of a tool with a side effect. The outcome is unknown, so the harness does not repeat the call but tells the model: "status unknown, check the state before retrying".

An error for the model contains three things: what happened, whether the action was executed, what to do next. Harness tracebacks go to the log.

## Benchmark

The task: 14 incidents in a row. The next one is handed out only after the previous one is closed, so the whole thing cannot be solved with a single script. For each: take the incident → find the first error code in the log → fix the config according to the runbook → close it and get a receipt. The final answer needs all receipts and a phrase from the runbook read at the first step. This checks that compaction does not lose early facts. Success is decided by a script, not by the model.

| Variant | Tools | Context |
| --- | --- | --- |
| `original` | all at once | no compaction, original code |
| `lazy` | on demand | no compaction |
| `compact` | all at once | compaction |
| `full` | on demand | compaction |
| `sliding` | on demand | sliding window: a counter-example that breaks the cache on every step |

The window is the same for all (32k). Metrics: success, steps, request tokens, share from cache, uncached tokens, reply tokens, maximum context.

The mock model decides from the content of the context and checks only the mechanics of the harness. **Summary quality and real success rates are shown only by a run on a real model**, at least 3 runs per variant.

The expected honest conclusion: with a working cache, lazy loading saves mostly window space and cached tokens, not the full price of each step.
