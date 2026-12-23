Results: MOCK model (mechanics only, not real success), window 32000 tokens

| variant | runs | success | closed_avg | statuses | steps_avg | prompt_tokens_avg | cache_ratio | uncached_avg | completion_avg | max_context_max | compactions_avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 3 | 0/3 | 6.0 | crash:HTTPError | 27 | 421672 | 0.938 | 26280 | 1695 | 25852 | 0.0 |
| lazy | 3 | 0/3 | 13.0 | context_overflow | 59 | 824306 | 0.965 | 29170 | 4404 | 27376 | 0.0 |
| compact | 3 | 3/3 | 14.0 | done | 60 | 891049 | 0.955 | 40233 | 3935 | 25590 | 1.0 |
| full | 3 | 3/3 | 14.0 | done | 64 | 758755 | 0.95 | 38200 | 4876 | 25144 | 1.0 |
| sliding | 3 | 0/3 | 14.0 | done | 73 | 774681 | 0.554 | 345839 | 5175 | 13650 | 0.0 |
