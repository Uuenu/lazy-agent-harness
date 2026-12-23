Results: MOCK model (mechanics only, not real success), window 32000 tokens

| variant | runs | success | closed_avg | statuses | steps_avg | prompt_tokens_avg | cache_ratio | uncached_avg | completion_avg | max_context_max | compactions_avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 3 | 0/3 | 6.0 | crash:HTTPError | 27 | 421672 | 0.938 | 26280 | 1695 | 25852 | 0.0 |
| lazy | 3 | 0/3 | 13.0 | context_overflow | 59 | 827956 | 0.965 | 29321 | 4404 | 27506 | 0.0 |
| compact | 3 | 3/3 | 14.0 | done | 60 | 908343 | 0.955 | 40695 | 3923 | 24206 | 1.0 |
| full | 3 | 3/3 | 14.0 | done | 64 | 762125 | 0.95 | 38455 | 4876 | 25264 | 1.0 |
| sliding | 3 | 0/3 | 14.0 | done | 73 | 779849 | 0.468 | 414665 | 5175 | 13608 | 0.0 |
