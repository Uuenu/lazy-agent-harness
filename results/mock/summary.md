Results: MOCK model (mechanics only, not real success), window 32000 tokens

| variant | runs | success | closed_avg | statuses | steps_avg | prompt_tokens_avg | cache_ratio | uncached_avg | completion_avg | max_context_max | compactions_avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 3 | 0/3 | 6.0 | crash:HTTPError | 27 | 421669 | 0.938 | 26277 | 1695 | 25851 | 0.0 |
| lazy | 3 | 0/3 | 13.0 | context_overflow | 59 | 826492 | 0.965 | 29265 | 4404 | 27454 | 0.0 |
| compact | 3 | 3/3 | 14.0 | done | 60 | 909453 | 0.955 | 40738 | 3923 | 24166 | 1.0 |
| full | 3 | 3/3 | 14.0 | done | 64 | 760771 | 0.95 | 38403 | 4876 | 25216 | 1.0 |
| sliding | 3 | 0/3 | 14.0 | done | 73 | 778695 | 0.484 | 401437 | 5175 | 13637 | 0.0 |
