Results: REAL model, window 16000 tokens

| variant | runs | success | closed_avg | statuses | steps_avg | prompt_tokens_avg | cache_ratio | uncached_avg | completion_avg | max_context_max | compactions_avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 3 | 0/3 | 11.0 | crash:HTTPError | 57 | 672809 | — | — | 3926 | 16054 | 0.0 |
| lazy | 3 | 0/3 | 13.3 | context_overflow | 70 | 785620 | — | — | 6722 | 17418 | 0.0 |
| compact | 3 | 3/3 | 14.0 | done | 72 | 718801 | — | — | 8900 | 12414 | 2.0 |
| full | 3 | 3/3 | 14.0 | done | 75 | 646904 | — | — | 10705 | 12302 | 1.7 |
| sliding | 3 | 0/3 | 14.0 | done | 78 | 703648 | — | — | 12776 | 11091 | 0.0 |
