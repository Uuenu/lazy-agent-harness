---
name: logs
description: search service log files by regular expression
---
`log_search(file, pattern)` returns matching lines in file order, with line numbers. Lines look like
`L0123 2026-12-01T10:00:00Z ERROR [service] code=E2041 message`. The first matching ERROR line is the
earliest error. Logs are plain files under `logs/`, so `bash` with grep works too.
