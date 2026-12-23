---
name: runbook
description: on-call runbook - intro with handover rules, and the fix for each error code
---
`runbook_open()` shows the runbook intro. Read it before the first incident: it contains rules for the
final report and is shown in full only once. `runbook_lookup(error_code)` returns the fix for one error
code: which config key to set and to what value.
