---
name: incidents
description: take the next on-call incident and close it with the error code to get a receipt
---
Incidents are handed out one at a time. `incident_next` returns the open incident (or the same one
again if it is still open). Close it with `incident_close(incident_id, error_code)` after the config fix
is applied; a successful close returns a receipt. The next incident becomes available only after that.
Closing has a side effect: if its outcome is unknown, call `incident_next` to see the current state
before trying again.
