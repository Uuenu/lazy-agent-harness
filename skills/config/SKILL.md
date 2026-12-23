---
name: config
description: read and change the live service configuration (config/live.conf)
---
The live config is `config/live.conf`, one `key=value` per line. `config_get(key)` reads a value,
`config_set(key, value)` changes it (side effect). Editing the file with bash also works.
