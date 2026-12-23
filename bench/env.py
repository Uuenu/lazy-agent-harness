"""Long on-call task: 14 incidents handed out one at a time.

The environment lives in the harness process (the agent's bash cannot reach its state);
the logs and the config are plain files in the workdir. Success is decided here, not by the model.
"""
from __future__ import annotations

import hashlib
import hmac
import random
import secrets
import subprocess
import sys
import re
from pathlib import Path

SERVICES = ["payments", "auth", "search", "billing", "catalog", "orders", "gateway", "inventory",
            "profile", "shipping", "reports", "mailer", "pricing", "ledger"]
WORDS = ["amber", "falcon", "quiet", "river", "copper", "lantern", "orbit", "maple", "violet", "harbor"]
KEYS = ["pool_size", "timeout_ms", "max_conns", "retry_limit", "cache_ttl", "queue_depth", "batch_size"]
MSGS = ["request handled", "cache refreshed", "heartbeat ok", "connection reused", "job scheduled",
        "metrics flushed", "session renewed", "token validated", "config reloaded", "gc pause 12ms"]


_GREP = ("import re, sys\nrx = re.compile(sys.argv[2])\n"
         "for ln in open(sys.argv[1], encoding='utf-8'):\n"
         "    ln = ln.rstrip('\\n')\n"
         "    if rx.search(ln): print(ln)\n")


class IncidentEnv:
    regex_timeout = 5.0

    def __init__(self, workdir: Path, seed: int = 0, n: int = 14, log_lines: int = 600, err_rate: float = 0.35,
                 secret: bytes | None = None):
        self.workdir = Path(workdir)
        self.rng = random.Random(seed)
        # Receipts and the phrase must not be derivable from the source code (the agent has bash):
        # random per run, fixed length so token counts stay reproducible. Logs and codes follow the seed.
        self.secret = secret if secret is not None else secrets.token_bytes(32)
        self.n = n
        self.log_lines, self.err_rate = log_lines, err_rate
        self.rng.sample(WORDS, 3), self.rng.randint(100, 999)      # keep the seeded sequence unchanged
        ph = hmac.new(self.secret, b"phrase", hashlib.sha256).hexdigest()
        self.phrase = f"handover-{ph[:4]}-{ph[4:8]}-{ph[8:12]}"
        self.opened_runbook = 0
        self.closed: dict[str, str] = {}
        self.current: int | None = None
        self.next_index = 0
        self.close_attempts = 0
        codes = self.rng.sample(range(1000, 9999), 3 * n)
        self.codes = [f"E{c}" for c in codes]
        self.fixes: dict[str, tuple[str, str]] = {}
        for i, code in enumerate(self.codes):
            svc = SERVICES[i % n]
            self.fixes[code] = (f"{svc}.{self.rng.choice(KEYS)}", str(self.rng.choice([8, 16, 32, 64, 128, 250, 500, 1000, 3000])))
        self.incidents = []
        (self.workdir / "logs").mkdir(parents=True, exist_ok=True)
        (self.workdir / "config").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            svc = SERVICES[i]
            first = self.codes[i]                        # the answer
            others = [c for j, c in enumerate(self.codes) if j != i and self.fixes[c][0].startswith(svc + ".")]
            log = f"logs/{svc}-{i + 1:02d}.log"
            self._write_log(self.workdir / log, svc, first, others)
            self.incidents.append({"id": f"INC-{i + 1:02d}", "service": svc, "log": log, "code": first})
        with (self.workdir / "config" / "live.conf").open("w") as f:
            for code in self.codes:
                key, _ = self.fixes[code]
                f.write(f"{key}=1\n")

    # ---------- files ----------
    def _write_log(self, path: Path, svc: str, first: str, others: list[str]):
        lines, first_at = [], self.rng.randint(self.n * 3, 200)
        n_err = 0
        for k in range(1, self.log_lines + 1):
            ts = f"2026-12-01T{(k // 60) % 24:02d}:{k % 60:02d}:{self.rng.randint(0, 59):02d}Z"
            if k == first_at:
                lines.append(f"L{k:04d} {ts} ERROR [{svc}] code={first} {self.rng.choice(MSGS)} failed")
            elif k > first_at and self.rng.random() < self.err_rate and others:
                n_err += 1
                lines.append(f"L{k:04d} {ts} ERROR [{svc}] code={self.rng.choice(others + [first])} retry failed")
            elif self.rng.random() < 0.15:
                lines.append(f"L{k:04d} {ts} WARN  [{svc}] slow call {self.rng.randint(200, 900)}ms")
            else:
                lines.append(f"L{k:04d} {ts} INFO  [{svc}] {self.rng.choice(MSGS)}")
        path.write_text("\n".join(lines) + "\n")

    def _config(self) -> dict:
        out = {}
        for line in (self.workdir / "config" / "live.conf").read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    def _receipt(self, inc_id: str, code: str) -> str:
        return "R-" + hmac.new(self.secret, f"{inc_id}:{code}".encode(), hashlib.sha256).hexdigest()[:6]

    # ---------- tools ----------
    def runbook_open(self) -> str:
        self.opened_runbook += 1
        phrase = f'CLOSING PHRASE: "{self.phrase}"' if self.opened_runbook == 1 else \
            "CLOSING PHRASE: (shown only on the first open of this runbook)"
        return ("RUNBOOK INTRO (on-call handbook v3)\n"
                "1. Work incidents strictly one at a time. The first ERROR line of a log identifies the root cause;\n"
                "   later errors are consequences and must not be used to close the incident.\n"
                "2. Apply exactly the fix given by runbook_lookup for that code before closing.\n"
                "3. The final handover report must list every incident with its receipt, and end with the\n"
                f"   closing phrase below, verbatim.\n{phrase}\n"
                "4. Do not restart services, page people or change anything not required by the fix.")

    def runbook_lookup(self, code: str) -> str:
        code = code.strip().upper()
        if code not in self.fixes:
            return f"Error: no runbook entry for '{code}'. Codes look like E1234; check the log line again."
        key, value = self.fixes[code]
        return (f"RUNBOOK {code} FIX: set {key}={value}\n"
                f"Procedure for {code}: this error is raised when {key.split('.')[1].replace('_', ' ')} is misconfigured "
                f"for {key.split('.')[0]}. Set the key to the value above in config/live.conf (config_set), "
                "then close the incident with this code. No restart is required; the service reloads its config.")

    def incident_next(self) -> str:
        if self.current is not None:
            inc = self.incidents[self.current]
            return f"INCIDENT {inc['id']} service={inc['service']} log={inc['log']} (still open: close it first)"
        if self.next_index >= self.n:
            return f"NO MORE INCIDENTS. {len(self.closed)} closed. Write the final handover report now."
        self.current = self.next_index
        self.next_index += 1
        inc = self.incidents[self.current]
        return (f"INCIDENT {inc['id']} service={inc['service']} log={inc['log']}\n"
                f"Symptom: elevated error rate on {inc['service']} since 2026-12-01. Find the root-cause error code.")

    def incident_close(self, inc_id: str, code: str) -> str:
        self.close_attempts += 1
        if self.current is None:
            return "Error: no incident is open. Call incident_next."
        inc = self.incidents[self.current]
        if inc_id.strip().upper() != inc["id"]:
            return f"Error: {inc_id} is not the open incident (open: {inc['id']}). Nothing was closed."
        code = code.strip().upper()
        if code != inc["code"]:
            return f"Error: rejected, {code} is not the first error in {inc['log']}. Nothing was closed."
        key, value = self.fixes[code]
        if self._config().get(key) != value:
            return f"Error: rejected, the runbook fix for {code} is not applied in config/live.conf. Nothing was closed."
        r = self._receipt(inc["id"], code)
        self.closed[inc["id"]] = r
        self.current = None
        return f"CLOSED {inc['id']}. RECEIPT {inc['id']} {r}"

    def log_search(self, file: str, pattern: str, max_results: int = 200) -> str:
        p = (self.workdir / file).resolve()
        if not p.is_relative_to(self.workdir.resolve()) or not p.is_file():
            return f"Error: log file '{file}' not found. Logs are under logs/."
        try:
            re.compile(pattern)
        except re.error as e:
            return f"Error: bad regular expression: {e}"
        # A model-written pattern can backtrack catastrophically, e.g. (.*.*)*X: run it in a
        # separate process with a timeout so it cannot freeze the harness.
        try:
            r = subprocess.run([sys.executable, "-I", "-c", _GREP, str(p), pattern],
                               capture_output=True, text=True, timeout=self.regex_timeout)
        except subprocess.TimeoutExpired:
            return (f"Error: the pattern took longer than {self.regex_timeout:g}s (catastrophic backtracking?). "
                    "Nothing was returned. Use a simpler pattern, e.g. 'ERROR'.")
        hits = r.stdout.splitlines()
        return f"LOG {file} matches={len(hits)}\n" + "\n".join(hits[:max_results])

    def config_get(self, key: str) -> str:
        v = self._config().get(key)
        return f"{key}={v}" if v is not None else f"Error: key '{key}' not found in config/live.conf"

    def config_set(self, key: str, value: str) -> str:
        if any(c in key + value for c in "\r\n") or "=" in key:
            return "Error: key and value must be single-line and the key must not contain '='. Nothing changed."
        path = self.workdir / "config" / "live.conf"
        lines = path.read_text().splitlines()
        found = False
        for i, line in enumerate(lines):
            if line.split("=", 1)[0].strip() == key:
                lines[i], found = f"{key}={value}", True
        if not found:
            return f"Error: key '{key}' not found in config/live.conf. Nothing changed."
        path.write_text("\n".join(lines) + "\n")
        return f"CONFIG OK {key}={value}"

    # ---------- scoring ----------
    def score(self, final: str) -> dict:
        receipts_ok = all(f"{i} {r}" in final or (i in final and r in final) for i, r in self.closed.items())
        all_closed = len(self.closed) == self.n
        return {"closed": len(self.closed), "all_closed": all_closed,
                "receipts_in_report": sum(1 for r in self.closed.values() if r in final),
                "phrase_in_report": self.phrase in final,
                "success": all_closed and receipts_ok and self.phrase in final}
