"""bash execution, output limiting, argument validation.

Tool *errors* are returned as text for the model (it can react to them);
nothing here raises into the loop for a model-caused problem.
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

SECRET_ENV_RE = re.compile(r"(^LLM_)|KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)


@dataclass
class ToolOutcome:
    content: str
    ok: bool = True
    executed: str = "yes"  # "yes" | "no" | "unknown"


ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "TMPDIR", "USER", "LOGNAME", "SHELL")


def scrubbed_env(base: dict | None = None, home: Path | None = None) -> dict:
    """Child environment for model-written commands.

    An allowlist, not a denylist: an unknown variable (DATABASE_URL with a password, a cloud
    session) is dropped by default. With `home`, HOME and XDG dirs point to an empty directory,
    so CLIs that keep credentials under ~ (ant, gh, git, aws, ssh) find none. This is not a
    sandbox: absolute paths stay readable. Run untrusted tasks in a container or VM."""
    base = dict(os.environ if base is None else base)
    env = {k: v for k, v in base.items() if (k in ENV_ALLOW or k.startswith("LC_")) and not SECRET_ENV_RE.search(k)}
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_CACHE_HOME=str(home / ".cache"),
                   XDG_DATA_HOME=str(home / ".local" / "share"), GIT_CONFIG_NOSYSTEM="1",
                   GIT_TERMINAL_PROMPT="0", GIT_CONFIG_GLOBAL=str(home / ".gitconfig"))
    return env


def redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "[REDACTED]")
    return text


def decode_output(raw: bytes) -> str:
    if b"\x00" in raw[:8192]:
        return f"[binary output, {len(raw)} bytes, not shown]"
    return raw.decode("utf-8", errors="replace")


def limit_output(text: str, limit: int, spill_dir: Path | None, label: str = "out") -> str:
    """Keep head and tail; save the full text to a file the model can grep."""
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.6)]
    tail = text[-int(limit * 0.3):]
    where = ""
    if spill_dir is not None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:10]
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40] or "out"   # label may come from the model
        path = spill_dir / f"{safe}-{digest}.txt"
        path.write_text(text, encoding="utf-8")
        where = f" Full output: {path} (use grep/sed on it)."
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n\n[... {omitted} chars omitted of {len(text)}.{where}]\n\n{tail}"


class _CappedReader:
    """Drains a pipe in a thread, keeping only the first `head` and last `tail` bytes:
    `yes` or `cat /dev/urandom` must not eat the harness's memory before the timeout."""

    def __init__(self, pipe, head: int, tail: int):
        self.head, self.tail_cap = bytearray(), tail
        self.tail, self.total, self.head_cap = bytearray(), 0, head
        self.t = threading.Thread(target=self._run, args=(pipe,), daemon=True)
        self.t.start()

    def _run(self, pipe):
        for chunk in iter(lambda: pipe.read(65536), b""):
            self.total += len(chunk)
            room = self.head_cap - len(self.head)
            if room > 0:
                self.head += chunk[:room]
                chunk = chunk[room:]
            if chunk:
                self.tail = (self.tail + chunk)[-self.tail_cap:]
        pipe.close()

    def text(self) -> str:
        self.t.join(timeout=5)
        dropped = self.total - len(self.head) - len(self.tail)
        if dropped <= 0:
            return decode_output(bytes(self.head + self.tail))
        return (decode_output(bytes(self.head)) + f"\n[... {dropped} bytes not captured ...]\n"
                + decode_output(bytes(self.tail)))


def run_bash(command: str, *, cwd: Path, timeout: float = 120, env: dict | None = None,
             capture_head: int = 4_000_000, capture_tail: int = 1_000_000) -> ToolOutcome:
    """Run via explicit `bash -c` in a new process group; on timeout kill the whole group.
    Output is captured with a memory cap (head + tail)."""
    proc = subprocess.Popen(["bash", "-c", command], cwd=str(cwd), env=env if env is not None else scrubbed_env(),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    out_r = _CappedReader(proc.stdout, capture_head, capture_tail)
    err_r = _CappedReader(proc.stderr, capture_head // 4, capture_tail // 4)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        out, err = out_r.text(), err_r.text()
        text = out + (f"\nSTDERR:\n{err}" if err else "")
        return ToolOutcome(
            f"Command timed out after {timeout:g}s; its process group was killed. "
            f"It may have partially run: check state before re-running.\nPartial output:\n{text}",
            ok=False, executed="unknown")
    out, err = out_r.text(), err_r.text()
    text = out + (f"\nSTDERR:\n{err}" if err else "")
    return ToolOutcome(f"Exit code: {proc.returncode}\n{text}", ok=proc.returncode == 0)


# ---------- argument validation (a small JSON-schema subset) ----------

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def _coerce(value, typ):
    """Unambiguous coercions only: "5"->5, "2.5"->2.5, "true"->True, 5->"5"."""
    if typ == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value.strip()), True
    if typ == "integer" and isinstance(value, float) and value.is_integer():
        return int(value), True
    if typ == "number" and isinstance(value, str):
        try:
            return float(value.strip()) if "." in value else int(value.strip()), True
        except ValueError:
            return value, False
    if typ == "boolean" and isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true", True
    if typ == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value), True
    return value, False


def _type_ok(value, typ) -> bool:
    if typ in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES.get(typ, object))


def validate_args(args, schema: dict) -> tuple[dict, list[str]]:
    """Return (possibly coerced args, list of errors). Empty errors == valid."""
    if not isinstance(args, dict):
        return {}, [f"arguments must be a JSON object, got {type(args).__name__}"]
    props = schema.get("properties", {})
    errors, out = [], dict(args)
    for req in schema.get("required", []):
        if req not in out:
            errors.append(f"missing required argument '{req}'")
    if schema.get("additionalProperties") is False:
        for k in out:
            if k not in props:
                errors.append(f"unknown argument '{k}' (allowed: {', '.join(sorted(props)) or 'none'})")
    for k, spec in props.items():
        if k not in out:
            continue
        typ = spec.get("type")
        if typ and not _type_ok(out[k], typ):
            new, changed = _coerce(out[k], typ)
            if changed and _type_ok(new, typ):
                out[k] = new
            else:
                errors.append(f"argument '{k}' must be {typ}, got {type(out[k]).__name__}")
                continue
        if "enum" in spec and out[k] not in spec["enum"]:
            errors.append(f"argument '{k}' must be one of {spec['enum']}")
    return out, errors
