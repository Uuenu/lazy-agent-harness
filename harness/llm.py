"""HTTP client for an OpenAI-compatible /chat/completions endpoint.

Responsibilities: timeouts, retries with backoff+jitter for transient failures,
classification of non-retryable failures. Nothing here ever writes into the
model's context: infrastructure errors become exceptions for the loop.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests


class LLMError(Exception):
    """Infrastructure failure that survived retries. Never shown to the model."""


class LLMAuthError(LLMError):
    """401/403: retrying is pointless, the run must stop."""


class LLMContextOverflow(LLMError):
    """The request does not fit the context window (HTTP 400 of a known shape)."""


_OVERFLOW_MARKERS = (
    "context length", "context_length", "maximum context", "too many tokens",
    "prompt is too long", "context window", "reduce the length",
)


def is_overflow_message(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in _OVERFLOW_MARKERS)


@dataclass
class HTTPResult:
    status: int
    body: str
    headers: dict = field(default_factory=dict)


# A transport takes (url, payload_bytes, headers, timeout) and returns HTTPResult
# or raises requests.ConnectionError / requests.Timeout. Injectable for tests and the mock.
Transport = Callable[[str, bytes, dict, tuple], HTTPResult]


def requests_transport(url: str, data: bytes, headers: dict, timeout: tuple) -> HTTPResult:
    r = requests.post(url, data=data, headers=headers, timeout=timeout)
    return HTTPResult(r.status_code, r.text, dict(r.headers))


def serialize(payload: dict) -> bytes:
    """Deterministic serialization: same payload -> same bytes. Key order is the
    insertion order we control; no sort, so 'tools' stays before 'messages'."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


class LLMClient:
    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(self, base_url: str, api_key: str, model: str, *,
                 transport: Transport = requests_transport,
                 timeout: tuple = (10.0, 300.0), max_retries: int = 5,
                 backoff_base: float = 1.0, backoff_cap: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.transport = transport
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.retries_done = 0  # for metrics

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_cap)
            except ValueError:
                pass
        # full jitter: uniform(0, min(cap, base * 2^attempt))
        return self.rng.uniform(0, min(self.backoff_cap, self.backoff_base * 2 ** attempt))

    def complete(self, payload: dict) -> dict:
        """POST payload, return parsed JSON response. Raises LLMError subclasses."""
        body = serialize(payload)
        last = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                res = self.transport(self.url, body, self._headers(), self.timeout)
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError, requests.exceptions.ContentDecodingError) as e:
                last = f"{type(e).__name__}: {e}"
                retry_after = None
            else:
                if res.status == 200:
                    try:
                        data = json.loads(res.body)
                        data["choices"][0]["message"]
                        return data
                    except (ValueError, KeyError, IndexError, TypeError):
                        last = f"malformed 200 response: {res.body[:200]!r}"
                        retry_after = None
                elif res.status in (401, 403):
                    raise LLMAuthError(f"HTTP {res.status}: {res.body[:200]}")
                elif res.status in (400, 413) and is_overflow_message(res.body):
                    raise LLMContextOverflow(f"HTTP {res.status}: {res.body[:300]}")
                elif res.status in self.RETRY_STATUS or res.status >= 500:   # incl. Anthropic 529 Overloaded
                    last = f"HTTP {res.status}: {res.body[:200]}"
                    retry_after = res.headers.get("Retry-After") or res.headers.get("retry-after")
                else:
                    raise LLMError(f"HTTP {res.status}: {res.body[:300]}")
            if attempt < self.max_retries:
                self.retries_done += 1
                self.sleep(self._delay(attempt, retry_after))
        raise LLMError(f"giving up after {self.max_retries + 1} attempts: {last}")
