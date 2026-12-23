import pytest
import requests

from harness.llm import HTTPResult, LLMAuthError, LLMClient, LLMContextOverflow, LLMError

OK = '{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3}}'


def client(seq, **kw):
    calls, sleeps = [], []

    def transport(url, data, headers, timeout):
        calls.append(timeout)
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    c = LLMClient("http://x/v1", "k", "m", transport=transport, sleep=sleeps.append, **kw)
    return c, calls, sleeps


def test_retries_429_and_5xx_then_succeeds():
    c, calls, sleeps = client([HTTPResult(429, "slow down", {"Retry-After": "2"}), HTTPResult(503, "busy"),
                               HTTPResult(200, OK)])
    assert c.complete({})["choices"][0]["message"]["content"] == "hi"
    assert len(calls) == 3 and sleeps[0] == 2.0 and len(sleeps) == 2


def test_retries_network_errors():
    c, calls, _ = client([requests.ConnectionError("reset"), requests.Timeout("t"), HTTPResult(200, OK)])
    c.complete({})
    assert len(calls) == 3


def test_explicit_timeout_is_passed():
    c, calls, _ = client([HTTPResult(200, OK)])
    c.complete({})
    assert calls[0] == (10.0, 300.0)


def test_auth_error_is_not_retried():
    c, calls, _ = client([HTTPResult(401, "bad key"), HTTPResult(200, OK)])
    with pytest.raises(LLMAuthError):
        c.complete({})
    assert len(calls) == 1


def test_context_overflow_is_classified():
    c, _, _ = client([HTTPResult(400, '{"error":"This model\'s maximum context length is 32768 tokens"}')])
    with pytest.raises(LLMContextOverflow):
        c.complete({})


def test_gives_up_after_max_retries():
    c, calls, _ = client([HTTPResult(500, "x")] * 3, max_retries=2)
    with pytest.raises(LLMError):
        c.complete({})
    assert len(calls) == 3


def test_backoff_is_bounded_and_jittered():
    c, _, _ = client([], backoff_base=1, backoff_cap=4)
    ds = [c._delay(a, None) for a in range(10)]
    assert all(0 <= d <= 4 for d in ds) and len(set(ds)) > 1


def test_retries_any_5xx_including_529_overloaded():
    c, calls, _ = client([HTTPResult(529, '{"type":"overloaded_error"}'), HTTPResult(200, OK)])
    c.complete({})
    assert len(calls) == 2


def test_retries_broken_stream_errors():
    c, calls, _ = client([requests.exceptions.ChunkedEncodingError("cut"),
                          requests.exceptions.ContentDecodingError("gzip"), HTTPResult(200, OK)])
    c.complete({})
    assert len(calls) == 3
