import json
import os
import time

import pytest
import requests

from conftest import JOSE, ScriptedLLM, say
from txn_pipeline.config import Config, load_env_file
from txn_pipeline.llm import CircuitBreaker, LLMUnavailable, OpenRouterClient

OK = {"choices": [{"message": {"content": "<think>hmm</think>Hi", "tool_calls": [
    {"id": "1", "function": {"name": "t", "arguments": "{}"}}]}}], "usage": {"total_tokens": 9}}


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, chunk_delay=0.0):
        self.status_code, self.headers, self._delay = status, headers or {}, chunk_delay
        self._body = json.dumps(body if body is not None else OK).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, _):
        for i in range(0, len(self._body), 20):
            time.sleep(self._delay)
            yield self._body[i:i + 20]


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.models, self.calls = list(responses), [], []

    def post(self, url, **kwargs):
        self.models.append(kwargs["json"]["model"])
        self.calls.append(kwargs)
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return response


def client(*responses, **overrides):
    http, sleeps = FakeSession(*responses), []
    config = Config(**{"api_key": "test-key", "models": ("a", "b"), **overrides})
    return OpenRouterClient(config, http, sleeps.append), http, sleeps


def ask(llm, seconds=30):
    return llm.chat([{"role": "user", "content": "x"}], [], 100, time.monotonic() + seconds)


def test_success_strips_reasoning_and_parses_calls():
    llm, http, _ = client(FakeResponse())
    reply = ask(llm)
    assert (reply.text, reply.tool_calls[0].name, reply.total_tokens) == ("Hi", "t", 9)
    assert http.calls[0]["headers"]["Authorization"] == "Bearer test-key"


def test_rate_limit_backs_off_then_uses_second_model():
    llm, http, sleeps = client(FakeResponse(429), FakeResponse(429), FakeResponse())
    assert ask(llm).text == "Hi"
    assert http.models == ["a", "a", "b"] and len(sleeps) == 1


def test_backoff_grows():
    llm, _, sleeps = client(FakeResponse(503), attempts_per_model=3, models=("a",))
    with pytest.raises(LLMUnavailable):
        ask(llm)
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] >= 0.5


def test_withdrawn_model_is_skipped_without_retry():
    llm, http, sleeps = client(FakeResponse(404), FakeResponse())
    assert ask(llm).text == "Hi" and http.models == ["a", "b"] and sleeps == []


def test_bad_key_stops_immediately():
    llm, http, _ = client(FakeResponse(401))
    with pytest.raises(LLMUnavailable, match="auth"):
        ask(llm)
    assert len(http.models) == 1


@pytest.mark.parametrize("bad", [FakeResponse(body={"error": {"code": 502}}), FakeResponse(body={"choices": []}),
                                 FakeResponse(body=[]), requests.ConnectionError(), requests.Timeout()])
def test_bad_replies_are_retried(bad):
    llm, _, _ = client(bad, FakeResponse())
    assert ask(llm).text == "Hi"


def test_slow_drip_hits_the_wall_clock_timeout():
    llm, _, _ = client(FakeResponse(chunk_delay=0.03), llm_timeout_s=0.1, models=("a",), attempts_per_model=1)
    started = time.monotonic()
    with pytest.raises(LLMUnavailable, match="a: timeout"):
        ask(llm)
    assert time.monotonic() - started < 0.4


def test_no_key_and_past_deadline():
    with pytest.raises(LLMUnavailable, match="no_api_key"):
        ask(client(FakeResponse(), api_key="")[0])
    with pytest.raises(LLMUnavailable, match="deadline"):
        ask(client(FakeResponse())[0], seconds=-1)


def test_key_is_not_in_config_repr():
    assert "sekret" not in repr(Config(api_key="sekret"))


def test_breaker_cycle():
    now = [0.0]
    breaker = CircuitBreaker(2, 60, clock=lambda: now[0])
    breaker.record(False), breaker.record(True), breaker.record(False)
    assert breaker.state == "closed"  # only consecutive failures count
    breaker.record(False)
    assert breaker.state == "open" and not breaker.allow()
    now[0] = 60
    assert breaker.allow() and not breaker.allow()  # a single trial
    breaker.record(False)
    assert breaker.state == "open"
    now[0] = 120
    assert breaker.allow()
    breaker.record(True)
    assert breaker.state == "closed"


def test_outage_gives_statistics_then_opens_the_breaker(make):
    llm = ScriptedLLM(LLMUnavailable("down"))
    pipeline = make(llm=llm, breaker_threshold=2)
    for _ in range(3):
        result = pipeline.run(JOSE, "Am I saving money?")
        assert "$17,276" in result["response"] and len(result["visualizations"]) == 1
        assert result["data_summary"]["answered_by"] == "fallback"
    assert "circuit_open" in result["guardrail_flags"] and len(llm.seen) == 2


def test_failure_reason_is_reported(make, tmp_path):
    llm, _, _ = client(FakeResponse(429), FakeResponse(429), FakeResponse(404))
    result = make(llm=llm).run(JOSE, "Am I saving money?")
    assert result["data_summary"]["llm_error"] == "a: http_429; b: http_404"
    assert "a: http_429" in (tmp_path / "audit.jsonl").read_text()


def test_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLA_SET", "shell")
    monkeypatch.setenv("VOLA_NEW", "")  # blank counts as unset
    (tmp_path / ".env").write_text("# note = x\nVOLA_SET=file\nVOLA_NEW= 'a=b'\n")
    load_env_file(tmp_path / ".env")
    assert os.environ["VOLA_NEW"] == "a=b" and os.environ["VOLA_SET"] == "shell"
    load_env_file(tmp_path / "missing")


def test_success_closes_the_count(make):
    pipeline = make(LLMUnavailable("down"), say("All good."), LLMUnavailable("down"), breaker_threshold=2)
    for _ in range(3):
        pipeline.run(JOSE, "Am I saving money?")
    assert pipeline.breaker.state == "closed"
