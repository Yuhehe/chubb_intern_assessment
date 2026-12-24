import json

import pytest
from pydantic import BaseModel, ConfigDict

from competesignal.config import LLMSettings
from competesignal.llm import LLMClient, LLMError, MissingCredentialsError

GOOD = '{"insurer": "Egg Tart Insurance Group", "premium": 10700}'


class Quote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    insurer: str
    premium: float | None


def make_client(tmp_path, model="anthropic/claude-opus-5-5", **changes):
    settings = {
        "read_model": model,
        "reread_model": model,
        "write_model": model,
        "reasoning_effort": "medium",
        "max_tokens": 4000,
        "timeout_seconds": 10,
        "max_retries": 2,
        "max_concurrency": 2,
        **changes,
    }
    return LLMClient(model, LLMSettings(**settings), tmp_path / "cache", tmp_path / "usage.jsonl")


def ask(client, content="a document"):
    return client.ask(task="test", item="a.txt", system="Read it.", content=content, schema=Quote)


def log(tmp_path):
    return [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]


def test_returns_checked_value_and_cost(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    result = ask(make_client(tmp_path))
    assert result.value == Quote(insurer="Egg Tart Insurance Group", premium=10700)
    # 1,000 input tokens at $4 and 100 output tokens at $20 per million
    assert result.cost_usd == pytest.approx(0.006)
    assert log(tmp_path)[0]["status"] == "ok"


def test_request_uses_native_structured_output(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    ask(make_client(tmp_path))
    request = fake_claude.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["effort"] == "medium"
    assert "tools" not in request
    assert "json_schema" in json.dumps(request.get("output_format") or request["output_config"])


def test_second_run_is_free(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    first = ask(make_client(tmp_path))
    second = ask(make_client(tmp_path))
    assert len(fake_claude.requests) == 1
    assert second.value == first.value
    assert second.cached and second.cost_usd == 0
    assert [row["status"] for row in log(tmp_path)] == ["ok", "cached"]


def test_cached_answers_need_no_key(fake_claude, tmp_path, monkeypatch):
    fake_claude.answer(GOOD)
    ask(make_client(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert ask(make_client(tmp_path)).cached


@pytest.mark.parametrize(
    "change", [{"model": "anthropic/claude-haiku-5-5"}, {"reasoning_effort": "low"}]
)
def test_changed_settings_are_not_served_from_cache(fake_claude, tmp_path, change):
    fake_claude.answer(GOOD)
    ask(make_client(tmp_path))
    assert not ask(make_client(tmp_path, **change)).cached


def test_changed_document_is_not_served_from_cache(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    client = make_client(tmp_path)
    ask(client)
    assert not ask(client, "another document").cached


def test_same_content_in_other_bytes_is_served_from_cache(fake_claude, tmp_path):
    """A scan becomes a picture, which another computer may pack into other bytes."""
    fake_claude.answer(GOOD)
    client = make_client(tmp_path)
    question = {"task": "test", "item": "a.pdf", "system": "Read it.", "schema": Quote}
    client.ask(**question, content="one way", cache_as="scan 1")
    assert client.ask(**question, content="another way", cache_as="scan 1").cached
    assert not client.ask(**question, content="another way", cache_as="scan 2").cached
    assert "another way" in json.dumps(fake_claude.requests[1])  # The model gets the content


def test_damaged_cache_file_is_replaced(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    client = make_client(tmp_path)
    ask(client)
    next((tmp_path / "cache").iterdir()).write_text("{half a fi")
    assert not ask(client).cached
    assert ask(client).cached


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("refusal", "refused"), ("max_tokens", "cut off")]
)
def test_refused_or_cut_off_answer_is_an_error(fake_claude, tmp_path, stop_reason, message):
    # The text is valid on purpose: the stop reason alone must be enough to reject it.
    fake_claude.answer(GOOD, stop_reason)
    with pytest.raises(LLMError, match=message):
        ask(make_client(tmp_path))
    assert len(fake_claude.requests) == 1
    assert not (tmp_path / "cache").exists()


def test_malformed_answer_is_retried(fake_claude, tmp_path):
    fake_claude.answer('{"insurer": "x"', "schema_enforcement_failed")
    fake_claude.answer(GOOD)
    assert ask(make_client(tmp_path)).value.premium == 10700
    assert [row["status"] for row in log(tmp_path)] == ["invalid", "ok"]
    # The failed answer was paid for, so its cost must be in the log.
    assert log(tmp_path)[0]["cost_usd"] > 0


def test_malformed_answers_end_in_an_error(fake_claude, tmp_path):
    fake_claude.answer('{"insurer": "x"}')
    with pytest.raises(LLMError, match="did not fit Quote"):
        ask(make_client(tmp_path))
    assert len(fake_claude.requests) == 3
    assert not (tmp_path / "cache").exists()


def test_temporary_error_is_retried(fake_claude, tmp_path):
    fake_claude.fail(529, "overloaded_error")
    fake_claude.fail(429, "rate_limit_error")
    fake_claude.answer(GOOD)
    assert ask(make_client(tmp_path)).value.premium == 10700
    assert len(fake_claude.requests) == 3


def test_rejected_key_is_not_retried(fake_claude, tmp_path):
    fake_claude.fail(401, "authentication_error")
    with pytest.raises(LLMError, match="AuthenticationError"):
        ask(make_client(tmp_path))
    assert len(fake_claude.requests) == 1


@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_blank_key_is_explained(fake_claude, tmp_path, monkeypatch, value):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    if value is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    with pytest.raises(MissingCredentialsError, match="Copy .env.example to .env"):
        ask(make_client(tmp_path))
    assert not fake_claude.requests


def test_unknown_price_is_not_reported_as_free(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    client = make_client(tmp_path, model="anthropic/claude-not-priced", reasoning_effort=None)
    assert ask(client).cost_usd is None


def test_one_failure_does_not_stop_the_others(fake_claude, tmp_path):
    fake_claude.answer(GOOD)
    client = make_client(tmp_path)

    def one(name):
        if name == "bad":
            raise LLMError("bad document")
        return ask(client, name).value.premium

    results = client.ask_many(["a", "bad", "b"], one)
    assert [item for item, _ in results] == ["a", "bad", "b"]
    assert results[0][1] == results[2][1] == 10700
    assert isinstance(results[1][1], LLMError)
