from types import SimpleNamespace
from typing import Any

import pytest
from perfume_recommender.llm import (
    AnthropicLLM,
    LLMError,
    Message,
    OpenAICompatibleLLM,
    from_env,
    parse_json,
)
from pydantic import BaseModel


class Pick(BaseModel):
    name: str
    score: int


def test_parse_json_handles_fences_and_extra_text() -> None:
    text = 'Sure! ```json\n{"name": "A", "score": 3}\n``` hope that helps'
    assert parse_json(text, Pick) == Pick(name="A", score=3)


def test_parse_json_rejects_non_json() -> None:
    with pytest.raises(ValueError):
        parse_json("no json here", Pick)


def test_from_env_picks_the_backend() -> None:
    claude = from_env({"ANTHROPIC_API_KEY": "x", "LLM_PROVIDER": "anthropic"})
    assert isinstance(claude, AnthropicLLM)
    assert claude.model == "claude-opus-5-5"

    local = from_env(
        {
            "LLM_PROVIDER": "openai_compatible",
            "LLM_MODEL": "llama3",
            "LLM_BASE_URL": "http://h:1/v1",
        }
    )
    assert isinstance(local, OpenAICompatibleLLM)
    assert local.model == "llama3"
    assert "http://h:1/v1" in local.name


def test_from_env_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError):
        from_env({"LLM_PROVIDER": "nope"})


class FakeCompletions:
    """Stands in for client.chat.completions; replies from a list."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.sent: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        text = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def local_with(replies: list[str]) -> tuple[OpenAICompatibleLLM, FakeCompletions]:
    llm = OpenAICompatibleLLM("m", base_url="http://localhost:1/v1")
    fake = FakeCompletions(replies)
    llm.__dict__["client"] = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return llm, fake


def test_local_structured_retries_once_on_bad_json() -> None:
    llm, fake = local_with(["oops", '{"name": "B", "score": 1}'])
    assert llm.structured("sys", [Message("user", "hi")], Pick) == Pick(name="B", score=1)
    assert len(fake.sent) == 2
    assert fake.sent[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert fake.sent[0]["response_format"]["type"] == "json_schema"


def test_local_structured_gives_up_after_retry() -> None:
    llm, _ = local_with(["oops", "still bad"])
    with pytest.raises(LLMError):
        llm.structured("sys", [Message("user", "hi")], Pick)


def test_local_complete_returns_text() -> None:
    llm, fake = local_with(["  hello  "])
    assert llm.complete("sys", [Message("user", "hi")]) == "hello"
    assert "response_format" not in fake.sent[0]
