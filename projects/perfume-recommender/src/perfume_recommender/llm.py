"""
The chat model, behind one small interface so it can be swapped.

Two backends:

    anthropic          Claude through the Anthropic API (needs ANTHROPIC_API_KEY).
    openai_compatible  Any server that speaks the OpenAI chat API: Ollama,
                       LM Studio, llama.cpp, vLLM. This is the local-LLM path.

Pick one with environment variables (or a .env file you load yourself):

    LLM_PROVIDER   anthropic | openai_compatible     (default: anthropic)
    LLM_MODEL      e.g. claude-opus-5-5, or qwen3:14b for Ollama
    LLM_BASE_URL   local server, e.g. http://localhost:11434/v1 (Ollama)
    LLM_API_KEY    only if your local server wants one (default: "local")
    LLM_EFFORT     Claude only: low | medium | high (default: medium)

The rest of the code only calls `complete` and `structured`, so prompts stay
plain text with no provider-only features.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "openai_compatible": "qwen3:14b",
}
DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama
MAX_TOKENS = 4096


class LLMError(RuntimeError):
    """The model gave no usable answer (refused, cut off, or bad JSON twice)."""


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str


class LLM(Protocol):
    """What the concierge needs from a chat model."""

    name: str

    def complete(self, system: str, messages: list[Message]) -> str:
        """Plain text answer."""
        ...

    def structured[T: BaseModel](self, system: str, messages: list[Message], schema: type[T]) -> T:
        """Answer parsed into `schema`. Raises LLMError if it can't be."""
        ...


# --------------------------------------------------------------------------
# Claude
# --------------------------------------------------------------------------


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODELS["anthropic"], effort: str = "medium") -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.name = f"anthropic:{model}"

    def _params(self, system: str, messages: list[Message]) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "output_config": {"effort": self.effort},
        }

    def complete(self, system: str, messages: list[Message]) -> str:
        response = self.client.messages.create(**self._params(system, messages))
        if response.stop_reason == "refusal":
            raise LLMError("the model declined this request")
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def structured[T: BaseModel](self, system: str, messages: list[Message], schema: type[T]) -> T:
        response = self.client.messages.parse(
            **self._params(system, messages), output_format=schema
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise LLMError(f"no valid {schema.__name__} (stop reason: {response.stop_reason})")
        return schema.model_validate(response.parsed_output)


# --------------------------------------------------------------------------
# Local models (OpenAI-compatible servers)
# --------------------------------------------------------------------------


def parse_json[T: BaseModel](text: str, schema: type[T]) -> T:
    """Parse a model's JSON answer. Tolerates ```json fences and text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the answer")
    return schema.model_validate(json.loads(text[start : end + 1]))


class OpenAICompatibleLLM:
    def __init__(
        self,
        model: str = DEFAULT_MODELS["openai_compatible"],
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "local",
    ) -> None:
        import openai

        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.name = f"local:{model}@{base_url}"

    def _chat(
        self, system: str, messages: list[Message], response_format: dict[str, Any] | None
    ) -> str:
        chat = [{"role": "system", "content": system}]
        chat += [{"role": m.role, "content": m.content} for m in messages]
        params: dict[str, Any] = {"model": self.model, "messages": chat, "max_tokens": MAX_TOKENS}
        if response_format is not None:
            params["response_format"] = response_format
        response = self.client.chat.completions.create(**params)
        return (response.choices[0].message.content or "").strip()

    def complete(self, system: str, messages: list[Message]) -> str:
        return self._chat(system, messages, None)

    def structured[T: BaseModel](self, system: str, messages: list[Message], schema: type[T]) -> T:
        # Ollama, LM Studio and vLLM accept a JSON schema here. Small models
        # still slip sometimes, so check the answer and retry once with the error.
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        text = self._chat(system, messages, response_format)
        try:
            return parse_json(text, schema)
        except (ValueError, ValidationError) as first_error:
            retry = [
                *messages,
                Message("assistant", text),
                Message(
                    "user",
                    f"That was not valid JSON for the schema: {first_error}. "
                    "Reply with only the corrected JSON object.",
                ),
            ]
            text = self._chat(system, retry, response_format)
            try:
                return parse_json(text, schema)
            except (ValueError, ValidationError) as error:
                raise LLMError(f"no valid {schema.__name__} after a retry: {error}") from error


# --------------------------------------------------------------------------
# Choosing one
# --------------------------------------------------------------------------


def from_env(env: dict[str, str] | None = None) -> LLM:
    """Build the model named by LLM_PROVIDER / LLM_MODEL / LLM_BASE_URL."""
    env = dict(os.environ) if env is None else env
    provider = env.get("LLM_PROVIDER", "anthropic")
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, not {provider!r}")
    model = env.get("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "anthropic":
        return AnthropicLLM(model, effort=env.get("LLM_EFFORT", "medium"))
    return OpenAICompatibleLLM(
        model,
        base_url=env.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=env.get("LLM_API_KEY", "local"),
    )
