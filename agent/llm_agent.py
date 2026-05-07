from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from agent.parser import parse_agent_response
from agent.prompts import build_agent_prompt
from tracking import log_prompt_response

DEFAULT_MODEL = "gpt-4.1-mini"
HOLD_ACTION = {"type": "hold"}


@dataclass(frozen=True)
class AgentDecision:
    """One agent action decision plus diagnostic context."""

    action: dict[str, object]
    raw_response: str | None = None
    thought: str | None = None
    error: str | None = None


class LLMAgent:
    """Minimal OpenAI-backed planner wrapper."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key

    def choose_action(self, observation: dict[str, object]) -> AgentDecision:
        """Build a prompt, call the model, and return a parsed action."""
        load_dotenv()

        api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if _is_missing_api_key(api_key):
            return _fallback("OPENAI_API_KEY is missing.")

        model = self.model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        prompt = build_agent_prompt(observation)

        try:
            response = OpenAI(api_key=api_key).responses.create(
                model=model,
                input=prompt,
            )
        except Exception as exc:
            log_prompt_response(prompt=prompt, response=None, error=str(exc))
            return _fallback(f"OpenAI request failed: {exc}")

        raw_response = getattr(response, "output_text", None)
        if not isinstance(raw_response, str) or not raw_response.strip():
            log_prompt_response(
                prompt=prompt,
                response=None,
                error="OpenAI response did not include text output.",
            )
            return _fallback("OpenAI response did not include text output.")

        log_prompt_response(prompt=prompt, response=raw_response)
        parsed = parse_agent_response(raw_response)
        if not parsed.ok or parsed.action is None:
            return AgentDecision(
                action=dict(HOLD_ACTION),
                raw_response=raw_response,
                thought=parsed.thought,
                error=parsed.error or "Model response could not be parsed.",
            )

        return AgentDecision(
            action=parsed.action,
            raw_response=raw_response,
            thought=parsed.thought,
            error=None,
        )


def _is_missing_api_key(api_key: str | None) -> bool:
    return api_key is None or api_key.strip() in {"", "replace_me"}


def _fallback(error: str) -> AgentDecision:
    return AgentDecision(
        action=dict(HOLD_ACTION),
        raw_response=None,
        thought=None,
        error=error,
    )
