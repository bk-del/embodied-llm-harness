from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from agent.parser import parse_agent_response
from agent.prompts import build_agent_prompt
from strategies.navigation import Navigation, navigation_prompt
from tracking_logger import log_prompt, log_prompt_output

DEFAULT_MODEL = "gpt-5.4-mini"
OPENAI_REQUEST_ATTEMPTS = 3
OPENAI_RETRY_DELAY_SECONDS = 0.75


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
        self.call_limit = 3

    def choose_action(
        self, observation: dict[str, object], navigation: Navigation | None = None
    ) -> AgentDecision:
        self.calls = 0
        while True:
            self.calls += 1
            decision = self._request(observation, navigation)
            if isinstance(decision, AgentDecision):
                return decision
            assert navigation is not None
            queries = observation["queries"]
            assert isinstance(queries, list)
            queries.append({"request": decision, "result": navigation.query(decision)})

    def _request(
        self, observation: dict[str, object], navigation: Navigation | None
    ) -> AgentDecision | dict[str, object]:
        """Build a prompt, call the model, and return a parsed action."""
        load_dotenv()

        model = self.model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        prompt = (
            build_agent_prompt(observation)
            if navigation is None or navigation.name == "assisted_polar"
            else navigation_prompt(observation, allow_queries=self.calls < self.call_limit)
        )
        prompt_id = log_prompt(model=model, prompt=prompt, observation=observation)

        api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if _is_missing_api_key(api_key):
            decision = _fallback(observation, "OPENAI_API_KEY is missing.")
            _log_decision(prompt_id=prompt_id, model=model, decision=decision)
            return decision

        client = OpenAI(api_key=api_key)
        try:
            response = _create_response_with_retries(
                client=client,
                model=model,
                prompt=prompt,
            )
        except Exception as exc:
            decision = _fallback(
                observation,
                f"OpenAI request failed after {OPENAI_REQUEST_ATTEMPTS} attempts: "
                f"{_format_openai_error(exc)}",
            )
            _log_decision(prompt_id=prompt_id, model=model, decision=decision)
            return decision

        raw_response = getattr(response, "output_text", None)
        if not isinstance(raw_response, str) or not raw_response.strip():
            decision = _fallback(observation, "OpenAI response did not include text output.")
            _log_decision(prompt_id=prompt_id, model=model, decision=decision)
            return decision

        if navigation and navigation.name == "tool_agent" and self.calls < self.call_limit:
            try:
                request = json.loads(raw_response)
            except ValueError:
                request = None
            if isinstance(request, dict) and "tool" in request and "action" not in request:
                log_prompt_output(
                    prompt_id=prompt_id,
                    model=model,
                    raw_response=raw_response,
                    thought=None,
                    action=None,
                    error=None,
                )
                return request

        parsed = parse_agent_response(raw_response)
        if not parsed.ok or parsed.action is None:
            decision = AgentDecision(
                action=_fallback_action(observation),
                raw_response=raw_response,
                thought=parsed.thought,
                error=parsed.error or "Model response could not be parsed.",
            )
            _log_decision(prompt_id=prompt_id, model=model, decision=decision)
            return decision

        decision = AgentDecision(
            action=parsed.action,
            raw_response=raw_response,
            thought=parsed.thought,
            error=None,
        )
        _log_decision(prompt_id=prompt_id, model=model, decision=decision)
        return decision


def _is_missing_api_key(api_key: str | None) -> bool:
    return api_key is None or api_key.strip() in {"", "replace_me"}


def _create_response_with_retries(
    *,
    client: OpenAI,
    model: str,
    prompt: str,
) -> object:
    last_exception: Exception | None = None
    for attempt in range(1, OPENAI_REQUEST_ATTEMPTS + 1):
        try:
            return client.responses.create(
                model=model,
                input=prompt,
            )
        except Exception as exc:
            last_exception = exc
            if attempt >= OPENAI_REQUEST_ATTEMPTS or not _is_retryable_openai_error(exc):
                raise
            time.sleep(OPENAI_RETRY_DELAY_SECONDS * attempt)

    assert last_exception is not None
    raise last_exception


def _is_retryable_openai_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {408, 409, 429}:
        return True
    if isinstance(status_code, int) and status_code >= 500:
        return True
    body = getattr(exc, "body", None)
    if status_code == 404 and (body is None or body == ""):
        return True
    return False


def _format_openai_error(exc: Exception) -> str:
    details = [str(exc).strip() or exc.__class__.__name__]
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        details.append(f"status_code={status_code}")

    error_body = getattr(exc, "body", None)
    if error_body is not None:
        details.append(f"body={error_body!r}")

    error_code = getattr(exc, "code", None)
    if error_code is not None:
        details.append(f"code={error_code!r}")

    return " | ".join(details)


def _fallback(observation: dict[str, object], error: str) -> AgentDecision:
    return AgentDecision(
        action=_fallback_action(observation),
        raw_response=None,
        thought=None,
        error=error,
    )


def _fallback_action(observation: dict[str, object]) -> dict[str, object]:
    available_actions = observation.get("available_actions")
    if not isinstance(available_actions, dict):
        return {"type": "move", "dx": 0.0, "dy": 0.0}

    action_types = available_actions.get("action_types")
    if not isinstance(action_types, list):
        return {"type": "move", "dx": 0.0, "dy": 0.0}

    if "move" in action_types:
        return {"type": "move", "dx": 0.0, "dy": 0.0}
    if "orient_gripper" in action_types:
        return {"type": "orient_gripper"}
    if "close_gripper" in action_types:
        return {"type": "close_gripper"}
    if "open_gripper" in action_types:
        return {"type": "open_gripper"}

    return {"type": "move", "dx": 0.0, "dy": 0.0}


def _log_decision(*, prompt_id: str, model: str, decision: AgentDecision) -> None:
    log_prompt_output(
        prompt_id=prompt_id,
        model=model,
        raw_response=decision.raw_response,
        thought=decision.thought,
        action=decision.action,
        error=decision.error,
    )
