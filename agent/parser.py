from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

ALLOWED_ACTION_TYPES = {
    "move",
    "scan",
    "open_gripper",
    "close_gripper",
    "orient_gripper",
    "hold",
}

SCAN_DIRECTIONS = {
    "up",
    "down",
    "left",
    "right",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
}


@dataclass(frozen=True)
class ParsedAgentAction:
    """Result of parsing an LLM response into one harness action."""

    ok: bool
    raw_text: str
    thought: str | None = None
    action: dict[str, object] | None = None
    error: str | None = None


def parse_agent_response(raw_text: str) -> ParsedAgentAction:
    """Parse raw LLM text into a validated action dictionary."""
    if not raw_text.strip():
        return _failure(raw_text, "Model response was empty.")

    last_error = "No JSON payload found."
    for candidate in _candidate_json_strings(raw_text):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = f"JSON decode failed: {exc.msg}"
            continue

        result = _parse_payload(raw_text, payload)
        if result.ok:
            return result
        last_error = result.error or last_error

    return _failure(raw_text, last_error)


def _candidate_json_strings(raw_text: str) -> Iterable[str]:
    """Yield plain JSON first, then any fenced JSON payloads."""
    stripped = raw_text.strip()
    if stripped:
        yield stripped

    for match in _JSON_FENCE_RE.finditer(raw_text):
        fenced_payload = match.group(1).strip()
        if fenced_payload:
            yield fenced_payload


def _parse_payload(raw_text: str, payload: object) -> ParsedAgentAction:
    """Validate the parsed JSON payload shape."""
    if not isinstance(payload, dict):
        return _failure(raw_text, "Parsed JSON root must be an object.")

    thought = payload.get("thought")
    if not isinstance(thought, str):
        return _failure(raw_text, "Field 'thought' must be a string.")

    action = payload.get("action")
    if not isinstance(action, dict):
        return _failure(raw_text, "Field 'action' must be an object.")

    action_error = _validate_action(action)
    if action_error is not None:
        return _failure(raw_text, action_error)

    return ParsedAgentAction(
        ok=True,
        raw_text=raw_text,
        thought=thought,
        action=dict(action),
        error=None,
    )


def _validate_action(action: dict[object, object]) -> str | None:
    """Return an error string if the action does not match the agent contract."""
    action_type = action.get("type")
    if not isinstance(action_type, str):
        return "Action must include a string 'type' field."
    if action_type not in ALLOWED_ACTION_TYPES:
        return f"Unsupported action type: {action_type!r}."

    if action_type == "move":
        return _validate_move(action)
    if action_type == "scan":
        return _validate_scan(action)
    if len(action) != 1:
        return f"Action {action_type!r} does not accept extra fields."
    return None


def _validate_move(action: dict[object, object]) -> str | None:
    if set(action) != {"type", "dx", "dy"}:
        return "Move action must include only 'type', 'dx', and 'dy'."

    for field in ("dx", "dy"):
        value = action.get(field)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return f"Move field {field!r} must be numeric."
        if not math.isfinite(float(value)):
            return f"Move field {field!r} must be finite."

    return None


def _validate_scan(action: dict[object, object]) -> str | None:
    if set(action) != {"type", "direction"}:
        return "Scan action must include only 'type' and 'direction'."

    direction = action.get("direction")
    if not isinstance(direction, str):
        return "Scan field 'direction' must be a string."
    if direction not in SCAN_DIRECTIONS:
        return f"Unsupported scan direction: {direction!r}."

    return None


def _failure(raw_text: str, error: str) -> ParsedAgentAction:
    """Build a failed parse result."""
    return ParsedAgentAction(
        ok=False,
        raw_text=raw_text,
        thought=None,
        action=None,
        error=error,
    )
