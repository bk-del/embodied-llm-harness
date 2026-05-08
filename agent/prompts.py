from __future__ import annotations

import json
from collections.abc import Callable
from textwrap import dedent

InstructionBuilder = Callable[[], str]

_STAGE_INSTRUCTIONS: dict[str, InstructionBuilder] = {
    "search": lambda: _search_instructions(),
    "approach_object": lambda: _approach_object_instructions(),
    "grasp": lambda: _grasp_instructions(),
    "transport": lambda: _transport_instructions(),
    "release": lambda: _release_instructions(),
    "success": lambda: _hold_instructions(),
    "failure": lambda: _hold_instructions(),
}


def build_agent_prompt(observation: dict[str, object]) -> str:
    """Build a stage-routed prompt for one LLM planning step."""
    stage = _get_stage(observation)
    if stage in {"search", "transport"} and _is_stuck(observation):
        stage_instructions = _recovery_search_instructions()
    else:
        stage_instructions = _STAGE_INSTRUCTIONS.get(stage, _hold_instructions)()

    return _base_prompt(observation, stage_instructions)


def _base_prompt(observation: dict[str, object], stage_instructions: str) -> str:
    observation_json = json.dumps(observation, indent=2, sort_keys=True)

    return dedent(f"""
        You are the high-level planner for a fixed-base 2D robot arm.

        Mission:
        Find the object and the green drop zone. Pick up the object and place it
        inside the green zone.

        Use only the current observation below. Do not invent hidden object or zone
        locations. Memory contains only detections and outcomes from the robot's own
        movement and sensing.

        Current stage objective:
        {stage_instructions}

        Allowed actions:
        - {{"type": "move", "dx": float, "dy": float}}
        - {{"type": "scan", "direction": "<direction>"}}
        - {{"type": "open_gripper"}}
        - {{"type": "close_gripper"}}
        - {{"type": "orient_gripper"}}
        - {{"type": "hold"}}

        Scan directions: up, down, left, right, up_left, up_right, down_left, down_right.

        Safety:
        - Keep move dx and dy within constraints.max_move_delta.
        - Never output joint commands, wrist angle deltas, stage changes, memory edits,
          or direct object movement.
        - Use transition_feedback to understand how the last action changed position.
        - If the previous action was clipped, reason from transition_feedback.applied_action.
        - If the previous action was rejected, clipped to near-zero, or made little progress,
          choose a different direction or a smaller move instead of repeating it unchanged.
        - Use candidate_exploration_directions as suggestions, not guaranteed best actions.
        - Prefer steady outward exploration over back-and-forth motion.

        Output only JSON with exactly these top-level fields:
        {{
          "thought": "brief reason for this action",
          "action": {{"type": "hold"}}
        }}

        Current observation:
        {observation_json}
        """).strip()


def _search_instructions() -> str:
    return dedent("""
        Search for the object and the green drop zone.
        If both are unknown, prefer actions that increase sensed coverage.
        Use memory.coverage.candidate_exploration_directions as candidate directions, not
        commands. Scan when entering a new area, after meaningful movement, or when uncertain.
        Avoid repeating directions that recently clipped, stalled, or backtracked.
        """).strip()


def _approach_object_instructions() -> str:
    return dedent("""
        Move toward memory.known_object.position with the gripper open.
        Use smaller moves when close to the remembered object position.
        If the previous move clipped or overshot, correct with a smaller or different move.
        Do not close the gripper until the grasp stage.
        """).strip()


def _grasp_instructions() -> str:
    return dedent("""
        Prepare and complete the grasp.
        If arm.grasp_alignment.available is false, hold rather than guessing hidden object
        alignment. If arm.grasp_alignment.aligned is false, use orient_gripper. If aligned
        and the gripper is open, use close_gripper. Avoid large moves in this stage.
        """).strip()


def _transport_instructions() -> str:
    return dedent("""
        Transport the held object to the green drop zone.
        If memory.known_green_zone is known, move toward its remembered position and use
        smaller corrections near the target. If the green zone is unknown, continue searching
        while holding the object, using candidate exploration directions as suggestions.
        Avoid unstable back-and-forth movement while carrying the object.
        """).strip()


def _release_instructions() -> str:
    return dedent("""
        Release the object only when positioned at the remembered green zone.
        If the green zone is remembered but not yet reached, make a small corrective move
        first. If the object is positioned for release and the gripper is closed, open the
        gripper.
        """).strip()


def _recovery_search_instructions() -> str:
    return dedent("""
        Recovery search: the robot is temporarily stuck or not gaining useful new coverage.
        Do not repeat the last failed movement direction unchanged. Prefer a clearly different
        direction from recent failed attempts, or use a smaller move. Focus on escaping the
        local loop rather than returning to the exact previous path. If uncertain, reposition
        first and scan after the repositioning move.
        """).strip()


def _hold_instructions() -> str:
    return dedent("""
        The current stage is terminal or unsupported for active planning.
        Hold position unless the observation clearly indicates a safe final release action.
        """).strip()


def _is_stuck(observation: dict[str, object]) -> bool:
    """Return whether coverage and trajectory metrics indicate local stuckness."""
    memory = observation.get("memory")
    if not isinstance(memory, dict):
        return False
    coverage = memory.get("coverage")
    if not isinstance(coverage, dict):
        return False

    steps_since_coverage = _get_int(coverage, "steps_since_meaningful_new_coverage")
    low_progress_moves = _get_int(coverage, "recent_low_progress_moves")
    oscillation_detected = coverage.get("oscillation_detected")
    return (
        steps_since_coverage >= 3
        or low_progress_moves >= 2
        or oscillation_detected is True
    )


def _get_stage(observation: dict[str, object]) -> str:
    episode = observation.get("episode")
    if not isinstance(episode, dict):
        return "unknown"
    stage = episode.get("stage")
    return stage if isinstance(stage, str) else "unknown"


def _get_int(data: dict[str, object], key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value
