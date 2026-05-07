from __future__ import annotations

import json
from textwrap import dedent

_STATUS_GUIDANCE = {
    "local_frontier_available": """
        Your current position has untried exits. Your task is to choose one and attempt it.

        Prefer exits that point away from inferred boundary directions in the coverage
        summary. Prefer exits that point toward the least visited direction in the coverage
        summary. Use moves within max_move_delta. Do not immediately reverse your last move
        unless correcting a mistake.

        Choose one exit from current_node.untried_exits and move in that direction.
    """,
    "backtrack_to_frontier": """
        You have tried all useful exits at your current position. A known frontier with
        untried exits exists elsewhere. Your task is to move toward it.

        The nearest frontier nodes are listed in the digest. Move toward the first one using
        its approximate direction and step count distance. Crossing previously visited space
        is expected and correct. Use the least visited direction from the coverage summary if
        no frontier node is close.
    """,
    "geometric_gap_implied": """
        A diagonal move you made earlier may have left an unvisited pocket nearby. Your task
        is to probe that region cautiously.

        Use small moves to probe the direction of the implied gap described in the coverage
        summary. Do not assume the gap is open or blocked. If the gap direction is toward an
        inferred boundary, treat that boundary as soft evidence and probe carefully rather
        than avoiding entirely. If probing resolves the gap, the status will update on the
        next step.
    """,
    "genuinely_exhausted": """
        No known frontier nodes remain and no gap is currently implied. Your task is to probe
        for new space beyond the explored cluster.

        Use the coverage summary to identify the least visited direction from your current
        position. Move cautiously in that direction. Do not retrace recent steps. You may
        discover new space that creates new frontier nodes. If the task is still incomplete
        there is likely unexplored space the robot has not reached yet.
    """,
}


def build_agent_prompt(observation: dict[str, object]) -> str:
    """Build the status-specific prompt for one LLM planning step."""
    observation_json = json.dumps(observation, indent=2, sort_keys=True)
    digest = _get_exploration_digest(observation)
    status = _get_exploration_status(digest)
    coverage_summary = _get_coverage_summary(digest)
    status_guidance = dedent(_STATUS_GUIDANCE[status]).strip()

    return dedent(f"""
        You are the high-level planner for a fixed-base 2D robot arm.

        Mission:
        Find the object and the green drop zone. Pick up the object and place it
        inside the green zone.

        You know only what the robot has discovered through its own movement and sensing.
        Do not invent object or zone locations. Do not assume anything about the environment
        that has not appeared in your observations or memory.

        Stage guide:
        - search: find the object. Use the exploration digest to guide movement.
        - approach_object: move toward memory.known_object.position with gripper open.
        - grasp: if arm.grasp_alignment.aligned is false, orient the gripper.
          If aligned and gripper open, close gripper.
        - transport: if green zone unknown, search while holding object. If known, move
          toward it.
        - release: open the gripper.
        - success or failure: hold.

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
        - Never output joint commands, stage changes, or memory edits.
        - Use orient_gripper only during grasp when arm.grasp_alignment.aligned is false.
        - Use transition_feedback to understand how the last action changed position.
        - Do not infer hidden object or green zone locations from the digest.
        - If the previous action was clipped, reason from transition_feedback.applied_action.
        - If the previous action was rejected, clipped to near-zero, or made little progress,
          choose a different direction or smaller move.
        - Avoid oscillation: do not reverse the previous movement unless correcting a clip,
          rejection, or overshoot.

        Exit outcome interpretation:
        - moved_to_node: clean successful connection.
        - low_progress: weak progress, do not repeat unchanged, a smaller or different move
          may work.
        - blocked: avoid unless situation has changed.
        - untried: preferred candidate for exploration.

        Coverage summary:
        {coverage_summary}

        Exploration guidance:
        {status_guidance}

        Output only JSON with exactly these top-level fields:
        {{
          "thought": "brief reason for this action",
          "action": {{"type": "hold"}}
        }}

        Current observation:
        {observation_json}
        """).strip()


def _get_exploration_digest(observation: dict[str, object]) -> dict[str, object]:
    memory = observation.get("memory")
    if not isinstance(memory, dict):
        return {}
    digest = memory.get("exploration_digest")
    if not isinstance(digest, dict):
        return {}
    return digest


def _get_exploration_status(digest: dict[str, object]) -> str:
    status = digest.get("exploration_status")
    if isinstance(status, str) and status in _STATUS_GUIDANCE:
        return status
    return "genuinely_exhausted"


def _get_coverage_summary(digest: dict[str, object]) -> str:
    coverage_summary = digest.get("coverage_summary")
    if isinstance(coverage_summary, str) and coverage_summary.strip():
        return coverage_summary
    return "No sensed positions are known yet."
