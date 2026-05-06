from __future__ import annotations

import json
from textwrap import dedent


def build_agent_prompt(observation: dict[str, object]) -> str:
    """Build the prompt for one LLM planning step."""
    observation_json = json.dumps(observation, indent=2, sort_keys=True)

    return dedent(f"""
        You are the high-level planner for a fixed-base 2D robot arm.

        Mission:
        Find the object and the green drop zone. Pick up the object and place it
        inside the green zone.

        Use only the current observation below. Do not invent hidden object or zone locations.
        Use memory for previously discovered locations, and use transition_feedback to avoid
        repeating rejected actions unchanged.

        Stage guide:
        - search: find the object. If you see green first, remember it but keep searching
          for the object. 
          Use frontier directions and recent trajectory to increase sensed coverage.
          If green is known, move toward memory.known_green_zone.position.
        - approach_object: move toward memory.known_object.position with the gripper open.
        - grasp: close the gripper.
        - transport: if green is unknown, scan/search while holding the object.
          Use frontier directions and recent trajectory to increase sensed coverage.
          If green is known, move toward memory.known_green_zone.position.
        - release: open the gripper.
        - success or failure: hold.

        Allowed actions:
        - {{"type": "move", "dx": float, "dy": float}}
        - {{"type": "scan", "direction": "<direction>"}}
        - {{"type": "open_gripper"}}
        - {{"type": "close_gripper"}}
        - {{"type": "hold"}}

        Scan directions: up, down, left, right, up_left, up_right, down_left, down_right.

        Safety:
        - Keep move dx and dy within constraints.max_move_delta.
        - Never output joint commands, stage changes, memory edits, or direct object movement.
        - Use memory.recent_trajectory to understand how recent actions changed position.
        - memory.coverage is deterministic sensor coverage from previous observations; it does
          not reveal hidden object or green-zone locations.
        - Avoid reversing recent movement unless it is needed after a clip, rejection, or boundary.
        - When searching, prefer high estimated_new_coverage_fraction entries from
          memory.coverage.frontier_directions.
        - If the previous action was clipped, reason from transition_feedback.applied_action.
        - If the previous action was rejected or clipped, do not repeat the same movement
          pattern unchanged.

        Output only JSON with exactly these top-level fields:
        {{
          "thought": "brief reason for this action",
          "action": {{"type": "hold"}}
        }}

        Current observation:
        {observation_json}
        """).strip()
