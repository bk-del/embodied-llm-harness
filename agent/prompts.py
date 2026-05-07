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
        Use memory for previously discovered locations. The exploration digest is built only
        from visited places, local detections, and action outcomes; it never reveals hidden
        object or green-zone locations. Use transition_feedback to avoid repeating rejected
        actions unchanged.

        Stage guide:
        - search: find the object. If you see green first, remember it but keep searching
          for the object. 
          Use memory.exploration_digest to choose untried exits, backtrack to remembered
          frontier nodes, or probe unresolved gaps.
          If green is known, move toward memory.known_green_zone.position.
        - approach_object: move toward memory.known_object.position with the gripper open.
        - grasp: if arm.grasp_alignment.aligned is false, orient the gripper.
          If aligned and the gripper is open, close the gripper.
        - transport: if green is unknown, scan/search while holding the object.
          Use memory.exploration_digest to choose untried exits, backtrack to remembered
          frontier nodes, or probe unresolved gaps.
          If green is known, move toward memory.known_green_zone.position.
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
        - Never output joint commands, wrist angle deltas, stage changes, memory edits,
          or direct object movement.
        - Use orient_gripper only during grasp, before close_gripper, when
          arm.grasp_alignment.aligned is false.
        - Use transition_feedback to understand how the last action changed position.
        - Do not infer hidden object or green-zone locations from the digest.
        - Repeating a successful movement direction is allowed during search when it continues
          toward a digest frontier or a known target.
        - Avoid oscillation: do not reverse the previous movement unless needed after a clip,
          rejection, boundary, or overshoot.
        - If the previous action was clipped, reason from transition_feedback.applied_action.
        - If the previous action was rejected, clipped to near-zero, or made little position
          progress, choose a different direction or a smaller move instead of repeating it
          unchanged.

        Exploration digest rules:
        - local_frontier_available: choose one of current_node.untried_exits; use small moves
          and avoid immediate reversal unless correcting a mistake.
        - backtrack_to_frontier: move toward the first relevant frontier_nodes entry by
          approximate direction/distance; crossing previously visited space is allowed.
        - geometric_gap_implied: cautiously probe the uncertain region described in the
          summary; use small moves and do not assume the gap is open or blocked.
        - genuinely_exhausted: hold, or cautiously expand away from the recent path only if
          the task is incomplete.

        Exit outcome interpretation:
        - moved_to_node: usable known connection.
        - low_progress: weak/uncertain progress; do not repeat unchanged, but a smaller or
          slightly different move may be reasonable.
        - blocked: avoid unless the task state changed.
        - untried: preferred candidate for exploration.

        Output only JSON with exactly these top-level fields:
        {{
          "thought": "brief reason for this action",
          "action": {{"type": "hold"}}
        }}

        Current observation:
        {observation_json}
        """).strip()
