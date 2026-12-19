from __future__ import annotations

import json
from collections.abc import Mapping
from textwrap import dedent

_ACTION_SCHEMA_BY_TYPE: Mapping[str, str] = {
    "move": '{"type": "move", "dx": float, "dy": float}',
    "open_gripper": '{"type": "open_gripper"}',
    "close_gripper": '{"type": "close_gripper"}',
    "orient_gripper": '{"type": "orient_gripper"}',
}


def build_agent_prompt(observation: dict[str, object]) -> str:
    """Build the prompt for one LLM planning step.

    Expected LLM-facing observation:
    - relative_state.current_position is always present
    - learned_wall_directions contains movement directions where sensing found a wall
    - search_memory is compact
    - feedback contains only last-step outcome summary
    """
    prompt_observation = _build_prompt_observation(observation)
    observation_json = json.dumps(prompt_observation, indent=2, sort_keys=True)

    available_actions = _get_dict(prompt_observation, "available_actions")
    action_types = _get_string_list(available_actions, "action_types")
    learned_wall_directions = _get_optional_wall_directions(
        prompt_observation,
        "learned_wall_directions",
    )

    action_schema_text = _build_action_schema_text(action_types)
    stage_guidance = _build_stage_guidance(prompt_observation, action_types)

    wall_text = (
        f"- learned_wall_directions: {json.dumps(learned_wall_directions)}\n"
        "- These directions contain walls discovered by movement sensor evidence.\n"
        "- Do not keep moving farther through a learned wall direction."
        if learned_wall_directions
        else "- No wall directions have been learned from movement evidence yet."
    )

    return dedent(
        f"""
        You are the high-level planner for a fixed-base 2D robot arm.

        Mission:
        Find the object and the green drop zone. Pick up the object and place it
        inside the green zone.

        Use only the observation below.
        Do not invent hidden object or zone locations.
        Output exactly one valid next action.

        Position:
        - relative_state.current_position.dx and dy are your position relative to
          the fixed waypoint.
        - If a known target has relative_to_current_pose, use that for movement.
        - Your sensor/search footprint is a circle centered on the current end
          effector position with radius constraints.sensor_radius. After every
          executed move, the swept sensor footprint updates search memory and
          can discover the object, green zone, or workspace walls.

        Search memory:
        - search_memory is waypoint-centered searched-space memory.
        - Each band has coverage: explored, partially_explored, or unknown.
        - wall_contact true with wall_type "workspace_boundary" means a prior move
          sensor footprint discovered a wall in that band.
        - wall_contact false only means no wall has been discovered there yet.
        - learned_wall_directions summarizes which current-pose movement directions
          contain movement-discovered walls.
        - Do not assume an inner band is known just because an outer band is explored.

        Learned wall directions:
        {wall_text}

        Wall-aware choice:
        - Before choosing, reason from relative_state.current_position, feedback,
          search_memory wall_contact entries, and learned_wall_directions.
        - If feedback.result shows the last move was rejected, clipped, blocked, or
          made no progress because of a wall or boundary, treat the last move
          direction as unsafe from the current pose.
        - Do not choose another move that continues into that same wall direction.
          Pick a valid move that stays within constraints.max_move_delta and moves
          away from the wall, sideways along it, or toward a known target.

        Rules:
        - Use only available action types.
        - If the previous action was rejected, clipped, blocked, or made no
          progress, choose a different valid action.
        - Keep move dx and dy within constraints.max_move_delta.
        - Never output unavailable actions, absolute coordinates, stage changes,
          or memory edits.

        Valid actions for this step:
        - Current valid action types: {json.dumps(action_types)}
        - Current valid action schemas:
        {action_schema_text}

        Current-stage guide:
        {stage_guidance}

        Output only JSON with exactly these top-level fields:
        {{
          "thought": "brief wall-aware reason",
          "action": <one current valid action object>
        }}

        Current observation:
        {observation_json}
        """
    ).strip()


def _build_prompt_observation(observation: Mapping[str, object]) -> dict[str, object]:
    """Build a compact LLM-facing observation."""
    episode = _get_dict(observation, "episode")
    relative_state = _get_dict(observation, "relative_state")
    available_actions = _get_dict(observation, "available_actions")
    constraints = _get_dict(observation, "constraints")
    relative_state_summary: dict[str, object] = {
        "current_position": _get_nested_dict(relative_state, "current_position"),
    }

    prompt_observation: dict[str, object] = {
        "episode": {
            "stage": episode.get("stage"),
            "step": episode.get("step"),
            "step_budget_remaining": episode.get("step_budget_remaining"),
            "objective": episode.get("objective"),
        },
        "relative_state": relative_state_summary,
        "available_actions": {
            "action_types": available_actions.get("action_types", []),
        },
        "constraints": {
            "max_move_delta": constraints.get("max_move_delta"),
            "sensor_radius": constraints.get("sensor_radius"),
            "grasp_radius": constraints.get("grasp_radius"),
            "drop_radius": constraints.get("drop_radius"),
        },
    }

    current_bearing_deg = relative_state.get("current_bearing_deg")
    current_radial_distance = relative_state.get("current_radial_distance")
    if current_bearing_deg is not None:
        relative_state_summary["current_bearing_deg"] = current_bearing_deg
    if current_radial_distance is not None:
        relative_state_summary["current_radial_distance"] = current_radial_distance

    known_entities = observation.get("known_entities")
    if isinstance(known_entities, dict):
        prompt_observation["known_entities"] = _build_known_entities_summary(known_entities)

    search_memory = observation.get("search_memory")
    if isinstance(search_memory, dict):
        prompt_observation["search_memory"] = _build_search_memory_summary(search_memory)

    learned_wall_directions = observation.get("learned_wall_directions")
    if isinstance(learned_wall_directions, list):
        prompt_observation["learned_wall_directions"] = [
            item
            for item in learned_wall_directions
            if isinstance(item, dict) and isinstance(item.get("direction"), str)
        ]

    transition_feedback = observation.get("transition_feedback")
    if isinstance(transition_feedback, dict):
        feedback_summary = _build_feedback_summary(transition_feedback)
        if feedback_summary:
            prompt_observation["feedback"] = feedback_summary

    recommended_actions = observation.get("recommended_actions")
    if isinstance(recommended_actions, dict):
        recommended_summary = _build_recommended_actions_summary(recommended_actions)
        if recommended_summary:
            prompt_observation["recommended_actions"] = recommended_summary

    task_readiness = observation.get("task_readiness")
    if isinstance(task_readiness, dict):
        readiness_summary = _build_task_readiness_summary(task_readiness)
        if readiness_summary:
            prompt_observation["task_readiness"] = readiness_summary

    return prompt_observation


def _build_known_entities_summary(known_entities: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}

    for entity_name in ("object", "green_zone"):
        raw_entity = known_entities.get(entity_name)
        if not isinstance(raw_entity, dict):
            continue

        entity_summary: dict[str, object] = {
            "known": bool(raw_entity.get("known", False)),
        }

        confidence = raw_entity.get("confidence")
        if confidence is not None:
            entity_summary["confidence"] = confidence

        relative_to_current_pose = raw_entity.get("relative_to_current_pose")
        if isinstance(relative_to_current_pose, dict):
            entity_summary["relative_to_current_pose"] = relative_to_current_pose

        result[entity_name] = entity_summary

    return result


def _build_search_memory_summary(search_memory: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}

    if "angle_bin_size_deg" in search_memory:
        result["angle_bin_size_deg"] = search_memory["angle_bin_size_deg"]

    if "radial_band_edges" in search_memory:
        result["radial_band_edges"] = search_memory["radial_band_edges"]

    bins = search_memory.get("bins")
    if isinstance(bins, list):
        compact_bins: list[dict[str, object]] = []
        for raw_bin in bins:
            if not isinstance(raw_bin, dict):
                continue

            compact_bin: dict[str, object] = {}
            for key in ("angle_start_deg", "angle_end_deg", "bands"):
                if key in raw_bin:
                    compact_bin[key] = raw_bin[key]

            if compact_bin:
                compact_bins.append(compact_bin)

        result["bins"] = compact_bins

    return result


def _build_feedback_summary(transition_feedback: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}

    requested_action = transition_feedback.get("requested_action")
    if isinstance(requested_action, dict):
        result["last_action"] = requested_action

    validator_decision = transition_feedback.get("validator_decision")
    if isinstance(validator_decision, str):
        result["result"] = validator_decision

    validator_reason = transition_feedback.get("validator_reason")
    if isinstance(validator_reason, str):
        result["reason"] = validator_reason

    return result


def _build_recommended_actions_summary(
    recommended_actions: Mapping[str, object],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key in ("approach_object_move", "transport_green_zone_move"):
        value = recommended_actions.get(key)
        if isinstance(value, dict):
            result[key] = value

    return result


def _build_task_readiness_summary(task_readiness: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}

    keys_to_keep = (
        "object_known",
        "green_zone_known",
        "can_align_gripper_now",
        "can_attempt_grasp_now",
        "can_pick_up_now",
        "can_release_now",
        "within_grasp_radius",
        "within_drop_radius",
        "distance_to_object",
        "distance_to_green_zone",
        "stage_transition_hint",
    )

    for key in keys_to_keep:
        if key in task_readiness:
            result[key] = task_readiness[key]

    return result


def _build_action_schema_text(action_types: list[str]) -> str:
    lines: list[str] = []
    for action_type in action_types:
        schema = _ACTION_SCHEMA_BY_TYPE.get(action_type)
        if schema is not None:
            lines.append(f"- {schema}")

    if not lines:
        return "- No actions are currently available."
    return "\n        ".join(lines)


def _build_stage_guidance(
    observation: Mapping[str, object],
    action_types: list[str],
) -> str:
    episode = _get_dict(observation, "episode")
    stage = episode.get("stage")
    if not isinstance(stage, str):
        raise ValueError("Expected episode.stage to be a string.")

    if stage == "search":
        return (
            "Find the object. If the green zone is known first, remember it but keep "
            "searching for the object. Prefer moves that help observe "
            "unknown space while avoiding blocked directions."
        )
    if stage == "approach_object":
        return (
            "Move toward the known object. Use recommended_actions.approach_object_move "
            "first when available. Otherwise use known_entities.object.relative_to_current_pose "
            "to reduce distance."
        )
    if stage == "grasp":
        if "orient_gripper" in action_types:
            return "If alignment is required and orient_gripper is available, orient first."
        if "close_gripper" in action_types:
            return "If pickup is allowed now, close the gripper."
        return "No grasp action is available now."
    if stage == "transport":
        return (
            "If the green zone is unknown, continue searching while holding the object. "
            "If it is known, move toward it using recommended_actions.transport_green_zone_move "
            "or known_entities.green_zone.relative_to_current_pose."
        )
    if stage == "release":
        if "open_gripper" in action_types:
            return "If release is allowed now, open the gripper."
        return "No release action is available now."
    if stage in {"success", "failure"}:
        return "Terminal stage. No further action is available."

    raise ValueError(f"Unsupported stage: {stage!r}")


def _get_dict(data: Mapping[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected {key!r} to be a dictionary.")
    return dict(value)


def _get_nested_dict(data: Mapping[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected nested dictionary at {key!r}.")
    return dict(value)


def _get_string_list(data: Mapping[str, object], key: str) -> list[str]:
    value = data.get(key)
    if not isinstance(value, list):
        raise ValueError(f"Expected {key!r} to be a list.")

    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"Expected every item in {key!r} to be a string.")
        result.append(item)
    return result


def _get_optional_wall_directions(
    data: Mapping[str, object],
    key: str,
) -> list[dict[str, object]]:
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Expected optional {key!r} to be a list when present.")

    result: list[dict[str, object]] = []
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("direction"), str):
            result.append(dict(item))
    return result
