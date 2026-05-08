from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from config import CONFIG
from env.kinematics import distance, get_grasp_alignment
from env.memory import SCAN_DIRECTIONS, EntityEstimate, EpisodeMemory
from env.validator import get_allowed_action_types_for_stage
from env.world import Point2D, World


@dataclass(frozen=True)
class TransitionFeedback:
    """Store the previous action outcome shown to agent."""

    requested_action: dict[str, object] | None = None
    applied_action: dict[str, object] | None = None
    validator_decision: str | None = None
    validator_reason: str | None = None


def build_observation(
    world: World,
    memory: EpisodeMemory | None = None,
    transition_feedback: TransitionFeedback | None = None,
) -> dict[str, object]:
    """Build the LLM-facing observation for the current step.

    Absolute simulator coordinates stay out of this structure. Spatial state is exposed
    through waypoint-relative memory only.
    """
    end_effector_position = world.get_end_effector_position()
    joint_angles = world.robot.get_joint_angles()
    feedback = transition_feedback or TransitionFeedback()
    relative_memory = (
        memory.to_observation_dict(end_effector_position)
        if memory is not None
        else _build_empty_relative_memory_snapshot()
    )
    task_readiness = _build_task_readiness(
        world=world,
        memory=memory,
        joint_angles=joint_angles,
        current_position=end_effector_position,
    )
    known_entities = _require_dict(relative_memory, "known_entities")
    available_actions = _build_available_actions(
        world=world,
        task_readiness=task_readiness,
    )

    return {
        "episode": {
            "step": world.state.step_count,
            "step_budget_remaining": CONFIG.step_budget - world.state.step_count,
            "stage": world.state.stage,
            "objective": world.state.objective,
        },
        "arm": {
            "gripper_open": world.robot.state.gripper_open,
            "holding_object": world.robot.state.holding_object,
            "grasp_alignment": _build_grasp_alignment(memory, joint_angles),
        },
        "relative_state": {
            "waypoint_reference": relative_memory["waypoint_reference"],
            "current_position": relative_memory["current_position"],
            "current_radial_distance": relative_memory["current_radial_distance"],
            "current_bearing_deg": relative_memory["current_bearing_deg"],
        },
        "known_entities": relative_memory["known_entities"],
        "search_memory": relative_memory["search_memory"],
        "task_readiness": task_readiness,
        "available_actions": available_actions,
        "recommended_actions": _build_recommended_actions(
            stage=world.state.stage,
            holding_object=world.robot.state.holding_object,
            known_entities=known_entities,
        ),
        "constraints": {
            "max_move_delta": CONFIG.max_move_delta,
            "scan_step": CONFIG.scan_step,
            "sensor_radius": CONFIG.sensor_radius,
            "grasp_radius": CONFIG.grasp_radius,
            "drop_radius": CONFIG.drop_radius,
            "orientation_tolerance_rad": CONFIG.orientation_tolerance_rad,
        },
        "transition_feedback": {
            "requested_action": feedback.requested_action,
            "applied_action": feedback.applied_action,
            "validator_decision": feedback.validator_decision,
            "validator_reason": feedback.validator_reason,
        },
    }


def collect_local_detections(world: World) -> list[dict[str, object]]:
    """Return internally sensed detections with simulator coordinates for memory updates."""
    end_effector_position = world.get_end_effector_position()
    candidates = [
        ("object", world.state.object_position),
        ("green_zone", world.state.green_zone.center),
    ]

    detections: list[dict[str, object]] = []

    for entity_type, position in candidates:
        entity_distance = distance(end_effector_position, position)
        if entity_distance > CONFIG.sensor_radius:
            continue

        detections.append(
            {
                "type": entity_type,
                "position": position,
                "distance": round(entity_distance, 4),
                "confidence": _compute_detection_confidence(entity_distance),
            }
        )
    return detections


def _build_grasp_alignment(
    memory: EpisodeMemory | None,
    joint_angles: list[float],
) -> dict[str, object]:
    """Expose grasp alignment only after the object has been discovered."""
    if memory is None or memory.state.known_object is None:
        return {
            "object_known": False,
            "orientation_error": None,
            "aligned": None,
        }

    alignment = get_grasp_alignment(
        joint_angles,
        memory.state.known_object.position,
    )
    aligned = alignment["aligned"]
    if not isinstance(aligned, bool):
        raise ValueError("Expected grasp alignment to include boolean 'aligned'.")

    return {
        "object_known": True,
        "orientation_error": round(_require_numeric(alignment, "orientation_error"), 4),
        "aligned": aligned,
    }


def _build_task_readiness(
    *,
    world: World,
    memory: EpisodeMemory | None,
    joint_angles: list[float],
    current_position: Point2D,
) -> dict[str, object]:
    """Expose deterministic task preconditions so the planner does not infer them."""
    object_estimate = memory.state.known_object if memory is not None else None
    green_zone_estimate = memory.state.known_green_zone if memory is not None else None

    distance_to_object = _distance_to_estimate(current_position, object_estimate)
    within_grasp_radius = (
        distance_to_object is not None and distance_to_object <= CONFIG.grasp_radius
    )
    alignment_ok = _alignment_ok(joint_angles, object_estimate)
    can_attempt_grasp_now = (
        world.state.stage == "grasp"
        and object_estimate is not None
        and within_grasp_radius
    )
    can_pick_up_now = (
        can_attempt_grasp_now
        and alignment_ok is True
        and world.robot.state.gripper_open
    )
    can_align_gripper_now = can_attempt_grasp_now and alignment_ok is False

    distance_to_green_zone = _distance_to_estimate(current_position, green_zone_estimate)
    within_drop_radius = (
        distance_to_green_zone is not None
        and distance_to_green_zone <= CONFIG.drop_radius
    )

    return {
        "object_known": object_estimate is not None,
        "green_zone_known": green_zone_estimate is not None,
        "distance_to_object": _round_optional(distance_to_object),
        "within_grasp_radius": within_grasp_radius,
        "alignment_ok_for_grasp": alignment_ok,
        "can_attempt_grasp_now": can_attempt_grasp_now,
        "can_align_gripper_now": can_align_gripper_now,
        "can_pick_up_now": can_pick_up_now,
        "distance_to_green_zone": _round_optional(distance_to_green_zone),
        "within_drop_radius": within_drop_radius,
        "can_release_now": (
            world.state.stage == "release"
            and world.robot.state.holding_object
            and within_drop_radius
        ),
        "stage_transition_hint": _build_stage_transition_hint(
            world=world,
            object_known=object_estimate is not None,
            green_zone_known=green_zone_estimate is not None,
            within_grasp_radius=within_grasp_radius,
            within_drop_radius=within_drop_radius,
        ),
    }


def _build_available_actions(
    *,
    world: World,
    task_readiness: dict[str, object],
) -> dict[str, object]:
    """Mask actions to what is useful and validator-consistent in the current state."""
    scan_directions = list(SCAN_DIRECTIONS)
    action_types: list[str] = []

    for action_type in get_allowed_action_types_for_stage(world.state.stage):
        if action_type == "scan":
            if scan_directions:
                action_types.append(action_type)
        elif action_type == "open_gripper":
            if (
                not world.robot.state.gripper_open
                or world.robot.state.holding_object
                or world.state.stage == "release"
            ):
                action_types.append(action_type)
        elif action_type == "close_gripper":
            if task_readiness["can_pick_up_now"] is True:
                action_types.append(action_type)
        elif action_type == "orient_gripper":
            if task_readiness["can_align_gripper_now"] is True:
                action_types.append(action_type)
        else:
            action_types.append(action_type)

    return {
        "action_types": action_types,
        "scan_directions": scan_directions if "scan" in action_types else [],
    }


def _build_recommended_actions(
    *,
    stage: str,
    holding_object: bool,
    known_entities: dict[str, object],
) -> dict[str, object]:
    """Provide deterministic move helpers from current-pose-relative target vectors."""
    recommended: dict[str, object] = {
        "approach_object_move": None,
        "transport_green_zone_move": None,
    }

    object_vector = _current_pose_vector_for_entity(known_entities, "object")
    if stage == "approach_object" and object_vector is not None:
        recommended["approach_object_move"] = _recommended_move_from_vector(
            object_vector,
        )

    green_vector = _current_pose_vector_for_entity(known_entities, "green_zone")
    if stage == "transport" and holding_object and green_vector is not None:
        recommended["transport_green_zone_move"] = _recommended_move_from_vector(
            green_vector,
        )

    return recommended


def _compute_detection_confidence(entity_distance: float) -> float:
    """Compute distance-based detection confidence."""
    norm_distance = min(entity_distance / CONFIG.sensor_radius, 1.0)
    confidence = 1.0 - 0.4 * norm_distance
    return round(confidence, 3)


def _distance_to_estimate(
    current_position: Point2D,
    estimate: EntityEstimate | None,
) -> float | None:
    if estimate is None:
        return None
    return distance(current_position, estimate.position)


def _round_optional(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 4)


def _alignment_ok(
    joint_angles: list[float],
    object_estimate: EntityEstimate | None,
) -> bool | None:
    if object_estimate is None:
        return None

    alignment = get_grasp_alignment(joint_angles, object_estimate.position)
    aligned = alignment["aligned"]
    if not isinstance(aligned, bool):
        raise ValueError("Expected grasp alignment to include boolean 'aligned'.")
    return aligned


def _build_stage_transition_hint(
    *,
    world: World,
    object_known: bool,
    green_zone_known: bool,
    within_grasp_radius: bool,
    within_drop_radius: bool,
) -> str:
    if world.state.stage in {"success", "failure"}:
        return world.state.stage
    if world.robot.state.holding_object:
        if green_zone_known and within_drop_radius:
            return "ready_to_release"
        if green_zone_known:
            return "transport_to_green_zone"
        return "search_for_green_zone_while_holding"
    if not object_known:
        return "search_for_object"
    if within_grasp_radius:
        return "grasp_stage_ready"
    return "approach_object"


def _current_pose_vector_for_entity(
    known_entities: dict[str, object],
    entity_key: str,
) -> dict[str, float] | None:
    entity = _require_dict(known_entities, entity_key)
    if entity.get("known") is not True:
        return None

    vector = entity.get("relative_to_current_pose")
    if vector is None:
        return None
    if not isinstance(vector, dict):
        raise ValueError(f"Expected known_entities.{entity_key}.relative_to_current_pose.")

    dx = _require_float(vector, "dx")
    dy = _require_float(vector, "dy")
    return {
        "dx": dx,
        "dy": dy,
        "distance": _require_float(vector, "distance"),
    }


def _recommended_move_from_vector(vector: dict[str, float]) -> dict[str, float]:
    dx = vector["dx"]
    dy = vector["dy"]
    max_component = max(abs(dx), abs(dy))
    if max_component <= CONFIG.max_move_delta:
        return {"dx": round(dx, 4), "dy": round(dy, 4)}

    scale = CONFIG.max_move_delta / max_component
    return {
        "dx": round(dx * scale, 4),
        "dy": round(dy * scale, 4),
    }


def _build_empty_relative_memory_snapshot() -> dict[str, object]:
    """Return a placeholder snapshot for callers that omit memory."""
    return {
        "waypoint_reference": "episode_start_waypoint",
        "current_position": {"dx": 0.0, "dy": 0.0},
        "current_radial_distance": 0.0,
        "current_bearing_deg": None,
        "known_entities": {
            "object": _unknown_entity(),
            "green_zone": _unknown_entity(),
        },
        "search_memory": {
            "reference": "fixed_waypoint",
            "states": ["explored", "partially_explored", "unknown"],
            "wall_types": ["none", "workspace_boundary"],
            "angle_bin_size_deg": 360.0 / CONFIG.polar_occupancy_angle_bins,
            "radial_band_edges": list(CONFIG.polar_occupancy_radial_band_edges),
            "cell_sampling": {
                "radial_samples": CONFIG.polar_occupancy_radial_samples,
                "angular_samples": CONFIG.polar_occupancy_angular_samples,
                "explored_threshold": CONFIG.polar_occupancy_explored_threshold,
                "partial_threshold": CONFIG.polar_occupancy_partial_threshold,
            },
            "bins": [
                {
                    "angle_start_deg": round(
                        index * 360.0 / CONFIG.polar_occupancy_angle_bins,
                        4,
                    ),
                    "angle_end_deg": round(
                        (index + 1) * 360.0 / CONFIG.polar_occupancy_angle_bins,
                        4,
                    ),
                    "bands": [
                        {
                            "coverage": "unknown",
                            "wall_contact": False,
                            "wall_type": "none",
                        }
                        for _ in range(
                            len(CONFIG.polar_occupancy_radial_band_edges) - 1
                        )
                    ],
                }
                for index in range(CONFIG.polar_occupancy_angle_bins)
            ],
        },
    }


def _unknown_entity() -> dict[str, object]:
    return {
        "known": False,
        "relative_to_waypoint": None,
        "waypoint_radial_distance": None,
        "waypoint_bearing_deg": None,
        "relative_to_current_pose": None,
        "confidence": None,
    }


def _require_dict(data: Mapping[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected {key!r} to be a dictionary.")
    return dict(value)


def _require_float(data: Mapping[object, object], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected {key!r} to be numeric.")
    return float(value)


def _require_numeric(data: Mapping[str, object], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected {key!r} to be numeric.")
    return float(value)
