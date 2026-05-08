from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from config import CONFIG
from env.kinematics import distance, get_end_effector_angle, get_grasp_alignment
from env.memory import EpisodeMemory
from env.world import Point2D, World


@dataclass(frozen=True)
class TransitionFeedback:
    """Store the previous action outcome shown to agent"""

    requested_action: dict[str, object] | None = None
    applied_action: dict[str, object] | None = None
    validator_decision: str | None = None
    validator_reason: str | None = None


def build_observation(
    world: World,
    memory: EpisodeMemory | None = None,
    transition_feedback: TransitionFeedback | None = None,
) -> dict[str, object]:
    """Build the structured agent facing observation for the current step"""
    end_effector_position = world.get_end_effector_position()
    observed_end_effector_position = _to_relative_position(memory, end_effector_position)
    joint_angles = world.robot.get_joint_angles()
    end_effector_angle = get_end_effector_angle(joint_angles)

    detections = _build_local_detections(world, end_effector_position, memory)
    feedback = transition_feedback or TransitionFeedback()

    observation = {
        "episode": {
            "step": world.state.step_count,
            "step_budget_remaining": CONFIG.step_budget - world.state.step_count,
            "stage": world.state.stage,
            "objective": world.state.objective,
        },
        "arm": {
            "end_effector_position": observed_end_effector_position,
            "end_effector_angle": end_effector_angle,
            "joint_angles": joint_angles,
            "grasp_alignment": _build_grasp_alignment(joint_angles, memory),
            "gripper_open": world.robot.state.gripper_open,
            "holding_object": world.robot.state.holding_object,
            "ik_quality": "not_computed_yet",
            "near_singularity": False,
        },
        "sensor": {
            "sensor_radius": CONFIG.sensor_radius,
            "local_detections": detections,
        },
        "memory": (
            memory.to_observation_dict()
            if memory is not None
            else _build_memory_snapshot(None)
        ),
        "constraints": {
            "max_move_delta": CONFIG.max_move_delta,
            "grasp_radius": CONFIG.grasp_radius,
            "orientation_tolerance_rad": CONFIG.orientation_tolerance_rad,
        },
        "status": {
            "stuck": False,
            "near_singularity": False,
            "ik_quality": "not_computed_yet",
        },
        "transition_feedback": {
            "requested_action": feedback.requested_action,
            "applied_action": feedback.applied_action,
            "validator_decision": feedback.validator_decision,
            "validator_reason": feedback.validator_reason,
        },
    }

    return observation


def _build_local_detections(
    world: World,
    end_effector_position: Point2D,
    memory: EpisodeMemory | None,
) -> list[dict[str, object]]:
    """Return on the entities visible within sensor radius"""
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
                "position": _to_relative_position(memory, position),
                "distance": round(entity_distance, 4),
                "confidence": _compute_detection_confidence(entity_distance),
            }
        )
    return detections


def _build_grasp_alignment(
    joint_angles: list[float],
    memory: EpisodeMemory | None,
) -> dict[str, object]:
    """Expose grasp alignment only when the object is discovered or remembered."""
    current_angle = get_end_effector_angle(joint_angles)
    if memory is None or memory.state.known_object is None:
        return {
            "target_wrist_angle": None,
            "current_wrist_angle": current_angle,
            "orientation_error": None,
            "aligned": False,
            "available": False,
        }

    return {
        **get_grasp_alignment(
            joint_angles,
            memory.to_world_position(memory.state.known_object.position),
        ),
        "available": True,
    }


def _to_relative_position(
    memory: EpisodeMemory | None,
    position: Point2D,
) -> Point2D:
    if memory is None:
        return position
    return memory.to_relative_position(position)


def _compute_detection_confidence(entity_distance: float) -> float:
    """Compute distance based detection confidence"""
    norm_distance = min(entity_distance / CONFIG.sensor_radius, 1.0)
    confidence = 1.0 - 0.4 * norm_distance
    return round(confidence, 3)


def _build_memory_snapshot(memory: Mapping[str, object] | None) -> dict[str, object]:
    """Return a memory snapshot with placeholder fields"""
    base_snapshot: dict[str, object] = {
        "known_green_zone": None,
        "known_object": None,
        "coverage": {
            "searched_area_fraction": 0.0,
            "observed_points_count": 0,
            "recent_observation_points": [],
            "candidate_exploration_directions": [],
            "steps_since_meaningful_new_coverage": 0,
            "recent_low_progress_moves": 0,
            "oscillation_detected": False,
        },
        "recent_action_history": [],
        "recent_trajectory": [],
    }

    if memory is None:
        return base_snapshot

    merged_snapshot = dict(base_snapshot)
    merged_snapshot.update(memory)
    return merged_snapshot
