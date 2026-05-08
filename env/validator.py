from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

from config import CONFIG
from env.kinematics import distance, get_grasp_alignment
from env.world import World

Point2D = tuple[float, float]

StageName = Literal[
    "search",
    "approach_object",
    "grasp",
    "transport",
    "release",
    "success",
    "failure",
]

ActionType = Literal[
    "move",
    "scan",
    "open_gripper",
    "close_gripper",
    "orient_gripper",
    "hold",
]
ValidationDecision = Literal["accept", "clip", "reject"]

_DIAGONAL_COMPONENT: Final[float] = math.sqrt(0.5)

_ALLOWED_ACTIONS_BY_STAGE: Final[dict[StageName, frozenset[ActionType]]] = {
    "search": frozenset({"move", "scan", "open_gripper", "hold"}),
    "approach_object": frozenset({"move", "scan", "open_gripper", "hold"}),
    "grasp": frozenset({"orient_gripper", "close_gripper", "hold"}),
    "transport": frozenset({"move", "scan", "hold"}),
    "release": frozenset({"open_gripper", "hold"}),
    "success": frozenset({"hold"}),
    "failure": frozenset({"hold"}),
}

_ACTION_TYPE_ORDER: Final[tuple[ActionType, ...]] = (
    "move",
    "scan",
    "open_gripper",
    "close_gripper",
    "orient_gripper",
    "hold",
)

_SCAN_DIRECTION_DELTAS: Final[dict[str, tuple[float, float]]] = {
    "up": (0.0, 1.0),
    "down": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up_left": (-_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT),
    "up_right": (_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT),
    "down_left": (-_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT),
    "down_right": (_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT),
}


@dataclass(frozen=True)
class ValidationResult:
    """Validation outcome for requested action"""

    requested_action: dict[str, object]
    applied_action: dict[str, object] | None
    decision: ValidationDecision
    reason: str
    workspace_boundary_contact: Point2D | None = None


ValidatorFn = Callable[
    [World, Mapping[str, object], dict[str, object]], ValidationResult
]


def validate_action(world: World, action: Mapping[str, object]) -> ValidationResult:
    """Validate an action without altering world"""
    requested_action = dict(action)

    action_type_value = action.get("type")
    if not isinstance(action_type_value, str):
        return _reject(requested_action, "Action must include a string 'type' field.")

    if action_type_value not in _ACTION_VALIDATORS:
        return _reject(
            requested_action, f"Unsupported action type: {action_type_value!r}"
        )

    action_type = action_type_value
    if world.state.stage not in _ALLOWED_ACTIONS_BY_STAGE:
        raise ValueError(f"Unsupported stage: {world.state.stage!r}")

    stage = world.state.stage
    allowed_actions = _ALLOWED_ACTIONS_BY_STAGE[stage]
    if action_type not in allowed_actions:
        return _reject(
            requested_action,
            f"Action {action_type!r} is not allowed during stage {world.state.stage!r}.",
        )

    try:
        validator = _ACTION_VALIDATORS[action_type]
        return validator(world, action, requested_action)
    except ValueError as exc:
        return _reject(requested_action, str(exc))


def get_allowed_action_types_for_stage(stage: str) -> list[str]:
    """Return validator-backed action types allowed by the current stage."""
    if stage not in _ALLOWED_ACTIONS_BY_STAGE:
        raise ValueError(f"Unsupported stage: {stage!r}")

    allowed_actions = _ALLOWED_ACTIONS_BY_STAGE[stage]
    return [action_type for action_type in _ACTION_TYPE_ORDER if action_type in allowed_actions]


def _validate_move_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate a Cartesian move request"""
    dx_value = action.get("dx")
    dy_value = action.get("dy")

    if isinstance(dx_value, bool) or not isinstance(dx_value, int | float):
        raise ValueError("Action field 'dx' must be numeric.")
    if isinstance(dy_value, bool) or not isinstance(dy_value, int | float):
        raise ValueError("Action field 'dy' must be numeric.")

    dx = float(dx_value)
    dy = float(dy_value)

    clipped_dx = _clamp(dx, -CONFIG.max_move_delta, CONFIG.max_move_delta)
    clipped_dy = _clamp(dy, -CONFIG.max_move_delta, CONFIG.max_move_delta)

    current_x, current_y = world.get_end_effector_position()
    unclamped_target_x = current_x + clipped_dx
    unclamped_target_y = current_y + clipped_dy

    target_x = _clamp(unclamped_target_x, 0.0, CONFIG.workspace_width)
    target_y = _clamp(unclamped_target_y, 0.0, CONFIG.workspace_height)

    target_position = (target_x, target_y)
    if not world.is_point_reachable(target_position):
        return _reject(requested_action, "Requested move target is not reachable.")
    if not world.is_point_in_bounds(target_position):
        return _reject(requested_action, "Requested move target is outside arm reach.")

    applied_dx = target_x - current_x
    applied_dy = target_y - current_y
    was_clipped = (
        dx != clipped_dx
        or dy != clipped_dy
        or unclamped_target_x != target_x
        or unclamped_target_y != target_y
    )
    workspace_boundary_contact = (
        target_position
        if unclamped_target_x != target_x or unclamped_target_y != target_y
        else None
    )

    return ValidationResult(
        requested_action=requested_action,
        applied_action={"type": "move", "dx": applied_dx, "dy": applied_dy},
        decision="clip" if was_clipped else "accept",
        reason="Move clipped to safe bounds." if was_clipped else "Move accepted.",
        workspace_boundary_contact=workspace_boundary_contact,
    )


def _validate_scan_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate a high-level scan request."""
    direction_value = action.get("direction")
    if not isinstance(direction_value, str):
        raise ValueError("Action field 'direction' must be a string.")

    direction_delta = _SCAN_DIRECTION_DELTAS.get(direction_value)
    if direction_delta is None:
        return _reject(
            requested_action, f"Unsupported scan direction: {direction_value!r}"
        )

    move_result = _validate_move_action(
        world,
        {
            "type": "move",
            "dx": direction_delta[0] * CONFIG.scan_step,
            "dy": direction_delta[1] * CONFIG.scan_step,
        },
        requested_action,
    )

    if move_result.applied_action is None:
        return move_result

    return ValidationResult(
        requested_action=requested_action,
        applied_action={
            "type": "scan",
            "direction": direction_value,
            "dx": move_result.applied_action["dx"],
            "dy": move_result.applied_action["dy"],
        },
        decision=move_result.decision,
        reason=(
            "Scan clipped to safe bounds."
            if move_result.decision == "clip"
            else "Scan accepted."
        ),
        workspace_boundary_contact=move_result.workspace_boundary_contact,
    )


def _validate_open_gripper_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate an open-gripper request"""
    del world, action

    return ValidationResult(
        requested_action=requested_action,
        applied_action={"type": "open_gripper"},
        decision="accept",
        reason="Open gripper accepted.",
    )


def _validate_close_gripper_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate a close-gripper request"""
    del action

    if not world.robot.state.gripper_open:
        return _reject(requested_action, "Close gripper requested while already closed.")

    end_effector_position = world.get_end_effector_position()
    if (
        distance(end_effector_position, world.state.object_position)
        > CONFIG.grasp_radius
    ):
        return _reject(
            requested_action, "Close gripper requested outside grasp radius."
        )

    alignment = get_grasp_alignment(
        world.robot.get_joint_angles(),
        world.state.object_position,
    )
    if not alignment["aligned"]:
        return _reject(
            requested_action,
            "Close gripper requested before wrist orientation was aligned.",
        )

    return ValidationResult(
        requested_action=requested_action,
        applied_action={"type": "close_gripper"},
        decision="accept",
        reason="Close gripper accepted.",
    )


def _validate_orient_gripper_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate a request to align the gripper for pickup."""
    del world

    if set(action) != {"type"}:
        raise ValueError("Orient gripper action does not accept extra fields.")

    return ValidationResult(
        requested_action=requested_action,
        applied_action={"type": "orient_gripper"},
        decision="accept",
        reason="Orient gripper accepted.",
    )


def _validate_hold_action(
    world: World,
    action: Mapping[str, object],
    requested_action: dict[str, object],
) -> ValidationResult:
    """Validate a hold request"""
    del world, action

    return ValidationResult(
        requested_action=requested_action,
        applied_action={"type": "hold"},
        decision="accept",
        reason="Hold action accepted.",
    )


_ACTION_VALIDATORS: Final[dict[ActionType, ValidatorFn]] = {
    "move": _validate_move_action,
    "scan": _validate_scan_action,
    "open_gripper": _validate_open_gripper_action,
    "close_gripper": _validate_close_gripper_action,
    "orient_gripper": _validate_orient_gripper_action,
    "hold": _validate_hold_action,
}


def _reject(requested_action: dict[str, object], reason: str) -> ValidationResult:
    """Build a reject result."""
    return ValidationResult(
        requested_action=requested_action,
        applied_action=None,
        decision="reject",
        reason=reason,
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a value to a closed interval."""
    return max(lower, min(value, upper))
