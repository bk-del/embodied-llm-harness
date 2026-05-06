from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil, hypot

from config import CONFIG
from env.kinematics import InverseKinematicsResult, Point2D, solve_inverse_kinematics
from env.observation import TransitionFeedback
from env.validator import ValidationResult
from env.world import World

MotionStepCallback = Callable[[], None]


def execute_action(
    world: World,
    validation_result: ValidationResult,
    on_motion_step: MotionStepCallback | None = None,
) -> TransitionFeedback:
    """Apply validated action to the world and return transition feedback"""
    if validation_result.decision == "reject":
        world.increment_step()
        return _build_feedback(validation_result)

    applied_action = validation_result.applied_action
    if applied_action is None:
        world.increment_step()
        return _build_feedback(
            ValidationResult(
                requested_action=validation_result.requested_action,
                applied_action=None,
                decision="reject",
                reason="Validated action has no executable",
            )
        )

    action_type = applied_action.get("type")
    if action_type == "move" or action_type == "scan":
        feedback = _execute_move_like_action(
            world,
            validation_result,
            applied_action,
            on_motion_step,
        )
    elif action_type == "open_gripper":
        feedback = _execute_open_gripper_action(world, validation_result)
    elif action_type == "close_gripper":
        feedback = _execute_close_gripper_action(world, validation_result)
    elif action_type == "hold":
        feedback = _build_feedback(validation_result)
    else:
        feedback = _build_feedback(
            ValidationResult(
                requested_action=validation_result.requested_action,
                applied_action=None,
                decision="reject",
                reason=f"Unsupported executable action type: {action_type!r}",
            )
        )

    world.increment_step()
    return feedback


def _execute_move_like_action(
    world: World,
    validation_result: ValidationResult,
    applied_action: dict[str, object],
    on_motion_step: MotionStepCallback | None,
) -> TransitionFeedback:
    """Execute a validated move or scan action through IK."""
    dx = applied_action.get("dx")
    dy = applied_action.get("dy")
    if isinstance(dx, bool) or not isinstance(dx, int | float):
        return _build_feedback(
            ValidationResult(
                requested_action=validation_result.requested_action,
                applied_action=None,
                decision="reject",
                reason="Executable action field 'dx' must be numeric.",
            )
        )
    if isinstance(dy, bool) or not isinstance(dy, int | float):
        return _build_feedback(
            ValidationResult(
                requested_action=validation_result.requested_action,
                applied_action=None,
                decision="reject",
                reason="Executable action field 'dy' must be numeric.",
            )
        )

    planned_joint_angles = _plan_motion(world, float(dx), float(dy))
    if planned_joint_angles is None:
        return _build_feedback(
            ValidationResult(
                requested_action=validation_result.requested_action,
                applied_action=None,
                decision="reject",
                reason="Validated move could not be executed by inverse kinematics.",
            )
        )

    for joint_angles in planned_joint_angles:
        world.robot.set_joint_angles(joint_angles)
        _update_held_object_position(world)
        if on_motion_step is not None:
            on_motion_step()

    return _build_feedback(validation_result)


def _plan_motion(world: World, dx: float, dy: float) -> list[list[float]] | None:
    """Pre-solve all substep IK targets before mutating world state."""
    start_x, start_y = world.get_end_effector_position()
    substep_count = _compute_substep_count(dx, dy)

    planned_joint_angles: list[list[float]] = []
    seed_angles = world.robot.get_joint_angles()

    for substep_index in range(1, substep_count + 1):
        progress = substep_index / substep_count
        target_position = (
            start_x + dx * progress,
            start_y + dy * progress,
        )
        ik_result = _solve_for_target(target_position, seed_angles)
        if not ik_result.success:
            return None

        planned_joint_angles.append(ik_result.joint_angles)
        seed_angles = ik_result.joint_angles

    return planned_joint_angles


def _compute_substep_count(dx: float, dy: float) -> int:
    """Compute how many smooth motion substeps are needed for a delta."""
    distance = hypot(dx, dy)
    if distance == 0.0:
        return 1

    substep_delta = max(CONFIG.motion_substep_delta, 1e-9)
    return max(1, ceil(distance / substep_delta))


def _execute_open_gripper_action(
    world: World,
    validation_result: ValidationResult,
) -> TransitionFeedback:
    """Execute an open-gripper action."""
    world.robot.open_gripper()

    if world.robot.state.holding_object:
        world.robot.set_holding_object(False)
        world.state.object_position = world.get_end_effector_position()

    return _build_feedback(validation_result)


def _execute_close_gripper_action(
    world: World,
    validation_result: ValidationResult,
) -> TransitionFeedback:
    """Execute a close-gripper action."""
    world.robot.close_gripper()
    world.robot.set_holding_object(True)
    world.state.object_position = world.get_end_effector_position()

    return _build_feedback(validation_result)


def _solve_for_target(
    target_position: Point2D,
    initial_joint_angles: Sequence[float],
) -> InverseKinematicsResult:
    """Solve IK for a target with a small fallback seed set."""
    initial_seed = tuple(float(angle) for angle in initial_joint_angles)
    if len(initial_seed) != 3:
        raise ValueError("Expected 3 initial joint angles.")

    seed_candidates: list[tuple[float, float, float]] = [
        initial_seed,
        CONFIG.start_joint_angles,
    ]

    best_result = None
    seen_seeds: set[tuple[float, float, float]] = set()

    for seed in seed_candidates:
        if seed in seen_seeds:
            continue
        seen_seeds.add(seed)

        result = solve_inverse_kinematics(
            target_position=target_position,
            initial_joint_angles=seed,
        )
        if result.success:
            return result

        if best_result is None or result.final_error < best_result.final_error:
            best_result = result

    if best_result is None:
        raise ValueError("No inverse kinematics seed candidates were available.")

    return best_result


def _update_held_object_position(world: World) -> None:
    """Attach the object to the end effector while it is held."""
    if world.robot.state.holding_object:
        world.state.object_position = world.get_end_effector_position()


def _build_feedback(validation_result: ValidationResult) -> TransitionFeedback:
    """Convert a validation result into observation feedback."""
    return TransitionFeedback(
        requested_action=validation_result.requested_action,
        applied_action=validation_result.applied_action,
        validator_decision=validation_result.decision,
        validator_reason=validation_result.reason,
    )
