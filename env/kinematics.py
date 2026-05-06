from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import acos, atan2, cos, hypot, isfinite, pi, sin, sqrt

from config import CONFIG

Point2D = tuple[float, float]
Jacobian2x3 = tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class ForwardKinematicsResult:
    """Structured forward kinematics output."""

    joint_positions: tuple[Point2D, Point2D, Point2D, Point2D]
    end_effector_position: Point2D
    end_effector_angle: float


@dataclass(frozen=True)
class InverseKinematicsResult:
    """Inverse kinematics solve result."""

    joint_angles: list[float]
    success: bool
    iterations: int
    final_error: float
    near_singularity: bool


def forward_kinematics(joint_angles: Sequence[float]) -> ForwardKinematicsResult:
    """Compute joint positions and gripper-center pose for a 3-link arm."""
    theta_1, theta_2, theta_3 = _require_three_angles(joint_angles)
    l1, l2, l3 = CONFIG.link_lengths
    tool_offset = CONFIG.gripper_finger_length

    base_x = CONFIG.base_x
    base_y = CONFIG.base_y

    theta_12 = theta_1 + theta_2
    theta_123 = theta_12 + theta_3

    joint1_x = base_x + l1 * cos(theta_1)
    joint1_y = base_y + l1 * sin(theta_1)

    joint2_x = joint1_x + l2 * cos(theta_12)
    joint2_y = joint1_y + l2 * sin(theta_12)

    wrist_x = joint2_x + l3 * cos(theta_123)
    wrist_y = joint2_y + l3 * sin(theta_123)

    ee_x = wrist_x + tool_offset * cos(theta_123)
    ee_y = wrist_y + tool_offset * sin(theta_123)

    joint_positions = (
        (base_x, base_y),
        (joint1_x, joint1_y),
        (joint2_x, joint2_y),
        (wrist_x, wrist_y),
    )

    return ForwardKinematicsResult(
        joint_positions=joint_positions,
        end_effector_position=(ee_x, ee_y),
        end_effector_angle=theta_123,
    )


def get_end_effector_position(joint_angles: Sequence[float]) -> Point2D:
    """Return the end-effector position."""
    return forward_kinematics(joint_angles).end_effector_position


def get_end_effector_angle(joint_angles: Sequence[float]) -> float:
    """Return the end-effector orientation angle."""
    return forward_kinematics(joint_angles).end_effector_angle


def get_grasp_target_angle(object_position: Point2D) -> float:
    """Return the deterministic wrist angle for grasping an object."""
    object_x, object_y = object_position
    return atan2(object_y - CONFIG.base_y, object_x - CONFIG.base_x)


def get_orientation_error(current_angle: float, target_angle: float) -> float:
    """Return the smallest absolute angular error."""
    return abs(_angle_difference(target_angle, current_angle))


def get_grasp_alignment(
    joint_angles: Sequence[float],
    object_position: Point2D,
) -> dict[str, object]:
    """Return the current wrist alignment state for grasping an object."""
    current_angle = get_end_effector_angle(joint_angles)
    target_angle = get_grasp_target_angle(object_position)
    orientation_error = get_orientation_error(current_angle, target_angle)

    return {
        "target_wrist_angle": target_angle,
        "current_wrist_angle": current_angle,
        "orientation_error": orientation_error,
        "aligned": orientation_error <= CONFIG.orientation_tolerance_rad,
    }


def solve_inverse_kinematics(
    target_position: Point2D,
    initial_joint_angles: Sequence[float] | None = None,
) -> InverseKinematicsResult:
    """Solve inverse kinematics with damped least squares."""
    if initial_joint_angles is None:
        angles = list(CONFIG.start_joint_angles)
    else:
        angles = list(_require_three_angles(initial_joint_angles))

    target_x, target_y = target_position
    near_singularity = False

    for iteration in range(CONFIG.ik_max_iterations + 1):
        current_x, current_y = get_end_effector_position(angles)
        error_x = target_x - current_x
        error_y = target_y - current_y
        final_error = hypot(error_x, error_y)

        if final_error <= CONFIG.ik_position_tolerance:
            return InverseKinematicsResult(
                joint_angles=angles,
                success=True,
                iterations=iteration,
                final_error=final_error,
                near_singularity=near_singularity,
            )

        if iteration == CONFIG.ik_max_iterations:
            break

        jacobian = _compute_jacobian(angles)
        if _jacobian_measure(jacobian) <= CONFIG.ik_singularity_threshold:
            near_singularity = True

        delta_1, delta_2, delta_3 = _solve_damped_least_squares_step(
            jacobian=jacobian,
            error=(error_x, error_y),
        )

        next_angles: list[float] = []
        for angle, delta in zip(angles, (delta_1, delta_2, delta_3), strict=True):
            scaled_delta = CONFIG.ik_step_scale * delta
            clamped_delta = _clamp(
                scaled_delta,
                -CONFIG.ik_max_joint_delta,
                CONFIG.ik_max_joint_delta,
            )
            next_angles.append(_normalize_angle(angle + clamped_delta))
        angles = next_angles

    current_position = get_end_effector_position(angles)
    final_error = distance(current_position, target_position)

    return InverseKinematicsResult(
        joint_angles=angles,
        success=False,
        iterations=CONFIG.ik_max_iterations,
        final_error=final_error,
        near_singularity=near_singularity,
    )


def solve_inverse_kinematics_pose(
    target_position: Point2D,
    target_angle: float,
    initial_joint_angles: Sequence[float] | None = None,
) -> InverseKinematicsResult:
    """Analytically solve planar 3-link IK for position plus wrist orientation."""
    if initial_joint_angles is None:
        initial_angles = CONFIG.start_joint_angles
    else:
        initial_angles = _require_three_angles(initial_joint_angles)

    target_x, target_y = target_position
    l1, l2, l3 = CONFIG.link_lengths
    distal_length = l3 + CONFIG.gripper_finger_length

    wrist_target = (
        target_x - distal_length * cos(target_angle),
        target_y - distal_length * sin(target_angle),
    )
    wrist_dx = wrist_target[0] - CONFIG.base_x
    wrist_dy = wrist_target[1] - CONFIG.base_y
    wrist_distance_sq = wrist_dx * wrist_dx + wrist_dy * wrist_dy
    wrist_distance = sqrt(wrist_distance_sq)

    min_reach = abs(l1 - l2)
    max_reach = l1 + l2
    if wrist_distance < min_reach or wrist_distance > max_reach:
        return _failed_pose_result(
            target_position=target_position,
            target_angle=target_angle,
            initial_joint_angles=initial_angles,
        )

    cos_elbow = (wrist_distance_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if not isfinite(cos_elbow) or cos_elbow < -1.0 or cos_elbow > 1.0:
        return _failed_pose_result(
            target_position=target_position,
            target_angle=target_angle,
            initial_joint_angles=initial_angles,
        )

    clamped_cos_elbow = _clamp(cos_elbow, -1.0, 1.0)
    elbow_options = (acos(clamped_cos_elbow), -acos(clamped_cos_elbow))
    candidates: list[tuple[list[float], float, float]] = []

    for theta_2 in elbow_options:
        theta_1 = atan2(wrist_dy, wrist_dx) - atan2(
            l2 * sin(theta_2),
            l1 + l2 * cos(theta_2),
        )
        theta_3 = target_angle - theta_1 - theta_2
        joint_angles = [
            _normalize_angle(theta_1),
            _normalize_angle(theta_2),
            _normalize_angle(theta_3),
        ]
        fk_result = forward_kinematics(joint_angles)
        position_error = distance(fk_result.end_effector_position, target_position)
        orientation_error = get_orientation_error(
            fk_result.end_effector_angle,
            target_angle,
        )
        if (
            position_error <= CONFIG.ik_position_tolerance
            and orientation_error <= CONFIG.orientation_tolerance_rad
        ):
            candidates.append(
                (
                    joint_angles,
                    position_error,
                    _joint_distance(joint_angles, initial_angles),
                )
            )

    if not candidates:
        return _failed_pose_result(
            target_position=target_position,
            target_angle=target_angle,
            initial_joint_angles=initial_angles,
        )

    best_angles, final_error, _ = min(candidates, key=lambda candidate: candidate[2])
    return InverseKinematicsResult(
        joint_angles=best_angles,
        success=True,
        iterations=0,
        final_error=final_error,
        near_singularity=False,
    )


def distance(point_a: Point2D, point_b: Point2D) -> float:
    """Compute Euclidean distance between two 2D points."""
    dx = point_a[0] - point_b[0]
    dy = point_a[1] - point_b[1]
    return hypot(dx, dy)


def _compute_jacobian(joint_angles: Sequence[float]) -> Jacobian2x3:
    """Compute the 2x3 gripper-center position Jacobian for the arm."""
    theta_1, theta_2, theta_3 = _require_three_angles(joint_angles)
    l1, l2, l3 = CONFIG.link_lengths
    tool_offset = CONFIG.gripper_finger_length
    distal_length = l3 + tool_offset

    theta_12 = theta_1 + theta_2
    theta_123 = theta_12 + theta_3

    sin_1 = sin(theta_1)
    cos_1 = cos(theta_1)
    sin_12 = sin(theta_12)
    cos_12 = cos(theta_12)
    sin_123 = sin(theta_123)
    cos_123 = cos(theta_123)

    row_x = (
        -(l1 * sin_1 + l2 * sin_12 + distal_length * sin_123),
        -(l2 * sin_12 + distal_length * sin_123),
        -(distal_length * sin_123),
    )
    row_y = (
        l1 * cos_1 + l2 * cos_12 + distal_length * cos_123,
        l2 * cos_12 + distal_length * cos_123,
        distal_length * cos_123,
    )

    return (row_x, row_y)


def _solve_damped_least_squares_step(
    jacobian: Jacobian2x3,
    error: Point2D,
) -> tuple[float, float, float]:
    """Compute one damped least-squares joint update."""
    row_x, row_y = jacobian
    error_x, error_y = error
    damping_sq = CONFIG.ik_damping * CONFIG.ik_damping

    a_00 = row_x[0] * row_x[0] + row_x[1] * row_x[1] + row_x[2] * row_x[2] + damping_sq
    a_01 = row_x[0] * row_y[0] + row_x[1] * row_y[1] + row_x[2] * row_y[2]
    a_11 = row_y[0] * row_y[0] + row_y[1] * row_y[1] + row_y[2] * row_y[2] + damping_sq

    determinant = a_00 * a_11 - a_01 * a_01
    if abs(determinant) <= 1e-12:
        raise ValueError("Damped least-squares matrix became singular.")

    inverse_scale = 1.0 / determinant
    solved_x = inverse_scale * (a_11 * error_x - a_01 * error_y)
    solved_y = inverse_scale * (-a_01 * error_x + a_00 * error_y)

    delta_1 = row_x[0] * solved_x + row_y[0] * solved_y
    delta_2 = row_x[1] * solved_x + row_y[1] * solved_y
    delta_3 = row_x[2] * solved_x + row_y[2] * solved_y

    return (delta_1, delta_2, delta_3)


def _jacobian_measure(jacobian: Jacobian2x3) -> float:
    """Return a non-negative singularity measure from J J^T."""
    row_x, row_y = jacobian

    jjt_00 = row_x[0] * row_x[0] + row_x[1] * row_x[1] + row_x[2] * row_x[2]
    jjt_01 = row_x[0] * row_y[0] + row_x[1] * row_y[1] + row_x[2] * row_y[2]
    jjt_11 = row_y[0] * row_y[0] + row_y[1] * row_y[1] + row_y[2] * row_y[2]

    determinant = jjt_00 * jjt_11 - jjt_01 * jjt_01
    return max(determinant, 0.0)


def _require_three_angles(joint_angles: Sequence[float]) -> tuple[float, float, float]:
    """Return 3 joint angles as floats."""
    if len(joint_angles) != 3:
        raise ValueError("Expected 3 joint angles.")

    theta_1, theta_2, theta_3 = joint_angles
    return float(theta_1), float(theta_2), float(theta_3)


def _normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + pi) % (2.0 * pi) - pi


def _angle_difference(target_angle: float, current_angle: float) -> float:
    """Return signed angular difference from current to target."""
    return _normalize_angle(target_angle - current_angle)


def _joint_distance(
    joint_angles: Sequence[float],
    reference_angles: Sequence[float],
) -> float:
    """Return an angular distance between two joint configurations."""
    return sqrt(
        sum(
            _angle_difference(angle, reference) ** 2
            for angle, reference in zip(joint_angles, reference_angles, strict=True)
        )
    )


def _failed_pose_result(
    target_position: Point2D,
    target_angle: float,
    initial_joint_angles: Sequence[float],
) -> InverseKinematicsResult:
    """Build a failed pose IK result from the initial configuration."""
    fk_result = forward_kinematics(initial_joint_angles)
    position_error = distance(fk_result.end_effector_position, target_position)
    orientation_error = get_orientation_error(fk_result.end_effector_angle, target_angle)

    return InverseKinematicsResult(
        joint_angles=list(initial_joint_angles),
        success=False,
        iterations=0,
        final_error=max(position_error, orientation_error),
        near_singularity=False,
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a value to a closed interval."""
    return max(lower, min(value, upper))
