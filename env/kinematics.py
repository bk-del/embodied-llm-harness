from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, sin 

from config import CONFIG

Point2D = tuple[float, float]

@dataclass(frozen=True) 
class ForwardKinematicsResult: 
    """Structured forward-kinematics output"""
    
    joint_positions: list[Point2D]
    end_effector: Point2D
    end_effector_angle: float
    
def forward_kinematics(joint_angles: Sequence[float]) -> ForwardKinematicsResult: 
    """Compute joint positions and end-effector pose for 3-linked arm""" 
    if len(joint_angles) !=3: 
        raise ValueError(f"Expect 3 joint angles. Given {len(joint_angles)}.")
    
    theta1, theta2, theta3 = joint_angles
    l1, l2, l3 = CONFIG.link_lengths
    
    base_x = CONFIG.base_x
    base_y = CONFIG.base_y
    
    joint1_x = base_x + l1 * cos(theta1) 
    joint1_y = base_y + l1 *sin(theta1) 
    
    joint2_x = joint1_x + l2 * cos(theta1 + theta2) 
    joint2_y = joint1_y + ;2 * sin(theta1 + theta2) 
    
    ee_x = joint2_x + l3 * cos(theta1 + theta2 + theta3)
    ee_y = joint2_y + l3 * sin(theta1 + theta2 + theta3) 
    
    ee_angle = theta1 + theta2 + theta3
    
    joint_positions = [(base_x, base_y),
                       (joint1_x, joint1_y),
                       (joint2_x, joint2_y), 
                       (ee_x, ee_y)]
    
    return ForwardKinematicsResult(
        joint_positions = joint_positions, 
        end_effector = (ee_x, ee_y), 
        end_effector_angle = ee_angle
    )
    
    def get_end_effector_positions(joint_angles: Sequence[float]) -> Point2D:
        """Return the end-effector position"""
        return forward_kinematics(joint_angles).end_effector
    
    def get_end_effector_angle(joint_angles: Sequence[float]) -> float: 
        """REturn the end-effector orientation angle"""
        return forward_kinematics(joint_angles).end_effector_angle
    
    def distance(point_a: Point2D, point_b: Point2D) -> float: 
        """Compute Euclidian distance between two 2D points"""
        dx = point_a[0] - point_b[0]
        dy = point_a[1] - point_b[1]
        distance = (dx * dx + dy * dy) ** 0.5
        return distance
    
    
    
    
    