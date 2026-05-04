from __future__ import annotations

import random 
from dataclasses import dataclass
from collections.abc import Sequence

from config import CONFIG
from env.kinematics import distance, get_end_effector_position 
from env.robot import Robot

Point2D = tuple[float, float]

@dataclass(frozen=True) 
class Zone: 
    """Represent a circular task zone in the workspace."""
    
    name: str
    center: Point2D
    radius: float
    
@dataclass
class WorldState:
    """Store mutable episode-level world state."""
    
    step_count: int
    stage: str
    objective: str
    object_position: Point2D
    blue_zone: Zone
    green_zone: Zone 

class World:
    """Own the robot, entities, and episode reset state."""
    
    def __init__(self, seed: int | None = None) -> None: 
        """Initialize the world and create first episode"""
        
        self.rng = random.Random(seed) 
        self.robot = Robot() 
        self.state = self._build_initial_state()
        
    def reset(self, seed: int | None = None) -> None: 
        """Reset the world to a new randomized episode"""
        if seed is not None: 
            self.rng.seed(seed) 
            
        self.robot.reset()
        self.state = self._build_inital_state()
        
    def increment_step(self) -> None: 
        """Advance the epsiode step counter"""
        self.state.step_count +=1
        
    def get_end_effector_position(self) -> Point2D: 
        """Return the current end effector position"""
        
        return get_end_effector_position(self.robot.get_joint_angles())
    
    def is_point_in_bounds(self, point: Point2D) -> bool: 
        """Check if point lies within arms max reach"""
        
        base = (CONFIG.base_x, CONFIG.base_y) 
        max_reach = sum(CONFIG.link_lengths) 
        return distance(base, point) <= max_reach
    
    def is_point_reachable(self, point: Point2D) -> bool: 
        """Check if a point is within robots max reach."""
        x,y = point
        return 0.0 <= x <= CONFIG.workspace_width and 0.0 <= y <= CONFIG.workspace_height
    
    def to_dict(self) -> dict[str, object]:
        """Return a structured snapshot of the world state."""
        return {
            "step_count": self.state.step_count,
            "stage": self.state.stage,
            "objective": self.state.objective,
            "object_position": self.state.object_position,
            "blue_zone": {
                "name": self.state.blue_zone.name,
                "center": self.state.blue_zone.center,
                "radius": self.state.blue_zone.radius,
            },
            "green_zone": {
                "name": self.state.green_zone.name,
                "center": self.state.green_zone.center,
                "radius": self.state.green_zone.radius,
            },
            "robot": self.robot.to_dict(),
        }
        
    def _build_initial_state(self) -> WorldState:
        """Create a new valid randomized episode state."""
        blue_center = self._sample_valid_point(margin=CONFIG.zone_spawn_margin)

        green_center = self._sample_valid_point(
            margin=CONFIG.zone_spawn_margin,
            existing_points=[blue_center],
            min_separation=CONFIG.entity_min_separation,
        )

        object_position = self._sample_valid_point(
            margin=CONFIG.object_spawn_margin,
            existing_points=[blue_center, green_center],
            min_separation=CONFIG.entity_min_separation,
        )

        return WorldState(
            step_count=0,
            stage=CONFIG.initial_stage,
            objective=CONFIG.initial_objective,
            object_position=object_position,
            blue_zone=Zone(
                name="blue",
                center=blue_center,
                radius=CONFIG.blue_zone_radius,
            ),
            green_zone=Zone(
                name="green",
                center=green_center,
                radius=CONFIG.green_zone_radius,
            ),
        )

    def _sample_valid_point(
        self,
        margin: float,
        existing_points: Sequence[Point2D] = (),
        min_separation: float = 0.0,
    ) -> Point2D:
        """Sample a reachable in-bounds point with required separation."""
        x_min = margin
        x_max = CONFIG.workspace_width - margin
        y_min = margin
        y_max = CONFIG.workspace_height - margin

        if x_min >= x_max or y_min >= y_max:
            raise ValueError("Invalid spawn margin for workspace size.")

        for _ in range(CONFIG.max_sampling_attempts):
            candidate = (
                self.rng.uniform(x_min, x_max),
                self.rng.uniform(y_min, y_max),
            )

            if not self.is_point_in_bounds(candidate):
                continue

            if not self.is_point_reachable(candidate):
                continue

            if self._is_far_enough(candidate, existing_points, min_separation):
                return candidate

        raise RuntimeError("Failed to sample a valid world point.")

    def _is_far_enough(
        self,
        candidate: Point2D,
        existing_points: Sequence[Point2D],
        min_separation: float,
    ) -> bool:
        """Check whether a candidate point is far enough from other points."""
        return all(
            distance(candidate, point) >= min_separation
            for point in existing_points
        )
        

            
        