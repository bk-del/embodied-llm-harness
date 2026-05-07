from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Store project wide constraints"""

    workspace_width: float = 1.0
    workspace_height: float = 1.0

    base_x: float = 0.5
    base_y: float = 0.5
    link_lengths: tuple[float, float, float] = (0.22, 0.18, 0.12)
    start_joint_angles: tuple[float, float, float] = (-0.8, 1.6, -0.8)

    sensor_radius: float = 0.18

    grasp_radius: float = 0.04
    drop_radius: float = 0.06
    green_zone_radius: float = 0.06
    orientation_tolerance_rad: float = 0.35
    gripper_finger_length: float = 0.045
    gripper_open_width: float = 0.05
    gripper_closed_width: float = 0.018

    object_spawn_margin: float = 0.02
    zone_spawn_margin: float = 0.08
    entity_min_separation: float = 0.12
    max_sampling_attempts: int = 1000

    step_budget: int = 150
    max_move_delta: float = 0.08
    scan_step: float = 0.08
    motion_substep_delta: float = 0.01
    render_pause_seconds: float = 0.02
    ik_max_iterations: int = 60
    ik_position_tolerance: float = 1e-3
    ik_damping: float = 0.05
    ik_step_scale: float = 0.7
    ik_max_joint_delta: float = 0.35
    ik_singularity_threshold: float = 1e-6

    initial_stage: str = "search"
    initial_objective: str = "Find the object and place it in the green zone."

    search_grid_rows: int = 4
    search_grid_cols: int = 4
    coverage_grid_resolution: int = 80
    place_merge_radius: float = 0.05
    experience_graph_observation_places: int = 8
    recent_action_history_size: int = 5
    trajectory_history_size: int = 8
    memory_confidence_threshold: float = 0.7


CONFIG = Config()
