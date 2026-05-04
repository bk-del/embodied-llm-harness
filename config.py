from dataclasses import dataclass

@dataclass(frozen=True) 
class Config: 
    """Store project wide constraints"""
    workspace_width: float = 1.0
    workspace_height: float = 1.0 
    
    base_x: float = 0.5
    base_y: float = 0.5 
    link_lengths: tuple[float, float, float] = (0.22, 0.18, 0.12) 
    start_joint_angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    
    sensor_radius: float = 0.18
    
    grasp_radius: float = 0.04
    drop_radius: float = 0.06
    blue_zone_radius: float = 0.06
    green_zone_radius: float = 0.06
    orientation_tolerance_rad: float = 0.35
    
    object_spawn_margin: float = 0.02
    zone_spawn_margin: float = 0.08
    entity_min_separation: float = 0.12
    max_sampling_attempts: int = 1000
    
    step_budget: int = 150
    max_move_delta: float = 0.08
    scan_step: float = 10 
    
    initial_stage: str = "search"
    initial_objective: str = "Find the object and place it in the green zone."
    
    search_grid_rows: int = 4
    search_grid_cols: int = 4
    recent_action_history_size: int = 5
    memory_confidence_threshold: float = 0.7

    
    
             
CONFIG = Config()
    
    