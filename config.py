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
    step_budget: int = 150
    
    max_move_delta: float = 0.08
    scan_step: float = 10 
             
CONFIG = Config()
    
    