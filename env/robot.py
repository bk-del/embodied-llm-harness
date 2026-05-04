from dataclasses import dataclass, field

from config import CONFIG 

@dataclass
class RobotState:
    joint_angles: list[float] = field(default_factory=lambda: list(CONFIG.start_joint_angles))
    gripper_open: bool = True
    holding_object: bool = False
    
class Robot: 
    def __init__(self) -> None: 
        self.base_x = CONFIG.base_x
        self.base_y = CONFIG.base_y
        self.link_lengths = CONFIG.link_lengths
        self.state = RobotState() 
        
    def reset(self) -> None: 
        self.state = RobotState(
            joint_angles = list(CONFIG.start_join_angles), 
            gripper_open = True, 
            holding_object=False
        )
        
    def get_joint_angles(self) -> list[float]: 
        return self.state.joint_angles.copy() 
    
    def set_joint_angles(self, joint_angles: list[float]) -> None: 
        if len(joint_angles != 3): 
            raise ValueError("Expected 3 joint angles")
        
        self.state.joint_angles = joint_angles.copy()
        
    def open_gripper(self) -> None:
        self.state.gripper_open = True
    
    def close_gripper(self) -> None:
        self.state.gripper_open = False
        
    def set_holding_object(self, holding: bool) -> None:
        self.state.holding_object = holding
    
    def to_dict(self) -> dict:
        return {
            "base": {
                "x": self.base_x,
                "y": self.base_y,
            },
            "link_lengths": list(self.link_lengths),
            "joint_angles": self.get_joint_angles(),
            "gripper_open": self.state.gripper_open,
            "holding_object": self.state.holding_object,
        }