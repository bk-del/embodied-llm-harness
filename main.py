import argparse

from config import CONFIG

def run_manual() -> None: 
    print("Starting manual mode...")
    print("Manual control is not implemented yet.")
    
def run_agent() -> None: 
    print("Starting agent mode...") 
    print("LLM agent loop is not implemented yet.") 
    
def run_replay() -> None: 
    print("Starting replay mode ...") 
    print("Replay is not implemented yet.") 

def parse_args() -> argparse.Namespace: 
    parser = argparse.ArgumentParser(description="Embodied LLM Harness")
    parser.add_argument(
        "--mode", 
        choices=["manual", "agent", "replay"],
        default="manual", 
        help="Mode to run the harness in"
    ) 
    return parser.parse_args()



def main():
    args = parse_args() 
    
    print("Embodied LLM Harness Configuration:") 
    print(f"Mode: {args.mode}")
    print(f"Workspace: {CONFIG.workspace_width} x {CONFIG.workspace_height}")
    print(f"Robot Base: ({CONFIG.base_x}, {CONFIG.base_y})")
    print(f"Link Lengths: {CONFIG.link_lengths}")
    print(f"Start Joint Angles: {CONFIG.start_joint_angles}")
    print(f"Sensor Radius: {CONFIG.sensor_radius}")
    print(f"Step Budget: {CONFIG.step_budget}")
    
    if args.mode == "manual": 
        run_manual() 
    elif args.mode == "agent":
        run_agent()
    else: 
        run_replay()
    


if __name__ == "__main__":
    main()
