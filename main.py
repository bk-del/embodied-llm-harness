from __future__ import annotations

import argparse
import traceback
from typing import TYPE_CHECKING, cast

from config import CONFIG
from env.executor import execute_action
from env.memory import EntityEstimate, EpisodeMemory
from env.observation import TransitionFeedback, build_observation, collect_local_detections
from env.stages import is_terminal_stage, update_stage
from env.validator import validate_action
from env.world import World
from tracking_logger import track_terminal_output

if TYPE_CHECKING:
    from agent.llm_agent import AgentDecision


def run_manual(seed: int | None = None) -> None:
    """Run the manual control loop with live rendering."""
    from ui.renderer import WorldRenderer

    world = World(seed=seed)
    memory = EpisodeMemory()
    transition_feedback: TransitionFeedback | None = None
    renderer = WorldRenderer()

    memory.mark_position_explored(world.get_end_effector_position())
    memory.update_from_detections(collect_local_detections(world))
    update_stage(world, memory)

    renderer.render(world, memory)

    try:
        while True:
            observation = build_observation(world, memory, transition_feedback)
            _print_manual_state(observation, world, memory)

            current_stage = world.state.stage
            if is_terminal_stage(current_stage):
                print(f"Final stage: {current_stage}")
                break

            try:
                action = _prompt_manual_action()
            except ValueError as exc:
                message = str(exc)
                if message != "Help shown.":
                    print(f"Invalid command: {message}")
                continue

            if action is None:
                print("Exiting manual mode.")
                break

            validation_result = validate_action(world, action)
            transition_feedback = execute_action(
                world,
                validation_result,
                on_motion_step=lambda: renderer.render(world, memory),
            )
            _record_learned_wall_contact(memory, validation_result, transition_feedback)

            memory.mark_position_explored(world.get_end_effector_position())
            memory.update_from_detections(collect_local_detections(world))
            update_stage(world, memory)

            renderer.render(world, memory)

    finally:
        renderer.close()


def run_agent(seed: int | None = None) -> None:
    """Run the LLM agent control loop with live rendering."""
    from agent.llm_agent import LLMAgent
    from ui.renderer import WorldRenderer

    world = World(seed=seed)
    memory = EpisodeMemory()
    transition_feedback: TransitionFeedback | None = None
    renderer = WorldRenderer()
    agent = LLMAgent()
    consecutive_agent_errors = 0

    memory.mark_position_explored(world.get_end_effector_position())
    memory.update_from_detections(collect_local_detections(world))
    update_stage(world, memory)

    renderer.render(world, memory)

    try:
        while True:
            observation = build_observation(world, memory, transition_feedback)
            _print_manual_state(observation, world, memory)

            current_stage = world.state.stage
            if is_terminal_stage(current_stage):
                print(f"Final stage: {current_stage}")
                break

            decision = agent.choose_action(observation)
            _print_agent_decision(decision)

            if decision.error is not None:
                consecutive_agent_errors += 1
                if decision.raw_response is None:
                    print("Stopping agent mode because the model call could not run.")
                    break
                if consecutive_agent_errors >= 3:
                    print("Stopping agent mode after 3 consecutive agent errors.")
                    break
            else:
                consecutive_agent_errors = 0

            action = decision.action
            validation_result = validate_action(world, action)
            transition_feedback = execute_action(
                world,
                validation_result,
                on_motion_step=lambda: renderer.render(world, memory),
            )
            _record_learned_wall_contact(memory, validation_result, transition_feedback)

            memory.mark_position_explored(world.get_end_effector_position())
            memory.update_from_detections(collect_local_detections(world))
            update_stage(world, memory)

            renderer.render(world, memory)

    finally:
        renderer.close()


def run_replay() -> None:
    """Run the replay mode placeholder."""
    print("Replay mode is not implemented yet.")


def _prompt_manual_action() -> dict[str, object] | None:
    """Read and parse one manual command."""
    raw_command = input(
        "Enter action "
        "(move <dx> <dy> | scan <direction> | open | close | orient | hold | help | quit): "
    ).strip()

    if not raw_command:
        raise ValueError("Command cannot be empty.")

    lowered = raw_command.lower()
    if lowered in {"quit", "exit"}:
        return None
    if lowered == "help":
        _print_manual_help()
        raise ValueError("Help shown.")
    if lowered == "hold":
        return {"type": "hold"}
    if lowered == "open":
        return {"type": "open_gripper"}
    if lowered == "close":
        return {"type": "close_gripper"}
    if lowered == "orient":
        return {"type": "orient_gripper"}

    parts = raw_command.split()
    command = parts[0].lower()

    if command == "move":
        if len(parts) != 3:
            raise ValueError("Move command must be: move <dx> <dy>")
        try:
            dx = float(parts[1])
            dy = float(parts[2])
        except ValueError as exc:
            raise ValueError("Move command requires numeric dx and dy.") from exc
        return {"type": "move", "dx": dx, "dy": dy}

    if command == "scan":
        if len(parts) != 2:
            raise ValueError("Scan command must be: scan <direction>")
        return {"type": "scan", "direction": parts[1].lower()}

    raise ValueError(f"Unknown command: {parts[0]!r}")


def _print_manual_help() -> None:
    """Print the manual command help."""
    print("Commands:")
    print("  move <dx> <dy>")
    print("  scan <direction>")
    print("  open")
    print("  close")
    print("  orient")
    print("  hold")
    print("  quit")
    print("Valid scan directions:")
    print("  up, down, left, right, up_left, up_right, down_left, down_right")


def _print_agent_decision(decision: AgentDecision) -> None:
    """Print one LLM decision summary."""
    print("Agent decision:")
    if decision.thought:
        print(f"  Thought: {decision.thought}")
    print(f"  Action: {decision.action}")
    if decision.error:
        print(f"  Agent error: {decision.error}")


def _print_manual_state(
    observation: dict[str, object],
    world: World,
    memory: EpisodeMemory,
) -> None:
    """Print a compact summary of the current manual state."""
    episode = _get_dict_section(observation, "episode")
    arm = _get_dict_section(observation, "arm")
    relative_state = _get_dict_section(observation, "relative_state")
    search_memory = _get_dict_section(observation, "search_memory")
    available_actions = _get_dict_section(observation, "available_actions")
    known_entities = _get_dict_section(observation, "known_entities")
    task_readiness = _get_dict_section(observation, "task_readiness")
    recommended_actions = _get_dict_section(observation, "recommended_actions")
    feedback = _get_dict_section(observation, "transition_feedback")

    step = episode["step"]
    step_budget_remaining = episode["step_budget_remaining"]
    stage = episode["stage"]

    grasp_alignment = _get_dict_section(arm, "grasp_alignment")
    gripper_open = arm["gripper_open"]
    holding_object = arm["holding_object"]

    validator_decision = feedback["validator_decision"]
    validator_reason = feedback["validator_reason"]
    end_effector_position = world.get_end_effector_position()
    current_relative_position = _get_dict_section(relative_state, "current_position")
    current_relative_dx = _get_numeric_field(current_relative_position, "dx")
    current_relative_dy = _get_numeric_field(current_relative_position, "dy")
    action_types = available_actions.get("action_types")
    scan_directions = available_actions.get("scan_directions")

    print()
    print(f"Step: {step} | Remaining: {step_budget_remaining} | Stage: {stage}")
    print(
        "End effector: "
        f"({end_effector_position[0]:.4f}, {end_effector_position[1]:.4f}) | "
        "Relative: "
        f"({current_relative_dx:.4f}, "
        f"{current_relative_dy:.4f}) | "
        f"Gripper open: {gripper_open} | Holding: {holding_object}"
    )
    orientation_error_value = grasp_alignment["orientation_error"]
    aligned_value = grasp_alignment["aligned"]
    if orientation_error_value is None or aligned_value is None:
        print("Grasp alignment: object unknown")
    else:
        if isinstance(orientation_error_value, bool) or not isinstance(
            orientation_error_value, int | float
        ):
            raise ValueError("Expected arm.grasp_alignment.orientation_error to be numeric.")
        if not isinstance(aligned_value, bool):
            raise ValueError("Expected arm.grasp_alignment.aligned to be a boolean.")
        print(
            "Grasp alignment: "
            f"error {float(orientation_error_value):.3f} rad | "
            f"aligned: {aligned_value}"
        )
    print(
        "Known entities | "
        f"Object: {_format_entity_estimate(memory.state.known_object)} | "
        f"Green: {_format_entity_estimate(memory.state.known_green_zone)}"
    )
    print(
        "Current target vectors | "
        f"Object: {_format_current_pose_vector(known_entities, 'object')} | "
        f"Green: {_format_current_pose_vector(known_entities, 'green_zone')}"
    )
    print(
        "Task readiness | "
        f"within grasp: {task_readiness['within_grasp_radius']} | "
        f"can grasp: {task_readiness['can_attempt_grasp_now']} | "
        f"can align: {task_readiness['can_align_gripper_now']} | "
        f"can pick up: {task_readiness['can_pick_up_now']}"
    )
    print(
        "Recommended | "
        f"approach: {recommended_actions['approach_object_move']} | "
        f"transport: {recommended_actions['transport_green_zone_move']}"
    )
    search_counts = _count_search_memory_states(search_memory)
    if not isinstance(scan_directions, list):
        raise ValueError("Expected available_actions.scan_directions to be a list.")
    if not isinstance(action_types, list):
        raise ValueError("Expected available_actions.action_types to be a list.")
    print(
        "Search memory: "
        f"{search_counts['angle_bins']} angle bins | "
        f"{search_counts['radial_bands']} radial bands | "
        f"explored {search_counts['explored']} | "
        f"partial {search_counts['partially_explored']} | "
        f"unknown {search_counts['unknown']} | "
        f"wall cells {search_counts['wall_contact']} | "
        f"actions: {', '.join(str(action_type) for action_type in action_types)} | "
        f"scans: {', '.join(str(direction) for direction in scan_directions)}"
    )
    print(f"Last feedback: {validator_decision} | {validator_reason}")


def _format_entity_estimate(entity: EntityEstimate | None) -> str:
    """Format an entity estimate for terminal output."""
    if entity is None:
        return "unknown"

    position = entity.position
    return f"({position[0]:.4f}, {position[1]:.4f}) @ {entity.confidence:.2f}"


def _format_current_pose_vector(known_entities: dict[str, object], entity_key: str) -> str:
    entity = known_entities.get(entity_key)
    if not isinstance(entity, dict) or entity.get("known") is not True:
        return "unknown"

    vector = entity.get("relative_to_current_pose")
    if not isinstance(vector, dict):
        return "invalid"

    dx = vector.get("dx")
    dy = vector.get("dy")
    distance_value = vector.get("distance")
    if (
        isinstance(dx, bool)
        or isinstance(dy, bool)
        or isinstance(distance_value, bool)
        or not isinstance(dx, int | float)
        or not isinstance(dy, int | float)
        or not isinstance(distance_value, int | float)
    ):
        return "invalid"

    return f"dx {float(dx):.4f}, dy {float(dy):.4f}, dist {float(distance_value):.4f}"


def _count_search_memory_states(search_memory: dict[str, object]) -> dict[str, int]:
    """Count polar occupancy states for terminal debugging."""
    bins = search_memory.get("bins")
    if not isinstance(bins, list):
        raise ValueError("Expected search_memory.bins to be a list.")

    counts = {
        "angle_bins": len(bins),
        "radial_bands": 0,
        "explored": 0,
        "partially_explored": 0,
        "unknown": 0,
        "wall_contact": 0,
    }
    for bin_entry in bins:
        if not isinstance(bin_entry, dict):
            raise ValueError("Expected each search memory bin to be a dictionary.")
        bands = bin_entry.get("bands")
        if not isinstance(bands, list):
            raise ValueError("Expected search memory bin bands to be a list.")
        counts["radial_bands"] = max(counts["radial_bands"], len(bands))
        for band in bands:
            if not isinstance(band, dict):
                raise ValueError("Expected each search memory band to be a dictionary.")
            coverage = band.get("coverage")
            if coverage not in {"explored", "partially_explored", "unknown"}:
                raise ValueError(f"Unexpected search memory coverage: {coverage!r}")
            if band.get("wall_contact") is True:
                counts["wall_contact"] += 1
            counts[str(coverage)] += 1

    return counts


def _record_learned_wall_contact(
    memory: EpisodeMemory,
    validation_result: object,
    feedback: TransitionFeedback,
) -> None:
    """Store wall evidence only after a workspace-boundary clip is experienced."""
    if feedback.validator_decision != "clip":
        return
    contact = getattr(validation_result, "workspace_boundary_contact", None)
    if not isinstance(contact, tuple | list) or len(contact) != 2:
        return
    x, y = contact
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or not isinstance(x, int | float)
        or not isinstance(y, int | float)
    ):
        return
    memory.mark_wall_contact((float(x), float(y)))


def _get_dict_section(observation: dict[str, object], key: str) -> dict[str, object]:
    """Return a dictionary section from an observation."""
    value = observation.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Observation field {key!r} must be a dictionary.")
    return cast(dict[str, object], value)


def _get_numeric_field(data: dict[str, object], key: str) -> float:
    """Return a numeric field from a dictionary section."""
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected {key!r} to be numeric.")
    return float(value)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Embodied LLM harness")
    parser.add_argument(
        "--mode",
        choices=("manual", "agent", "replay"),
        default="manual",
        help="Which mode to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic world placement.",
    )
    return parser.parse_args()


def _run_selected_mode() -> None:
    """Run the selected harness mode."""
    args = parse_args()

    print("Starting embodied-llm-harness")
    print(
        "Workspace: "
        f"{CONFIG.workspace_width:.2f} x {CONFIG.workspace_height:.2f} | "
        f"Max move delta: {CONFIG.max_move_delta:.2f} | "
        f"Step budget: {CONFIG.step_budget}"
    )

    if args.mode == "manual":
        run_manual(seed=args.seed)
    elif args.mode == "agent":
        run_agent(seed=args.seed)
    else:
        run_replay()


def main() -> None:
    """Run the harness while tracking terminal output to disk."""
    with track_terminal_output():
        try:
            _run_selected_mode()
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
