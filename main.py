from __future__ import annotations

import argparse
from typing import cast

from agent.llm_agent import AgentDecision, LLMAgent
from config import CONFIG
from env.executor import execute_action
from env.memory import EpisodeMemory
from env.observation import TransitionFeedback, build_observation
from env.stages import is_terminal_stage, update_stage
from env.validator import validate_action
from env.world import World
from ui.renderer import WorldRenderer


def run_manual(seed: int | None = None) -> None:
    """Run the manual control loop with live rendering."""
    world = World(seed=seed)
    memory = EpisodeMemory()
    transition_feedback: TransitionFeedback | None = None
    renderer = WorldRenderer()

    # Initial memory/stage setup
    memory.mark_position_explored(world.get_end_effector_position())
    initial_observation = build_observation(world, memory, transition_feedback)
    memory.update_from_detections(_get_local_detections(initial_observation))
    update_stage(world, memory)

    renderer.render(world, memory)

    try:
        while True:
            observation = build_observation(world, memory, transition_feedback)
            _print_manual_state(observation)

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

            step_before = world.state.step_count
            stage_before = world.state.stage
            start_position = world.get_end_effector_position()
            memory.record_action(action)
            validation_result = validate_action(world, action)
            transition_feedback = execute_action(
                world,
                validation_result,
                on_motion_step=lambda: renderer.render(world, memory),
            )
            _record_trajectory(
                memory,
                step=step_before,
                stage=stage_before,
                start_position=start_position,
                end_position=world.get_end_effector_position(),
                feedback=transition_feedback,
                fallback_action=action,
            )

            memory.mark_position_explored(world.get_end_effector_position())
            post_observation = build_observation(world, memory, transition_feedback)
            memory.update_from_detections(_get_local_detections(post_observation))
            update_stage(world, memory)

            renderer.render(world, memory)

    finally:
        renderer.close()


def run_agent(seed: int | None = None) -> None:
    """Run the LLM agent control loop with live rendering."""
    world = World(seed=seed)
    memory = EpisodeMemory()
    transition_feedback: TransitionFeedback | None = None
    renderer = WorldRenderer()
    agent = LLMAgent()
    consecutive_agent_errors = 0

    memory.mark_position_explored(world.get_end_effector_position())
    initial_observation = build_observation(world, memory, transition_feedback)
    memory.update_from_detections(_get_local_detections(initial_observation))
    update_stage(world, memory)

    renderer.render(world, memory)

    try:
        while True:
            observation = build_observation(world, memory, transition_feedback)
            _print_manual_state(observation)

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
            step_before = world.state.step_count
            stage_before = world.state.stage
            start_position = world.get_end_effector_position()
            memory.record_action(action)
            validation_result = validate_action(world, action)
            transition_feedback = execute_action(
                world,
                validation_result,
                on_motion_step=lambda: renderer.render(world, memory),
            )
            _record_trajectory(
                memory,
                step=step_before,
                stage=stage_before,
                start_position=start_position,
                end_position=world.get_end_effector_position(),
                feedback=transition_feedback,
                fallback_action=action,
            )

            memory.mark_position_explored(world.get_end_effector_position())
            post_observation = build_observation(world, memory, transition_feedback)
            memory.update_from_detections(_get_local_detections(post_observation))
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


def _print_manual_state(observation: dict[str, object]) -> None:
    """Print a compact summary of the current manual state."""
    episode = _get_dict_section(observation, "episode")
    arm = _get_dict_section(observation, "arm")
    memory = _get_dict_section(observation, "memory")
    feedback = _get_dict_section(observation, "transition_feedback")

    step = episode["step"]
    step_budget_remaining = episode["step_budget_remaining"]
    stage = episode["stage"]

    end_effector_position = cast(tuple[float, float], arm["end_effector_position"])
    grasp_alignment = _get_dict_section(arm, "grasp_alignment")
    gripper_open = arm["gripper_open"]
    holding_object = arm["holding_object"]

    known_object = memory["known_object"]
    known_green_zone = memory["known_green_zone"]
    coverage = _get_dict_section(memory, "coverage")

    validator_decision = feedback["validator_decision"]
    validator_reason = feedback["validator_reason"]

    print()
    print(f"Step: {step} | Remaining: {step_budget_remaining} | Stage: {stage}")
    print(
        "End effector: "
        f"({end_effector_position[0]:.4f}, {end_effector_position[1]:.4f}) | "
        f"Gripper open: {gripper_open} | Holding: {holding_object}"
    )
    orientation_error_value = grasp_alignment["orientation_error"]
    aligned_value = grasp_alignment["aligned"]
    if not isinstance(aligned_value, bool):
        raise ValueError("Expected arm.grasp_alignment.aligned to be a boolean.")
    if orientation_error_value is None:
        print("Grasp alignment: unavailable | aligned: False")
    else:
        if isinstance(orientation_error_value, bool) or not isinstance(
            orientation_error_value, int | float
        ):
            raise ValueError("Expected arm.grasp_alignment.orientation_error to be numeric.")
        print(
            "Grasp alignment: "
            f"error {float(orientation_error_value):.3f} rad | "
            f"aligned: {aligned_value}"
        )
    print(
        "Known entities | "
        f"Object: {_format_entity_estimate(known_object)} | "
        f"Green: {_format_entity_estimate(known_green_zone)}"
    )
    searched_area_fraction_value = coverage["searched_area_fraction"]
    observed_points_count_value = coverage["observed_points_count"]
    if not isinstance(searched_area_fraction_value, int | float):
        raise ValueError("Expected coverage.searched_area_fraction to be numeric.")
    if not isinstance(observed_points_count_value, int):
        raise ValueError("Expected coverage.observed_points_count to be an integer.")

    searched_area_fraction = float(searched_area_fraction_value)
    observed_points_count = observed_points_count_value
    stuck_steps = coverage.get("steps_since_meaningful_new_coverage", 0)
    low_progress_moves = coverage.get("recent_low_progress_moves", 0)
    oscillation_detected = coverage.get("oscillation_detected", False)
    print(
        "Coverage: "
        f"{searched_area_fraction:.1%} searched | "
        f"{observed_points_count} observation points | "
        f"no-gain steps: {stuck_steps} | "
        f"low-progress moves: {low_progress_moves} | "
        f"oscillation: {oscillation_detected}"
    )
    print(f"Last feedback: {validator_decision} | {validator_reason}")


def _format_entity_estimate(entity: object) -> str:
    """Format an entity estimate for terminal output."""
    if entity is None:
        return "unknown"

    if not isinstance(entity, dict):
        return "invalid"

    position = entity.get("position")
    confidence = entity.get("confidence")

    if not isinstance(position, tuple | list) or len(position) != 2:
        return "invalid"

    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        return "invalid"

    return f"({float(position[0]):.4f}, {float(position[1]):.4f}) @ {float(confidence):.2f}"


def _get_local_detections(observation: dict[str, object]) -> list[dict[str, object]]:
    """Return the local detections from an observation."""
    sensor = _get_dict_section(observation, "sensor")
    detections = sensor.get("local_detections")

    if not isinstance(detections, list):
        raise ValueError("Observation field 'sensor.local_detections' must be a list.")

    for detection in detections:
        if not isinstance(detection, dict):
            raise ValueError("Each local detection must be a dictionary.")

    return cast(list[dict[str, object]], detections)


def _record_trajectory(
    memory: EpisodeMemory,
    *,
    step: int,
    stage: str,
    start_position: tuple[float, float],
    end_position: tuple[float, float],
    feedback: TransitionFeedback,
    fallback_action: dict[str, object],
) -> None:
    """Store the compact movement outcome visible to the next observation."""
    memory.record_trajectory(
        step=step,
        stage=stage,
        start_position=start_position,
        end_position=end_position,
        requested_action=feedback.requested_action or fallback_action,
        applied_action=feedback.applied_action,
        validator_decision=feedback.validator_decision or "unknown",
    )


def _get_dict_section(observation: dict[str, object], key: str) -> dict[str, object]:
    """Return a dictionary section from an observation."""
    value = observation.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Observation field {key!r} must be a dictionary.")
    return cast(dict[str, object], value)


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


def main() -> None:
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


if __name__ == "__main__":
    main()
