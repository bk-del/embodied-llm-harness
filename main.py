from __future__ import annotations

import argparse
import traceback
from math import ceil, hypot, isclose
from typing import TYPE_CHECKING, cast

from config import CONFIG
from env.executor import execute_action
from env.memory import EntityEstimate, EpisodeMemory
from env.observation import TransitionFeedback, build_observation
from env.stages import is_terminal_stage, update_stage
from env.validator import validate_action
from env.world import World
from strategies.navigation import STRATEGIES, Navigation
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

    memory.ensure_waypoint(world.get_end_effector_position())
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
            transition_feedback = execute_action(world, validation_result)
            _record_move_memory_update(memory, world, transition_feedback)

            update_stage(world, memory)

            renderer.render(world, memory)

    finally:
        renderer.close()


def run_agent(
    seed: int | None = None,
    strategy: str = "assisted_polar",
    *,
    headless: bool = False,
    model: str | None = None,
    max_calls: int | None = None,
) -> dict[str, object]:
    """Run one episode, sharing execution and sensing across all strategies."""
    from agent.llm_agent import LLMAgent

    world = World(seed=seed)
    memory = EpisodeMemory()
    origin = memory.ensure_waypoint(world.get_end_effector_position())
    nav = Navigation(strategy)
    agent = LLMAgent(model=model)
    feedback = None
    calls = rejected = clipped = errors = consecutive = 0
    renderer = None
    if not headless:
        from ui.renderer import WorldRenderer

        renderer = WorldRenderer()
    update_stage(world, memory)
    try:
        while True:
            if renderer:
                renderer.render(world, memory)
            obs = build_observation(world, memory, feedback)
            if not headless:
                _print_manual_state(obs, world, memory)
            status = world.state.stage
            if is_terminal_stage(status):
                if not headless:
                    print(f"Final stage: {status}")
                break
            if max_calls is not None and calls >= max_calls:
                status = "call_limit"
                break
            nav.integrate(
                memory.state.explored_positions, memory.state.learned_wall_contacts, origin
            )
            agent.call_limit = min(3, max_calls - calls) if max_calls is not None else 3
            decision = agent.choose_action(nav.observe(obs), nav)
            calls += agent.calls
            if not headless:
                _print_agent_decision(decision)
            if decision.error:
                errors += 1
                consecutive += 1
                if decision.raw_response is None or consecutive >= 3:
                    status = "agent_error"
                    break
                if strategy != "assisted_polar":
                    continue
            else:
                consecutive = 0
            feedback = execute_action(world, validate_action(world, decision.action))
            rejected += feedback.validator_decision == "reject"
            clipped += feedback.validator_decision == "clip"
            _record_move_memory_update(memory, world, feedback)
            update_stage(world, memory)
    finally:
        if renderer:
            renderer.close()
    return dict(
        strategy=strategy,
        seed=seed,
        status=status,
        steps=world.state.step_count,
        rejected=rejected,
        clipped=clipped,
        calls=calls,
        errors=errors,
    )


def run_replay() -> None:
    """Run the replay mode placeholder."""
    print("Replay mode is not implemented yet.")


def _prompt_manual_action() -> dict[str, object] | None:
    """Read and parse one manual command."""
    raw_command = input(
        "Enter action (move <dx> <dy> | open | close | orient | help | quit): "
    ).strip()

    if not raw_command:
        raise ValueError("Command cannot be empty.")

    lowered = raw_command.lower()
    if lowered in {"quit", "exit"}:
        return None
    if lowered == "help":
        _print_manual_help()
        raise ValueError("Help shown.")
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

    raise ValueError(f"Unknown command: {parts[0]!r}")


def _print_manual_help() -> None:
    """Print the manual command help."""
    print("Commands:")
    print("  move <dx> <dy>")
    print("  open")
    print("  close")
    print("  orient")
    print("  quit")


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
        f"actions: {', '.join(str(action_type) for action_type in action_types)}"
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


def _record_move_memory_update(
    memory: EpisodeMemory,
    world: World,
    feedback: TransitionFeedback,
) -> None:
    """Update map memory from the region sensed by an executed move action."""
    applied_action = feedback.applied_action
    if not isinstance(applied_action, dict) or applied_action.get("type") != "move":
        return
    dx = _get_action_numeric_delta(applied_action, "dx")
    dy = _get_action_numeric_delta(applied_action, "dy")
    if dx is None or dy is None:
        return

    move_end = world.get_end_effector_position()
    move_start = (move_end[0] - dx, move_end[1] - dy)
    sensor_centers = _movement_sensor_centers(move_start, move_end)
    for sensor_center in sensor_centers:
        memory.mark_position_explored(sensor_center)

    memory.update_from_detections(_collect_movement_detections(world, sensor_centers))
    for contact in _movement_workspace_boundary_contacts_for_path(move_start, move_end):
        memory.mark_wall_contact(contact)


def _get_action_numeric_delta(action: dict[str, object], key: str) -> float | None:
    value = action.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _movement_sensor_centers(
    start: tuple[float, float],
    end: tuple[float, float],
) -> list[tuple[float, float]]:
    """Sample sensor centers along the executed movement sweep."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    sweep_distance = hypot(dx, dy)
    if sweep_distance == 0.0:
        return [end]

    step = max(CONFIG.motion_substep_delta, 1e-9)
    sample_count = max(1, ceil(sweep_distance / step))
    return [
        (
            start[0] + dx * index / sample_count,
            start[1] + dy * index / sample_count,
        )
        for index in range(sample_count + 1)
    ]


def _collect_movement_detections(
    world: World,
    sensor_centers: list[tuple[float, float]],
) -> list[dict[str, object]]:
    candidates = [
        ("object", world.state.object_position),
        ("green_zone", world.state.green_zone.center),
    ]
    detections_by_type: dict[str, dict[str, object]] = {}

    for sensor_center in sensor_centers:
        for entity_type, position in candidates:
            entity_distance = hypot(
                position[0] - sensor_center[0],
                position[1] - sensor_center[1],
            )
            if entity_distance > CONFIG.sensor_radius:
                continue
            confidence = _movement_detection_confidence(entity_distance)
            current_detection = detections_by_type.get(entity_type)
            if current_detection is not None:
                current_confidence = current_detection.get("confidence")
                if (
                    not isinstance(current_confidence, bool)
                    and isinstance(current_confidence, int | float)
                    and float(current_confidence) >= confidence
                ):
                    continue
            detections_by_type[entity_type] = {
                "type": entity_type,
                "position": position,
                "distance": round(entity_distance, 4),
                "confidence": confidence,
            }

    return list(detections_by_type.values())


def _movement_detection_confidence(entity_distance: float) -> float:
    norm_distance = min(entity_distance / CONFIG.sensor_radius, 1.0)
    return round(1.0 - 0.4 * norm_distance, 3)


def _movement_workspace_boundary_contacts(
    sensor_center: tuple[float, float],
) -> list[tuple[float, float]]:
    """Return workspace wall points reached by the movement sensor footprint."""
    return _movement_workspace_boundary_contacts_for_path(sensor_center, sensor_center)


def _movement_workspace_boundary_contacts_for_path(
    start: tuple[float, float],
    end: tuple[float, float],
) -> list[tuple[float, float]]:
    """Return boundary points reached anywhere along a movement sensor sweep."""
    contacts_with_time: list[tuple[float, tuple[float, float]]] = []
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    sensor_radius = CONFIG.sensor_radius

    def add_contact(time: float, contact: tuple[float, float]) -> None:
        if 0.0 <= time <= 1.0:
            contacts_with_time.append(
                (
                    time,
                    (
                        _clamp(contact[0], 0.0, CONFIG.workspace_width),
                        _clamp(contact[1], 0.0, CONFIG.workspace_height),
                    ),
                )
            )

    if sx <= sensor_radius:
        add_contact(0.0, (0.0, sy))
    elif dx < 0.0:
        time = (sensor_radius - sx) / dx
        add_contact(time, (0.0, sy + dy * time))

    right_threshold = CONFIG.workspace_width - sensor_radius
    if sx >= right_threshold:
        add_contact(0.0, (CONFIG.workspace_width, sy))
    elif dx > 0.0:
        time = (right_threshold - sx) / dx
        add_contact(time, (CONFIG.workspace_width, sy + dy * time))

    if sy <= sensor_radius:
        add_contact(0.0, (sx, 0.0))
    elif dy < 0.0:
        time = (sensor_radius - sy) / dy
        add_contact(time, (sx + dx * time, 0.0))

    top_threshold = CONFIG.workspace_height - sensor_radius
    if sy >= top_threshold:
        add_contact(0.0, (sx, CONFIG.workspace_height))
    elif dy > 0.0:
        time = (top_threshold - sy) / dy
        add_contact(time, (sx + dx * time, CONFIG.workspace_height))

    contacts_with_time.sort(key=lambda item: item[0])
    return _dedupe_contacts([contact for _, contact in contacts_with_time])


def _dedupe_contacts(
    contacts: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    unique_contacts: list[tuple[float, float]] = []
    for contact in contacts:
        if any(
            isclose(contact[0], existing[0], abs_tol=1e-9)
            and isclose(contact[1], existing[1], abs_tol=1e-9)
            for existing in unique_contacts
        ):
            continue
        unique_contacts.append(contact)
    return unique_contacts


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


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
    parser.add_argument("--strategy", choices=STRATEGIES, default="assisted_polar")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.mode != "agent" and (args.headless or args.strategy != "assisted_polar"):
        parser.error("Navigation options require --mode agent")
    return args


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
        result = run_agent(seed=args.seed, strategy=args.strategy, headless=args.headless)
        print(result)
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
