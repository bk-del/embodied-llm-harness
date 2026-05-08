from __future__ import annotations

from agent.prompts import build_agent_prompt
from env.memory import EpisodeMemory
from env.observation import build_observation
from env.world import World


def test_memory_exposes_candidate_directions_without_raw_scores() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    snapshot = memory.to_observation_dict()
    coverage = snapshot["coverage"]

    assert "candidate_exploration_directions" in coverage
    assert "frontier_directions" not in coverage
    candidate = coverage["candidate_exploration_directions"][0]
    assert set(candidate) == {"direction", "coverage_hint"}
    assert "estimated_new_coverage_fraction" not in candidate


def test_steps_since_meaningful_new_coverage_increments_without_new_area() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    memory.mark_position_explored((0.5, 0.5))
    memory.mark_position_explored((0.5, 0.5))

    coverage = memory.to_observation_dict()["coverage"]
    assert coverage["steps_since_meaningful_new_coverage"] == 2


def test_low_progress_and_oscillation_metrics_are_derived_from_trajectory() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    positions = [
        ((0.5, 0.5), (0.58, 0.5), "right", "accept"),
        ((0.58, 0.5), (0.5, 0.5), "left", "accept"),
        ((0.5, 0.5), (0.58, 0.5), "right", "accept"),
        ((0.58, 0.5), (0.5, 0.5), "left", "accept"),
    ]
    for step, (start, end, direction, decision) in enumerate(positions, start=1):
        memory.record_trajectory(
            step=step,
            stage="search",
            start_position=start,
            end_position=end,
            requested_action={"type": "scan", "direction": direction},
            applied_action={
                "type": "scan",
                "direction": direction,
                "dx": end[0] - start[0],
                "dy": end[1] - start[1],
            },
            validator_decision=decision,
        )

    coverage = memory.to_observation_dict()["coverage"]
    assert coverage["oscillation_detected"] is True

    memory.record_trajectory(
        step=5,
        stage="search",
        start_position=(0.5, 0.5),
        end_position=(0.5, 0.5),
        requested_action={"type": "scan", "direction": "up"},
        applied_action=None,
        validator_decision="reject",
    )
    assert memory.to_observation_dict()["coverage"]["recent_low_progress_moves"] >= 1


def test_observation_hides_workspace_bounds_and_hidden_grasp_alignment() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())

    observation = build_observation(world, memory)

    assert "workspace_bounds" not in observation["constraints"]
    assert observation["arm"]["end_effector_position"] == (0.0, 0.0)
    assert observation["arm"]["grasp_alignment"]["available"] is False
    assert observation["arm"]["grasp_alignment"]["orientation_error"] is None


def test_grasp_alignment_is_available_after_object_is_remembered() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())
    memory.update_from_detections(
        [{"type": "object", "position": (0.0, 0.0), "confidence": 0.9}]
    )

    observation = build_observation(world, memory)

    assert observation["arm"]["grasp_alignment"]["available"] is True
    assert isinstance(observation["arm"]["grasp_alignment"]["orientation_error"], float)


def test_prompt_routes_to_recovery_only_for_stuck_search_or_transport() -> None:
    search_prompt = build_agent_prompt(_observation(stage="search", stuck=True))
    transport_prompt = build_agent_prompt(_observation(stage="transport", stuck=True))
    approach_prompt = build_agent_prompt(_observation(stage="approach_object", stuck=True))

    assert "Recovery search" in search_prompt
    assert "Recovery search" in transport_prompt
    assert "Move toward memory.known_object.position" in approach_prompt
    assert "Recovery search" not in approach_prompt


def test_prompt_uses_stage_specific_exploration_language() -> None:
    prompt = build_agent_prompt(_observation(stage="search", stuck=False))

    assert "candidate_exploration_directions as candidate directions" in prompt
    assert "memory.coverage.frontier_directions" not in prompt
    assert "estimated_new_coverage_fraction" not in prompt
    assert '"thought"' in prompt
    assert '"action"' in prompt


def _observation(*, stage: str, stuck: bool) -> dict[str, object]:
    return {
        "episode": {"stage": stage},
        "memory": {
            "known_object": None,
            "known_green_zone": None,
            "coverage": {
                "candidate_exploration_directions": [
                    {"direction": "up", "coverage_hint": "new_area_likely"}
                ],
                "steps_since_meaningful_new_coverage": 3 if stuck else 0,
                "recent_low_progress_moves": 2 if stuck else 0,
                "oscillation_detected": stuck,
            },
        },
        "constraints": {"max_move_delta": 0.08},
        "transition_feedback": {},
    }
