from __future__ import annotations

from unittest.mock import patch

from agent.parser import parse_agent_response
from agent.prompts import build_agent_prompt
from env.executor import execute_action
from env.memory import EpisodeMemory
from env.observation import build_observation
from env.validator import get_allowed_action_types_for_stage, validate_action
from env.world import World
from main import (
    _movement_workspace_boundary_contacts,
    _movement_workspace_boundary_contacts_for_path,
    _record_move_memory_update,
)


def test_polar_search_memory_preserves_unknown_gap_on_same_ray() -> None:
    memory = EpisodeMemory()
    waypoint = (0.2, 0.5)
    far_same_ray = (0.74, 0.5)

    memory.mark_position_explored(waypoint)
    memory.mark_position_explored(far_same_ray)

    search_memory = memory.to_observation_dict(far_same_ray)["search_memory"]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)

    zero_degree_bin = bins[0]
    assert isinstance(zero_degree_bin, dict)
    bands = zero_degree_bin["bands"]
    assert isinstance(bands, list)

    assert isinstance(bands[2], dict)
    assert bands[2]["coverage"] == "unknown"
    assert any(
        isinstance(band, dict) and band["coverage"] == "explored"
        for band in bands[3:]
    )


def test_observation_exposes_polar_search_memory_not_radial_max() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())

    observation = build_observation(world, memory)

    assert "search_memory" in observation
    assert "radial_memory" not in observation
    assert "local_direction_summary" not in observation
    assert "recent_motion" not in observation
    assert "target_progress" not in observation

    search_memory = observation["search_memory"]
    assert isinstance(search_memory, dict)
    assert search_memory["reference"] == "fixed_waypoint"
    assert search_memory["angle_bin_size_deg"] == 22.5
    assert len(search_memory["bins"]) == 16
    first_bin = search_memory["bins"][0]
    assert isinstance(first_bin, dict)
    first_band = first_bin["bands"][0]
    assert isinstance(first_band, dict)
    assert set(first_band) == {"coverage", "wall_contact", "wall_type"}


def test_polar_band_does_not_mark_wall_before_learned_contact() -> None:
    memory = EpisodeMemory()
    waypoint_near_wall = (0.95, 0.5)

    memory.mark_position_explored(waypoint_near_wall)
    search_memory = memory.to_observation_dict(waypoint_near_wall)["search_memory"]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)

    zero_degree_bin = bins[0]
    assert isinstance(zero_degree_bin, dict)
    bands = zero_degree_bin["bands"]
    assert isinstance(bands, list)
    first_band = bands[0]
    assert isinstance(first_band, dict)

    assert first_band["coverage"] == "explored"
    assert first_band["wall_contact"] is False
    assert first_band["wall_type"] == "none"


def test_polar_coverage_does_not_use_hidden_workspace_boundary() -> None:
    memory = EpisodeMemory()
    waypoint_near_wall = (0.85, 0.5)

    memory.mark_position_explored(waypoint_near_wall)
    search_memory = memory.to_observation_dict(waypoint_near_wall)["search_memory"]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)

    zero_degree_bin = bins[0]
    assert isinstance(zero_degree_bin, dict)
    bands = zero_degree_bin["bands"]
    assert isinstance(bands, list)
    second_band = bands[1]
    assert isinstance(second_band, dict)

    assert second_band["coverage"] == "partially_explored"
    assert second_band["wall_contact"] is False
    assert second_band["wall_type"] == "none"


def test_move_updates_coverage_and_learned_wall_contact() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    waypoint = world.get_end_effector_position()
    memory.ensure_waypoint(waypoint)

    result = validate_action(world, {"type": "move", "dx": 10.0, "dy": 0.0})
    assert result.decision == "clip"
    feedback = execute_action(world, result)
    _record_move_memory_update(memory, world, feedback)

    search_memory = memory.to_observation_dict(world.get_end_effector_position())[
        "search_memory"
    ]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)

    all_bands = [
        band
        for bin_entry in bins
        if isinstance(bin_entry, dict)
        for band in bin_entry["bands"]
        if isinstance(band, dict)
    ]

    assert any(band["coverage"] == "explored" for band in all_bands)
    assert any(
        band["wall_contact"] is True
        and band["wall_type"] == "workspace_boundary"
        for band in all_bands
    )


def test_polar_band_marks_interior_cell_as_no_wall_contact() -> None:
    memory = EpisodeMemory()
    interior_waypoint = (0.5, 0.5)

    memory.mark_position_explored(interior_waypoint)
    search_memory = memory.to_observation_dict(interior_waypoint)["search_memory"]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)

    zero_degree_bin = bins[0]
    assert isinstance(zero_degree_bin, dict)
    bands = zero_degree_bin["bands"]
    assert isinstance(bands, list)
    first_band = bands[0]
    assert isinstance(first_band, dict)

    assert first_band["coverage"] == "explored"
    assert first_band["wall_contact"] is False
    assert first_band["wall_type"] == "none"


def test_move_clip_still_updates_coverage_and_wall_contact() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.ensure_waypoint(world.get_end_effector_position())

    result = validate_action(world, {"type": "move", "dx": 10.0, "dy": 0.0})
    feedback = execute_action(world, result)
    _record_move_memory_update(memory, world, feedback)

    assert result.decision == "clip"
    search_memory = memory.to_observation_dict(world.get_end_effector_position())[
        "search_memory"
    ]
    assert isinstance(search_memory, dict)
    bins = search_memory["bins"]
    assert isinstance(bins, list)
    all_bands = [
        band
        for bin_entry in bins
        if isinstance(bin_entry, dict)
        for band in bin_entry["bands"]
        if isinstance(band, dict)
    ]
    assert any(band["coverage"] == "explored" for band in all_bands)
    assert any(
        band["wall_contact"] is True
        and band["wall_type"] == "workspace_boundary"
        for band in all_bands
    )


def test_scan_action_is_not_available_or_parseable() -> None:
    world = World(seed=1)

    assert "scan" not in get_allowed_action_types_for_stage(world.state.stage)
    assert validate_action(world, {"type": "scan", "direction": "right"}).decision == (
        "reject"
    )

    parsed = parse_agent_response(
        '{"thought": "look", "action": {"type": "scan", "direction": "right"}}'
    )
    assert not parsed.ok


def test_rejected_reach_check_does_not_create_workspace_wall_contact() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.ensure_waypoint(world.get_end_effector_position())

    with patch.object(world, "is_point_reachable", return_value=False):
        result = validate_action(world, {"type": "move", "dx": 0.0, "dy": 0.0})
    feedback = execute_action(world, result)
    _record_move_memory_update(memory, world, feedback)

    assert result.decision == "reject"
    assert not memory.state.learned_wall_contacts
    assert not memory.state.explored_positions


def test_movement_sensor_range_detects_boundary_without_clip_metadata() -> None:
    contacts = _movement_workspace_boundary_contacts((0.9, 0.5))

    assert (1.0, 0.5) in contacts


def test_movement_sweep_detects_boundary_even_if_final_center_is_clear() -> None:
    final_center_contacts = _movement_workspace_boundary_contacts((0.7, 0.5))
    sweep_contacts = _movement_workspace_boundary_contacts_for_path(
        (0.95, 0.5),
        (0.7, 0.5),
    )

    assert final_center_contacts == []
    assert (1.0, 0.5) in sweep_contacts


def test_learned_wall_direction_is_exposed_after_move_contact() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.ensure_waypoint(world.get_end_effector_position())

    result = validate_action(world, {"type": "move", "dx": 10.0, "dy": 0.0})
    feedback = execute_action(world, result)
    _record_move_memory_update(memory, world, feedback)
    observation = build_observation(world, memory)

    wall_directions = observation["learned_wall_directions"]
    assert isinstance(wall_directions, list)
    assert any(
        isinstance(entry, dict)
        and entry["direction"] == "right"
        and entry["wall_type"] == "workspace_boundary"
        for entry in wall_directions
    )


def test_polar_occupancy_is_cached_between_observation_and_render_reads() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    with patch.object(
        memory,
        "_build_polar_occupancy_observation",
        wraps=memory._build_polar_occupancy_observation,
    ) as build_polar_occupancy:
        memory.to_observation_dict((0.5, 0.5))
        memory.get_polar_occupancy_cells()
        memory.to_observation_dict((0.6, 0.5))

    assert build_polar_occupancy.call_count == 1


def test_polar_occupancy_cache_is_invalidated_by_new_move_memory() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))
    memory.to_observation_dict((0.5, 0.5))

    with patch.object(
        memory,
        "_build_polar_occupancy_observation",
        wraps=memory._build_polar_occupancy_observation,
    ) as build_polar_occupancy:
        memory.to_observation_dict((0.5, 0.5))
        memory.mark_position_explored((0.8, 0.5))
        memory.to_observation_dict((0.8, 0.5))
        memory.mark_wall_contact((1.0, 0.5))
        memory.get_polar_occupancy_cells()

    assert build_polar_occupancy.call_count == 2


def test_prompt_describes_polar_memory_without_radial_max_language() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())
    prompt = build_agent_prompt(build_observation(world, memory))

    assert "search_memory is waypoint-centered searched-space memory" in prompt
    assert "sensor/search footprint is a circle centered on the current end" in prompt
    assert "constraints.sensor_radius" in prompt
    assert "wall_contact" in prompt
    assert "no wall has been discovered there yet" in prompt
    assert "workspace_boundary" in prompt
    assert "radial_memory" not in prompt
    assert "farthest" not in prompt.lower()
    assert "trajectory" not in prompt.lower()
    assert "target_progress" not in prompt
    assert "usefulness_score" not in prompt
    assert '"scan"' not in prompt


def test_prompt_requires_wall_aware_relative_reasoning() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.ensure_waypoint(world.get_end_effector_position())

    prompt = build_agent_prompt(build_observation(world, memory))

    assert "Wall-aware choice:" in prompt
    assert "relative_state.current_position" in prompt
    assert "learned_wall_directions" in prompt
    assert "Do not choose another move that continues into that same wall direction" in prompt
    assert "brief wall-aware reason" in prompt


def test_hold_action_is_not_available_or_parseable() -> None:
    world = World(seed=1)

    assert "hold" not in get_allowed_action_types_for_stage(world.state.stage)
    assert validate_action(world, {"type": "hold"}).decision == "reject"

    parsed = parse_agent_response(
        '{"thought": "wait", "action": {"type": "hold"}}'
    )
    assert not parsed.ok


def test_prompt_does_not_advertise_hold_action() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.ensure_waypoint(world.get_end_effector_position())

    prompt = build_agent_prompt(build_observation(world, memory))

    assert '"hold"' not in prompt
    assert '{"type": "hold"}' not in prompt
