from __future__ import annotations

from unittest.mock import patch

from agent.prompts import build_agent_prompt
from config import CONFIG
from env.memory import EpisodeMemory
from env.observation import build_observation
from env.validator import validate_action
from env.world import World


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


def test_polar_band_marks_learned_workspace_wall_contact_without_overwriting_coverage() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    waypoint = world.get_end_effector_position()
    memory.mark_position_explored(waypoint)

    result = validate_action(world, {"type": "scan", "direction": "right"})
    assert result.decision == "clip"
    assert result.workspace_boundary_contact is not None
    memory.mark_wall_contact(result.workspace_boundary_contact)

    search_memory = memory.to_observation_dict(waypoint)["search_memory"]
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
    assert first_band["wall_contact"] is True
    assert first_band["wall_type"] == "workspace_boundary"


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


def test_max_delta_clip_does_not_create_workspace_wall_contact() -> None:
    world = World(seed=1)

    result = validate_action(
        world,
        {
            "type": "move",
            "dx": 0.0,
            "dy": CONFIG.max_move_delta * 2.0,
        },
    )

    assert result.decision == "clip"
    assert result.workspace_boundary_contact is None


def test_rejected_reach_check_does_not_create_workspace_wall_contact() -> None:
    world = World(seed=1)

    with patch.object(world, "is_point_reachable", return_value=False):
        result = validate_action(world, {"type": "move", "dx": 0.0, "dy": 0.0})

    assert result.decision == "reject"
    assert result.workspace_boundary_contact is None


def test_prompt_describes_polar_memory_without_radial_max_language() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())
    prompt = build_agent_prompt(build_observation(world, memory))

    assert "search_memory is waypoint-centered searched-space memory" in prompt
    assert "wall_contact" in prompt
    assert "no wall has been discovered there yet" in prompt
    assert "workspace_boundary" in prompt
    assert "radial_memory" not in prompt
    assert "farthest" not in prompt.lower()
    assert "trajectory" not in prompt.lower()
    assert "target_progress" not in prompt
    assert "usefulness_score" not in prompt
