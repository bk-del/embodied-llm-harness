from __future__ import annotations

import json

from agent.prompts import build_agent_prompt
from env.memory import EpisodeMemory, ExperienceEdge, ExperienceNode
from env.observation import build_observation
from env.world import World

DIRECTIONS = (
    "up",
    "down",
    "left",
    "right",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
)


def test_initial_observation_creates_relative_origin_node() -> None:
    memory = EpisodeMemory()

    memory.mark_position_explored((0.5, 0.5))

    assert memory.state.origin_position == (0.5, 0.5)
    assert len(memory.state.nodes) == 1
    assert memory.state.nodes[0].position == (0.0, 0.0)


def test_node_threshold_merges_nearby_and_creates_distinct_nodes() -> None:
    memory = EpisodeMemory()

    memory.mark_position_explored((0.5, 0.5))
    memory.mark_position_explored((0.58, 0.5))
    memory.mark_position_explored((0.7, 0.5))

    assert len(memory.state.nodes) == 2


def test_successful_movement_to_another_node_records_moved_to_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    _record_scan(memory, (0.5, 0.5), (0.6, 0.5), "right")

    assert len(memory.state.nodes) == 2
    edge = memory.state.edges[-1]
    assert edge.outcome_status == "moved_to_node"
    assert edge.target_node_id == 1
    assert memory.state.nodes[0].tried_exits["right"] == "moved_to_node"


def test_successful_movement_within_same_node_records_low_progress() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    _record_scan(memory, (0.5, 0.5), (0.58, 0.5), "right")

    assert len(memory.state.nodes) == 1
    assert memory.state.edges[-1].outcome_status == "low_progress"
    assert memory.state.nodes[0].tried_exits["right"] == "low_progress"


def test_rejected_and_near_zero_clipped_movement_record_blocked() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    memory.record_trajectory(
        step=1,
        stage="search",
        start_position=(0.5, 0.5),
        end_position=(0.5, 0.5),
        requested_action={"type": "scan", "direction": "up"},
        applied_action=None,
        validator_decision="reject",
    )
    _record_scan(
        memory,
        (0.5, 0.5),
        (0.5, 0.5001),
        "down",
        validator_decision="clip",
    )

    assert memory.state.nodes[0].tried_exits["up"] == "blocked"
    assert memory.state.nodes[0].tried_exits["down"] == "blocked"


def test_clipped_intended_axis_below_twenty_percent_clears_untried() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    _record_scan(
        memory,
        (0.5, 0.5),
        (0.556, 0.505),
        "up_right",
        validator_decision="clip",
    )

    node = memory.state.nodes[0]
    assert node.tried_exits["up_right"] == "low_progress"
    assert "up_right" not in memory.build_exploration_digest()["current_node"]["untried_exits"]


def test_moving_scan_detections_attach_to_post_move_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))
    _record_scan(memory, (0.5, 0.5), (0.6, 0.5), "right")
    memory.mark_position_explored((0.6, 0.5))

    memory.update_from_detections(
        [{"type": "object", "position": (0.1, 0.0), "confidence": 0.9}]
    )

    assert "object" not in memory.state.nodes[0].local_detections
    assert "object" in memory.state.nodes[1].local_detections


def test_non_moving_scan_detections_attach_to_unchanged_current_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))
    _record_scan(
        memory,
        (0.5, 0.5),
        (0.5, 0.5),
        "up",
        validator_decision="clip",
    )
    memory.mark_position_explored((0.5, 0.5))

    memory.update_from_detections(
        [{"type": "green_zone", "position": (0.0, 0.0), "confidence": 0.8}]
    )

    assert len(memory.state.nodes) == 1
    assert "green_zone" in memory.state.nodes[0].local_detections


def test_observation_excludes_raw_state_and_workspace_bounds() -> None:
    world = World(seed=1)
    memory = EpisodeMemory()
    memory.mark_position_explored(world.get_end_effector_position())

    observation = build_observation(world, memory)
    serialized = json.dumps(observation)

    assert "workspace_bounds" not in serialized
    assert "frontier_directions" not in serialized
    assert "recent_trajectory" not in serialized
    assert "sensed_centers" not in serialized
    assert "outgoing_edges" not in serialized
    assert set(observation["memory"]) == {
        "known_green_zone",
        "known_object",
        "exploration_digest",
    }


def test_early_coverage_summary_does_not_overstate_span() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    summary = memory.build_exploration_digest()["coverage_summary"]

    assert "too small to estimate reliably" in summary
    assert "least visited direction" in summary


def test_normal_coverage_summary_includes_span_boundary_and_least_visited_direction() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))
    for end in ((0.6, 0.5), (0.7, 0.5), (0.7, 0.6), (0.7, 0.7)):
        start = memory.to_world_position(memory.state.nodes[-1].position)
        _record_scan(memory, start, end, "right")
        memory.mark_position_explored(end)
    _add_boundary_evidence(memory, "up")

    summary = memory.build_exploration_digest()["coverage_summary"]

    assert len(summary.split(". ")) <= 3
    assert "span approximately" in summary
    assert "soft boundary toward up" in summary
    assert "least visited direction" in summary


def test_least_visited_direction_reports_unknown_without_history() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.5, 0.5))

    assert "least visited direction" in memory.build_exploration_digest()["coverage_summary"]
    assert "not enough spatial history" in memory.build_exploration_digest()[
        "coverage_summary"
    ]


def test_frontier_nodes_are_capped_and_sorted() -> None:
    memory = _memory_from_nodes(
        [
            _node(0, visits=5, last_visit=5),
            _node(1, visits=3, last_visit=4),
            _node(2, visits=1, last_visit=8),
            _node(3, visits=1, last_visit=2),
            _node(4, visits=1, last_visit=1),
            _node(5, visits=1, last_visit=0),
        ],
        current_node_id=0,
    )
    _block_all(memory.state.nodes[0])
    _add_success_edge(memory, 0, 1, "right")
    _add_success_edge(memory, 0, 2, "left")
    _add_success_edge(memory, 1, 3, "up")
    _add_success_edge(memory, 1, 4, "down")
    _add_success_edge(memory, 2, 5, "up")

    frontier_ids = [
        node["id"] for node in memory.build_exploration_digest()["frontier_nodes"]
    ]

    assert frontier_ids == ["n2", "n1", "n5", "n4"]


def test_all_exploration_status_values_are_produced() -> None:
    local = EpisodeMemory()
    local.mark_position_explored((0.5, 0.5))
    assert local.build_exploration_digest()["exploration_status"] == "local_frontier_available"

    gap = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    for node in gap.state.nodes:
        _block_all(node)
    gap.state.nodes[0].tried_exits["up"] = "low_progress"
    gap.state.nodes[0].tried_exits["right"] = "low_progress"
    _add_success_edge(gap, 0, 1, "up_right", movement_delta=(0.1, 0.1))
    assert gap.build_exploration_digest()["exploration_status"] == "geometric_gap_implied"

    backtrack = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    _block_all(backtrack.state.nodes[0])
    _add_success_edge(backtrack, 0, 1, "right")
    assert backtrack.build_exploration_digest()["exploration_status"] == "backtrack_to_frontier"

    exhausted = _memory_from_nodes([_node(0)], current_node_id=0)
    _block_all(exhausted.state.nodes[0])
    assert exhausted.build_exploration_digest()["exploration_status"] == "genuinely_exhausted"


def test_geometric_gap_implied_works_with_empty_frontier_nodes() -> None:
    memory = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    for node in memory.state.nodes:
        _block_all(node)
    memory.state.nodes[0].tried_exits["up"] = "low_progress"
    memory.state.nodes[0].tried_exits["right"] = "low_progress"
    _add_success_edge(memory, 0, 1, "up_right", movement_delta=(0.1, 0.1))

    digest = memory.build_exploration_digest()

    assert digest["frontier_nodes"] == []
    assert digest["exploration_status"] == "geometric_gap_implied"


def test_digest_remains_bounded_after_many_steps() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.1, 0.5))
    start = (0.1, 0.5)
    for index in range(30):
        end = (0.1 + 0.1 * ((index % 8) + 1), 0.5 + 0.1 * (index // 8))
        _record_scan(memory, start, end, "right")
        memory.mark_position_explored(end)
        start = end

    digest = memory.build_exploration_digest()

    assert len(digest["frontier_nodes"]) <= 4
    assert len(json.dumps(digest)) < 4000


def test_prompts_select_status_template_and_include_coverage_summary() -> None:
    for status in (
        "local_frontier_available",
        "geometric_gap_implied",
        "backtrack_to_frontier",
        "genuinely_exhausted",
    ):
        prompt = build_agent_prompt(_observation_for_status(status))

        assert "Coverage summary:\n        COVERAGE SUMMARY" in prompt
        assert status not in {"local_frontier_available"} or "untried exits" in prompt
        assert status not in {"backtrack_to_frontier"} or "move toward it" in prompt
        assert status not in {"geometric_gap_implied"} or "unvisited pocket" in prompt
        assert status not in {"genuinely_exhausted"} or "beyond the explored cluster" in prompt
        assert "memory.coverage.frontier_directions" not in prompt
        assert "moved_to_node" in prompt
        assert "low_progress" in prompt
        assert "blocked" in prompt
        assert "untried" in prompt


def _record_scan(
    memory: EpisodeMemory,
    start: tuple[float, float],
    end: tuple[float, float],
    direction: str,
    *,
    validator_decision: str = "accept",
) -> None:
    memory.record_trajectory(
        step=len(memory.state.recent_trajectory) + 1,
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
        validator_decision=validator_decision,
    )


def _node(
    node_id: int,
    *,
    visits: int = 1,
    last_visit: int = 0,
) -> ExperienceNode:
    return ExperienceNode(
        node_id=node_id,
        position=(node_id * 0.1, 0.0),
        visit_count=visits,
        last_visit_step=last_visit,
    )


def _memory_from_nodes(
    nodes: list[ExperienceNode],
    *,
    current_node_id: int,
) -> EpisodeMemory:
    memory = EpisodeMemory()
    memory.state.origin_position = (0.5, 0.5)
    memory.state.nodes = nodes
    memory.state.current_node_id = current_node_id
    memory.state.sensed_centers = [node.position for node in nodes]
    return memory


def _block_all(node: ExperienceNode) -> None:
    node.tried_exits = {direction: "blocked" for direction in DIRECTIONS}
    node.blocked_exits = set(DIRECTIONS)
    node.low_progress_exits = set()


def _add_success_edge(
    memory: EpisodeMemory,
    source_node_id: int,
    target_node_id: int,
    direction: str,
    *,
    movement_delta: tuple[float, float] | None = None,
) -> None:
    source = memory.state.nodes[source_node_id]
    target = memory.state.nodes[target_node_id]
    delta = movement_delta or (
        target.position[0] - source.position[0],
        target.position[1] - source.position[1],
    )
    edge = ExperienceEdge(
        edge_id=len(memory.state.edges),
        source_node_id=source_node_id,
        target_node_id=target_node_id,
        direction=direction,
        requested_action={"type": "scan", "direction": direction},
        applied_action={"type": "scan", "direction": direction, "dx": delta[0], "dy": delta[1]},
        validator_decision="accept",
        outcome_status="moved_to_node",
        movement_delta=delta,
        step=len(memory.state.edges) + 1,
    )
    memory.state.edges.append(edge)
    source.outgoing_edges.setdefault(direction, []).append(edge.edge_id)
    source.tried_exits[direction] = "moved_to_node"


def _add_boundary_evidence(memory: EpisodeMemory, direction: str) -> None:
    for source_node_id in (0, 1, 2):
        if source_node_id >= len(memory.state.nodes):
            break
        source = memory.state.nodes[source_node_id]
        edge = ExperienceEdge(
            edge_id=len(memory.state.edges),
            source_node_id=source_node_id,
            target_node_id=None,
            direction=direction,
            requested_action={"type": "scan", "direction": direction},
            applied_action={"type": "scan", "direction": direction, "dx": 0.0, "dy": 0.01},
            validator_decision="clip",
            outcome_status="low_progress",
            movement_delta=(0.0, 0.01),
            step=len(memory.state.edges) + 1,
        )
        memory.state.edges.append(edge)
        source.outgoing_edges.setdefault(direction, []).append(edge.edge_id)
        source.tried_exits[direction] = "low_progress"


def _observation_for_status(status: str) -> dict[str, object]:
    return {
        "memory": {
            "known_object": None,
            "known_green_zone": None,
            "exploration_digest": {
                "coverage_summary": "COVERAGE SUMMARY",
                "current_node": {"untried_exits": ["up"]},
                "frontier_nodes": [],
                "exploration_status": status,
            },
        },
        "constraints": {"max_move_delta": 0.08},
        "transition_feedback": {},
    }
