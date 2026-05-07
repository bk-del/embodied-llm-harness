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


def test_initial_observation_creates_one_node() -> None:
    memory = EpisodeMemory()

    memory.mark_position_explored((0.5, 0.5))

    assert len(memory.state.nodes) == 1
    assert memory.state.current_node_id == 0
    assert memory.state.nodes[0].visit_count == 1


def test_nearby_revisits_merge_into_same_node() -> None:
    memory = EpisodeMemory()

    memory.mark_position_explored((0.5, 0.5))
    memory.mark_position_explored((0.53, 0.5))

    assert len(memory.state.nodes) == 1
    assert memory.state.nodes[0].visit_count == 2


def test_successful_move_creates_edge_to_new_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))

    _record_move(memory, (0.4, 0.4), (0.48, 0.4), direction="right")
    memory.mark_position_explored((0.48, 0.4))

    assert len(memory.state.nodes) == 2
    edge = memory.state.edges[-1]
    assert edge.outcome_status == "moved_to_node"
    assert edge.source_node_id == 0
    assert edge.target_node_id == 1
    assert memory.state.nodes[0].tried_exits["right"] == "moved_to_node"


def test_successful_move_to_existing_node_records_moved_to_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))
    _record_move(memory, (0.4, 0.4), (0.48, 0.4), direction="right")
    memory.mark_position_explored((0.48, 0.4))

    _record_move(memory, (0.48, 0.4), (0.4, 0.4), direction="left")
    memory.mark_position_explored((0.4, 0.4))

    assert len(memory.state.nodes) == 2
    edge = memory.state.edges[-1]
    assert edge.outcome_status == "moved_to_node"
    assert edge.target_node_id == 0


def test_rejected_or_near_zero_move_records_blocked() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))

    memory.record_trajectory(
        step=1,
        stage="search",
        start_position=(0.4, 0.4),
        end_position=(0.4, 0.4),
        requested_action={"type": "scan", "direction": "right"},
        applied_action=None,
        validator_decision="reject",
    )

    assert memory.state.edges[-1].outcome_status == "blocked"
    assert memory.state.nodes[0].blocked_exits == {"right"}


def test_small_accepted_move_records_low_progress() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))

    _record_move(memory, (0.4, 0.4), (0.42, 0.4), direction="right")

    assert memory.state.edges[-1].outcome_status == "low_progress"
    assert memory.state.nodes[0].low_progress_exits == {"right"}


def test_detections_attach_only_to_current_sensed_node() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))
    memory.update_from_detections(
        [{"type": "object", "position": (0.4, 0.41), "confidence": 0.9}]
    )
    _record_move(memory, (0.4, 0.4), (0.48, 0.4), direction="right")
    memory.mark_position_explored((0.48, 0.4))
    memory.update_from_detections(
        [{"type": "green_zone", "position": (0.49, 0.4), "confidence": 0.8}]
    )

    assert set(memory.state.nodes[0].local_detections) == {"object"}
    assert set(memory.state.nodes[1].local_detections) == {"green_zone"}


def test_observation_exposes_digest_without_raw_coverage_or_edges() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.4, 0.4))
    observation = build_observation(World(seed=1), memory)
    memory_snapshot = observation["memory"]
    serialized_memory = json.dumps(memory_snapshot)

    assert set(memory_snapshot) == {
        "known_green_zone",
        "known_object",
        "exploration_digest",
    }
    assert "coverage" not in serialized_memory
    assert "frontier_directions" not in serialized_memory
    assert "grid" not in serialized_memory
    assert "edge" not in serialized_memory


def test_digest_remains_bounded_after_many_steps() -> None:
    memory = EpisodeMemory()
    memory.mark_position_explored((0.1, 0.5))
    start = (0.1, 0.5)
    for index in range(20):
        end = (0.1 + 0.08 * ((index % 10) + 1), 0.5 + 0.08 * (index // 10))
        _record_move(memory, start, end, direction="right")
        memory.mark_position_explored(end)
        start = end

    digest = memory.build_exploration_digest()

    assert len(digest["frontier_nodes"]) <= 4
    assert len(json.dumps(digest)) < 6000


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
    local.mark_position_explored((0.4, 0.4))
    assert local.build_exploration_digest()["exploration_status"] == "local_frontier_available"

    backtrack = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    _block_all(backtrack.state.nodes[0])
    _add_success_edge(backtrack, 0, 1, "right")
    assert backtrack.build_exploration_digest()["exploration_status"] == "backtrack_to_frontier"

    gap = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    for node in gap.state.nodes:
        _block_all(node)
    gap.state.nodes[0].tried_exits["up"] = "low_progress"
    gap.state.nodes[0].tried_exits["right"] = "low_progress"
    gap.state.nodes[0].low_progress_exits.update({"up", "right"})
    _add_success_edge(gap, 0, 1, "up_right")
    assert gap.build_exploration_digest()["exploration_status"] == "geometric_gap_implied"

    exhausted = _memory_from_nodes([_node(0)], current_node_id=0)
    _block_all(exhausted.state.nodes[0])
    assert exhausted.build_exploration_digest()["exploration_status"] == "genuinely_exhausted"


def test_diagonal_movement_with_untried_flanks_produces_gap_candidate() -> None:
    memory = _memory_from_nodes([_node(0), _node(1)], current_node_id=1)
    _block_all(memory.state.nodes[1])
    _add_success_edge(memory, 0, 1, "up_right")

    gap = memory._nearest_unresolved_gap(memory.state.nodes[1])

    assert gap is not None
    assert gap["unresolved_flanking_exits"] == ["up", "right"]


def test_geometric_gap_implied_works_with_empty_frontier_nodes() -> None:
    memory = _memory_from_nodes([_node(0), _node(1)], current_node_id=0)
    for node in memory.state.nodes:
        _block_all(node)
    memory.state.nodes[0].tried_exits["up"] = "low_progress"
    memory.state.nodes[0].tried_exits["right"] = "low_progress"
    memory.state.nodes[0].low_progress_exits.update({"up", "right"})
    _add_success_edge(memory, 0, 1, "up_right")

    digest = memory.build_exploration_digest()

    assert digest["frontier_nodes"] == []
    assert digest["exploration_status"] == "geometric_gap_implied"
    assert "unresolved geometric gap" in digest["situation_summary"]


def test_known_frontier_nodes_take_priority_over_gap_status() -> None:
    memory = _memory_from_nodes([_node(0), _node(1), _node(2)], current_node_id=0)
    _block_all(memory.state.nodes[0])
    memory.state.nodes[0].tried_exits["up"] = "low_progress"
    memory.state.nodes[0].tried_exits["right"] = "low_progress"
    memory.state.nodes[0].low_progress_exits.update({"up", "right"})
    _add_success_edge(memory, 0, 1, "up_right")
    _add_success_edge(memory, 0, 2, "left")

    assert memory.build_exploration_digest()["exploration_status"] == "backtrack_to_frontier"


def test_prompt_uses_digest_rules_and_no_coverage_frontier_reference() -> None:
    prompt = build_agent_prompt(
        {
            "memory": {
                "known_object": None,
                "known_green_zone": None,
                "exploration_digest": {
                    "situation_summary": "",
                    "current_node": None,
                    "frontier_nodes": [],
                    "exploration_status": "genuinely_exhausted",
                },
            }
        }
    )

    for status in (
        "local_frontier_available",
        "backtrack_to_frontier",
        "geometric_gap_implied",
        "genuinely_exhausted",
    ):
        assert status in prompt
    for outcome in ("moved_to_node", "low_progress", "blocked", "untried"):
        assert outcome in prompt
    assert "memory.coverage.frontier_directions" not in prompt


def _record_move(
    memory: EpisodeMemory,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    direction: str,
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
        validator_decision="accept",
    )


def _node(
    node_id: int,
    *,
    visits: int = 1,
    last_visit: int = 0,
) -> ExperienceNode:
    return ExperienceNode(
        node_id=node_id,
        position=(0.1 + node_id * 0.08, 0.4),
        visit_count=visits,
        last_visit_step=last_visit,
    )


def _memory_from_nodes(
    nodes: list[ExperienceNode],
    *,
    current_node_id: int,
) -> EpisodeMemory:
    memory = EpisodeMemory()
    memory.state.nodes = nodes
    memory.state.current_node_id = current_node_id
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
) -> None:
    source = memory.state.nodes[source_node_id]
    target = memory.state.nodes[target_node_id]
    edge = ExperienceEdge(
        edge_id=len(memory.state.edges),
        source_node_id=source_node_id,
        target_node_id=target_node_id,
        direction=direction,
        requested_action={"type": "scan", "direction": direction},
        applied_action={"type": "scan", "direction": direction, "dx": 0.08, "dy": 0.0},
        validator_decision="accept",
        outcome_status="moved_to_node",
        movement_delta=(
            target.position[0] - source.position[0],
            target.position[1] - source.position[1],
        ),
        step=len(memory.state.edges) + 1,
    )
    memory.state.edges.append(edge)
    source.outgoing_edges.setdefault(direction, []).append(edge.edge_id)
    source.tried_exits[direction] = "moved_to_node"
