from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import atan2, cos, hypot, sin, sqrt
from typing import Final, Literal

from config import CONFIG
from tracking import log_graph_digest

Point2D = tuple[float, float]
CoverageMask = list[list[bool]]
OutcomeStatus = Literal["moved_to_node", "low_progress", "blocked", "untried"]
ExplorationStatus = Literal[
    "local_frontier_available",
    "backtrack_to_frontier",
    "geometric_gap_implied",
    "genuinely_exhausted",
]

PLACE_MERGE_RADIUS: Final[float] = 0.05
NEAR_ZERO_MOVEMENT: Final[float] = max(CONFIG.scan_step * 0.01, 1e-6)
LOW_PROGRESS_DISTANCE: Final[float] = CONFIG.scan_step * 0.5
MAX_FRONTIER_NODES: Final[int] = 4
MAX_BFS_NODES: Final[int] = 80

_DIAGONAL_COMPONENT: Final[float] = sqrt(0.5)
_DIRECTIONS: tuple[tuple[str, Point2D], ...] = (
    ("up", (0.0, 1.0)),
    ("down", (0.0, -1.0)),
    ("left", (-1.0, 0.0)),
    ("right", (1.0, 0.0)),
    ("up_left", (-_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("up_right", (_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("down_left", (-_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
    ("down_right", (_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
)
_DIRECTION_DELTAS: Final[dict[str, Point2D]] = dict(_DIRECTIONS)
_DIAGONAL_FLANKS: Final[dict[str, tuple[str, str]]] = {
    "up_left": ("up", "left"),
    "up_right": ("up", "right"),
    "down_left": ("down", "left"),
    "down_right": ("down", "right"),
}


@dataclass(frozen=True)
class EntityEstimate:
    """Store a remembered entity location and confidence."""

    position: Point2D
    confidence: float


@dataclass
class ExperienceNode:
    """A clustered place visited by the end effector."""

    node_id: int
    position: Point2D
    visit_count: int = 0
    last_visit_step: int = 0
    local_detections: dict[str, dict[str, object]] = field(default_factory=dict)
    tried_exits: dict[str, OutcomeStatus] = field(default_factory=dict)
    blocked_exits: set[str] = field(default_factory=set)
    low_progress_exits: set[str] = field(default_factory=set)
    outgoing_edges: dict[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperienceEdge:
    """A remembered action outcome between topological places."""

    edge_id: int
    source_node_id: int
    direction: str
    requested_action: dict[str, object]
    applied_action: dict[str, object] | None
    validator_decision: str
    outcome_status: OutcomeStatus
    target_node_id: int | None = None
    movement_delta: Point2D = (0.0, 0.0)
    step: int = 0


@dataclass
class MemoryState:
    """Store mutable within-episode memory."""

    known_green_zone: EntityEstimate | None = None
    known_object: EntityEstimate | None = None
    scan_points: list[Point2D] = field(default_factory=list)
    coverage_mask: CoverageMask = field(default_factory=list)
    recent_action_history: list[dict[str, object]] = field(default_factory=list)
    recent_trajectory: list[dict[str, object]] = field(default_factory=list)
    nodes: list[ExperienceNode] = field(default_factory=list)
    edges: list[ExperienceEdge] = field(default_factory=list)
    current_node_id: int | None = None


class EpisodeMemory:
    """Track deterministic within-episode memory for the agent."""

    def __init__(self) -> None:
        """Initialize empty episode memory."""
        self.state = self._build_initial_state()

    def reset(self) -> None:
        """Clear all stored memory for a new episode."""
        self.state = self._build_initial_state()

    def update_from_detections(
        self, detections: Sequence[Mapping[str, object]]
    ) -> None:
        """Update remembered entities and attach local detections to the current place."""
        normalized_detections: list[dict[str, object]] = []
        for detection in detections:
            entity_type = self._require_str(detection, "type")
            position = self._require_point(detection, "position")
            confidence = self._require_float(detection, "confidence")

            estimate = EntityEstimate(position=position, confidence=confidence)
            normalized_detection = {
                "type": entity_type,
                "position": position,
                "confidence": confidence,
            }
            normalized_detections.append(normalized_detection)

            if entity_type == "green_zone":
                self.state.known_green_zone = self._choose_better_estimate(
                    self.state.known_green_zone,
                    estimate,
                )
            elif entity_type == "object":
                self.state.known_object = self._choose_better_estimate(
                    self.state.known_object,
                    estimate,
                )

        current_node = self._get_current_node()
        if current_node is not None:
            self._attach_detections(current_node, normalized_detections)

    def mark_position_explored(self, position: Point2D) -> None:
        """Record a sensed position, update coverage, and merge or create a graph node."""
        point = self._coerce_point(position)
        self.state.scan_points.append(point)
        self._mark_sensor_disk(point)
        current_step = max(0, len(self.state.scan_points) - 1)
        node = self._get_or_create_node(point)
        self._visit_node(node, point, current_step)
        self.state.current_node_id = node.node_id

    def record_action(self, action: Mapping[str, object]) -> None:
        """Append a bounded copy of the latest action to history."""
        action_copy = dict(action)
        self.state.recent_action_history.append(action_copy)

        if len(self.state.recent_action_history) > CONFIG.recent_action_history_size:
            self.state.recent_action_history = self.state.recent_action_history[
                -CONFIG.recent_action_history_size :
            ]

    def record_trajectory(
        self,
        *,
        step: int,
        stage: str,
        start_position: Point2D,
        end_position: Point2D,
        requested_action: Mapping[str, object],
        applied_action: Mapping[str, object] | None,
        validator_decision: str,
    ) -> None:
        """Append a compact movement outcome and update graph exits/edges."""
        start = self._coerce_point(start_position)
        end = self._coerce_point(end_position)
        requested_action_copy = dict(requested_action)
        applied_action_copy = dict(applied_action) if applied_action is not None else None
        direction = self._direction_from_action(
            requested_action_copy,
            applied_action_copy,
            start,
            end,
        )
        status = self._classify_outcome(
            start,
            end,
            applied_action_copy,
            validator_decision,
        )
        source_node = self._get_or_create_node(start)
        target_node: ExperienceNode | None = None
        if status == "moved_to_node":
            target_node = self._get_or_create_node(end)

        self.state.recent_trajectory.append(
            {
                "step": step,
                "stage": stage,
                "start_position": start,
                "end_position": end,
                "requested_action": requested_action_copy,
                "applied_action": applied_action_copy,
                "validator_decision": validator_decision,
                "outcome_status": status,
                "source_node_id": source_node.node_id,
                "target_node_id": target_node.node_id if target_node is not None else None,
                "direction": direction,
            }
        )

        if len(self.state.recent_trajectory) > CONFIG.trajectory_history_size:
            self.state.recent_trajectory = self.state.recent_trajectory[
                -CONFIG.trajectory_history_size :
            ]

        if direction is None:
            return

        edge = ExperienceEdge(
            edge_id=len(self.state.edges),
            source_node_id=source_node.node_id,
            target_node_id=target_node.node_id if target_node is not None else None,
            direction=direction,
            requested_action=requested_action_copy,
            applied_action=applied_action_copy,
            validator_decision=validator_decision,
            outcome_status=status,
            movement_delta=(end[0] - start[0], end[1] - start[1]),
            step=step,
        )
        self.state.edges.append(edge)
        source_node.outgoing_edges.setdefault(direction, []).append(edge.edge_id)
        self._set_exit_outcome(source_node, direction, status)

    def to_observation_dict(self) -> dict[str, object]:
        """Build the bounded memory snapshot exposed in the observation."""
        digest = self.build_exploration_digest()
        log_graph_digest(graph=self._graph_to_tracking_dict(), digest=digest)
        return {
            "known_green_zone": self._estimate_to_dict(self.state.known_green_zone),
            "known_object": self._estimate_to_dict(self.state.known_object),
            "exploration_digest": digest,
        }

    def build_exploration_digest(self) -> dict[str, object]:
        """Build the compact recurrent exploration digest for the LLM."""
        current_node = self._get_current_node()
        frontier_nodes = self._select_frontier_nodes(current_node)
        gap = self._nearest_unresolved_gap(current_node)
        status = self._compute_exploration_status(current_node, frontier_nodes, gap)
        return {
            "situation_summary": self._build_situation_summary(status, gap),
            "current_node": self._node_to_digest(current_node, graph_distance=0)
            if current_node is not None
            else None,
            "frontier_nodes": [
                self._node_to_digest(node, graph_distance=distance)
                for node, distance in frontier_nodes
            ],
            "exploration_status": status,
        }

    def get_coverage_mask(self) -> CoverageMask:
        """Return a copy of the raster searched-area mask for rendering."""
        return [row.copy() for row in self.state.coverage_mask]

    def get_searched_area_fraction(self) -> float:
        """Return the fraction of workspace raster cells marked searched."""
        searched_count = self._count_searched_cells()
        total_count = CONFIG.coverage_grid_resolution * CONFIG.coverage_grid_resolution
        return round(searched_count / total_count, 4)

    def _graph_to_tracking_dict(self) -> dict[str, object]:
        """Build a serializable internal graph snapshot for tracking files."""
        return {
            "current_node_id": self.state.current_node_id,
            "place_merge_radius": PLACE_MERGE_RADIUS,
            "nodes": [
                {
                    "id": node.node_id,
                    "position": self._round_point(node.position),
                    "visit_count": node.visit_count,
                    "last_visit_step": node.last_visit_step,
                    "local_detections": dict(node.local_detections),
                    "tried_exits": dict(sorted(node.tried_exits.items())),
                    "blocked_exits": sorted(node.blocked_exits),
                    "low_progress_exits": sorted(node.low_progress_exits),
                    "outgoing_edges": {
                        direction: list(edge_ids)
                        for direction, edge_ids in sorted(node.outgoing_edges.items())
                    },
                }
                for node in self.state.nodes
            ],
            "edges": [
                {
                    "id": edge.edge_id,
                    "source_node_id": edge.source_node_id,
                    "target_node_id": edge.target_node_id,
                    "direction": edge.direction,
                    "validator_decision": edge.validator_decision,
                    "outcome_status": edge.outcome_status,
                    "movement_delta": self._round_point(edge.movement_delta),
                    "step": edge.step,
                    "requested_action": edge.requested_action,
                    "applied_action": edge.applied_action,
                }
                for edge in self.state.edges
            ],
        }

    def _build_initial_state(self) -> MemoryState:
        """Build the initial memory state for a new episode."""
        return MemoryState(coverage_mask=self._build_empty_coverage_mask())

    def _choose_better_estimate(
        self,
        current: EntityEstimate | None,
        candidate: EntityEstimate,
    ) -> EntityEstimate:
        """Keep the higher-confidence entity estimate."""
        if current is None or candidate.confidence >= current.confidence:
            return candidate
        return current

    def _estimate_to_dict(
        self, estimate: EntityEstimate | None
    ) -> dict[str, object] | None:
        """Convert an entity estimate into a serializable dictionary."""
        if estimate is None:
            return None

        return {
            "position": estimate.position,
            "confidence": estimate.confidence,
        }

    def _get_current_node(self) -> ExperienceNode | None:
        if self.state.current_node_id is None:
            return None
        return self._get_node_by_id(self.state.current_node_id)

    def _get_node_by_id(self, node_id: int) -> ExperienceNode:
        try:
            return self.state.nodes[node_id]
        except IndexError as exc:
            raise ValueError(f"Unknown node id: {node_id}") from exc

    def _get_or_create_node(self, position: Point2D) -> ExperienceNode:
        nearest_node: ExperienceNode | None = None
        nearest_distance = float("inf")
        for node in self.state.nodes:
            node_distance = self._distance(position, node.position)
            if node_distance < nearest_distance:
                nearest_node = node
                nearest_distance = node_distance

        if nearest_node is not None and nearest_distance <= PLACE_MERGE_RADIUS:
            return nearest_node

        node = ExperienceNode(node_id=len(self.state.nodes), position=position)
        self.state.nodes.append(node)
        return node

    def _visit_node(
        self,
        node: ExperienceNode,
        sensed_position: Point2D,
        step: int,
    ) -> None:
        node.visit_count += 1
        node.last_visit_step = step
        if node.visit_count == 1:
            node.position = sensed_position
            return

        previous_weight = node.visit_count - 1
        node.position = (
            (node.position[0] * previous_weight + sensed_position[0]) / node.visit_count,
            (node.position[1] * previous_weight + sensed_position[1]) / node.visit_count,
        )

    def _attach_detections(
        self,
        node: ExperienceNode,
        detections: Sequence[Mapping[str, object]],
    ) -> None:
        for detection in detections:
            entity_type = self._require_str(detection, "type")
            position = self._require_point(detection, "position")
            confidence = self._require_float(detection, "confidence")
            previous = node.local_detections.get(entity_type)
            if previous is not None:
                previous_confidence = previous.get("confidence")
                if (
                    isinstance(previous_confidence, int | float)
                    and confidence < float(previous_confidence)
                ):
                    continue
            node.local_detections[entity_type] = {
                "position": position,
                "confidence": confidence,
            }

    def _set_exit_outcome(
        self,
        node: ExperienceNode,
        direction: str,
        status: OutcomeStatus,
    ) -> None:
        node.tried_exits[direction] = status
        node.blocked_exits.discard(direction)
        node.low_progress_exits.discard(direction)
        if status == "blocked":
            node.blocked_exits.add(direction)
        elif status == "low_progress":
            node.low_progress_exits.add(direction)

    def _classify_outcome(
        self,
        start_position: Point2D,
        end_position: Point2D,
        applied_action: Mapping[str, object] | None,
        validator_decision: str,
    ) -> OutcomeStatus:
        if validator_decision == "reject" or applied_action is None:
            return "blocked"

        movement_distance = self._distance(start_position, end_position)
        if movement_distance <= NEAR_ZERO_MOVEMENT:
            return "blocked"
        if movement_distance < LOW_PROGRESS_DISTANCE:
            return "low_progress"
        return "moved_to_node"

    def _direction_from_action(
        self,
        requested_action: Mapping[str, object],
        applied_action: Mapping[str, object] | None,
        start_position: Point2D,
        end_position: Point2D,
    ) -> str | None:
        action_type = requested_action.get("type")
        if action_type not in {"move", "scan"}:
            return None

        requested_direction = requested_action.get("direction")
        if isinstance(requested_direction, str) and requested_direction in _DIRECTION_DELTAS:
            return requested_direction

        dx, dy = self._movement_delta_from_action(applied_action)
        if dx == 0.0 and dy == 0.0:
            dx = end_position[0] - start_position[0]
            dy = end_position[1] - start_position[1]
        if abs(dx) <= NEAR_ZERO_MOVEMENT and abs(dy) <= NEAR_ZERO_MOVEMENT:
            dx, dy = self._movement_delta_from_action(requested_action)
        if abs(dx) <= NEAR_ZERO_MOVEMENT and abs(dy) <= NEAR_ZERO_MOVEMENT:
            return None

        movement_angle = atan2(dy, dx)
        return max(
            _DIRECTIONS,
            key=lambda entry: cos(movement_angle) * entry[1][0]
            + sin(movement_angle) * entry[1][1],
        )[0]

    def _movement_delta_from_action(
        self,
        action: Mapping[str, object] | None,
    ) -> Point2D:
        if action is None:
            return (0.0, 0.0)
        dx = action.get("dx")
        dy = action.get("dy")
        if (
            isinstance(dx, bool)
            or isinstance(dy, bool)
            or not isinstance(dx, int | float)
            or not isinstance(dy, int | float)
        ):
            return (0.0, 0.0)
        return (float(dx), float(dy))

    def _select_frontier_nodes(
        self,
        current_node: ExperienceNode | None,
    ) -> list[tuple[ExperienceNode, int]]:
        if current_node is None:
            return []

        candidates: list[tuple[ExperienceNode, int]] = []
        queue: deque[tuple[int, int]] = deque([(current_node.node_id, 0)])
        visited = {current_node.node_id}
        last_candidate_distance: int | None = None

        while queue and len(visited) <= MAX_BFS_NODES:
            node_id, graph_distance = queue.popleft()
            node = self._get_node_by_id(node_id)

            if self._get_untried_exits(node):
                candidates.append((node, graph_distance))
                last_candidate_distance = graph_distance

            if (
                len(candidates) >= MAX_FRONTIER_NODES
                and last_candidate_distance is not None
                and graph_distance > last_candidate_distance
            ):
                break

            for neighbor_id in self._iter_successful_neighbors(node):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                queue.append((neighbor_id, graph_distance + 1))

        candidates.sort(
            key=lambda item: (
                item[1],
                item[0].visit_count,
                item[0].last_visit_step,
                item[0].node_id,
            )
        )
        return candidates[:MAX_FRONTIER_NODES]

    def _iter_successful_neighbors(self, node: ExperienceNode) -> list[int]:
        neighbors: list[int] = []
        for edge_ids in node.outgoing_edges.values():
            for edge_id in edge_ids:
                edge = self.state.edges[edge_id]
                if edge.outcome_status == "moved_to_node" and edge.target_node_id is not None:
                    neighbors.append(edge.target_node_id)
        return neighbors

    def _compute_exploration_status(
        self,
        current_node: ExperienceNode | None,
        frontier_nodes: Sequence[tuple[ExperienceNode, int]],
        gap: dict[str, object] | None,
    ) -> ExplorationStatus:
        if current_node is not None and self._get_untried_exits(current_node):
            return "local_frontier_available"
        if frontier_nodes:
            return "backtrack_to_frontier"
        if gap is not None:
            return "geometric_gap_implied"
        return "genuinely_exhausted"

    def _nearest_unresolved_gap(
        self,
        current_node: ExperienceNode | None,
    ) -> dict[str, object] | None:
        recent_node_ids = self._recent_node_ids(current_node)
        candidates: list[dict[str, object]] = []
        for edge in self.state.edges:
            if edge.outcome_status != "moved_to_node":
                continue
            if not self._is_diagonal_movement(edge):
                continue
            source_node = self._get_node_by_id(edge.source_node_id)
            flanks = self._flanking_orthogonal_directions(edge)
            if flanks is None:
                continue
            unresolved_flanks = [
                direction
                for direction in flanks
                if self._is_unresolved_gap_flank(source_node, direction)
            ]
            if not unresolved_flanks:
                continue
            if recent_node_ids and edge.source_node_id not in recent_node_ids:
                continue
            candidates.append(
                {
                    "source_node_id": edge.source_node_id,
                    "source_position": self._round_point(source_node.position),
                    "diagonal_direction": edge.direction,
                    "unresolved_flanking_exits": unresolved_flanks,
                    "step": edge.step,
                }
            )

        if not candidates:
            return None
        return max(candidates, key=lambda candidate: int(candidate["step"]))

    def _is_unresolved_gap_flank(
        self,
        source_node: ExperienceNode,
        direction: str,
    ) -> bool:
        outcome = source_node.tried_exits.get(direction)
        if outcome is None:
            return True
        if outcome == "blocked":
            return False
        if outcome == "low_progress":
            return True
        return not self._has_successful_edge_to_nearby_node(source_node, direction)

    def _has_successful_edge_to_nearby_node(
        self,
        source_node: ExperienceNode,
        direction: str,
    ) -> bool:
        for edge_id in source_node.outgoing_edges.get(direction, []):
            edge = self.state.edges[edge_id]
            if edge.outcome_status != "moved_to_node" or edge.target_node_id is None:
                continue
            target_node = self._get_node_by_id(edge.target_node_id)
            if (
                self._distance(source_node.position, target_node.position)
                <= CONFIG.scan_step * 1.5 + PLACE_MERGE_RADIUS
            ):
                return True
        return False

    def _recent_node_ids(self, current_node: ExperienceNode | None) -> set[int]:
        node_ids: set[int] = set()
        if current_node is not None:
            node_ids.add(current_node.node_id)
            node_ids.update(self._bounded_neighbor_ids(current_node.node_id, max_distance=3))
            node_ids.update(
                node.node_id
                for node in self.state.nodes
                if self._distance(node.position, current_node.position) <= CONFIG.scan_step * 3.0
            )
        for entry in self.state.recent_trajectory:
            source_node_id = entry.get("source_node_id")
            target_node_id = entry.get("target_node_id")
            if isinstance(source_node_id, int):
                node_ids.add(source_node_id)
            if isinstance(target_node_id, int):
                node_ids.add(target_node_id)
        return node_ids

    def _bounded_neighbor_ids(self, node_id: int, max_distance: int) -> set[int]:
        seen = {node_id}
        queue: deque[tuple[int, int]] = deque([(node_id, 0)])
        while queue:
            current_id, distance = queue.popleft()
            if distance >= max_distance:
                continue
            node = self._get_node_by_id(current_id)
            for neighbor_id in self._iter_successful_neighbors(node):
                if neighbor_id in seen:
                    continue
                seen.add(neighbor_id)
                queue.append((neighbor_id, distance + 1))
        return seen

    def _is_diagonal_movement(self, edge: ExperienceEdge) -> bool:
        if edge.direction in _DIAGONAL_FLANKS:
            return True
        dx, dy = edge.movement_delta
        movement_magnitude = hypot(dx, dy)
        if movement_magnitude <= NEAR_ZERO_MOVEMENT:
            return False
        return (
            abs(dx) >= movement_magnitude * 0.35
            and abs(dy) >= movement_magnitude * 0.35
        )

    def _flanking_orthogonal_directions(
        self,
        edge: ExperienceEdge,
    ) -> tuple[str, str] | None:
        if edge.direction in _DIAGONAL_FLANKS:
            return _DIAGONAL_FLANKS[edge.direction]

        dx, dy = edge.movement_delta
        if abs(dx) <= NEAR_ZERO_MOVEMENT or abs(dy) <= NEAR_ZERO_MOVEMENT:
            return None
        vertical = "up" if dy > 0.0 else "down"
        horizontal = "right" if dx > 0.0 else "left"
        return (vertical, horizontal)

    def _build_situation_summary(
        self,
        status: ExplorationStatus,
        gap: Mapping[str, object] | None,
    ) -> str:
        node_count = len(self.state.nodes)
        if node_count <= 2:
            sentences = [
                "Exploration has just started; only the start area and one nearby place are known."
            ]
        else:
            scale = self._exploration_scale(node_count)
            sentences = [
                f"{node_count} remembered places form a {scale} explored area.",
                self._spread_sentence(),
            ]

        confidence, reason = self._confidence_label(status, gap)
        sentences.append(f"Confidence is {confidence}: {reason}.")
        sentences.append(self._task_memory_sentence())
        if status == "geometric_gap_implied" and gap is not None:
            source_position = gap.get("source_position")
            flanks = gap.get("unresolved_flanking_exits")
            sentences.append(
                "A diagonal move left an unresolved geometric gap near "
                f"{source_position}; cautiously probe {flanks} if the task is incomplete."
            )
        return " ".join(sentences[:4])

    def _exploration_scale(self, node_count: int) -> str:
        if node_count <= 4:
            return "early"
        if node_count <= 12:
            return "moderate"
        return "broad"

    def _spread_sentence(self) -> str:
        if not self.state.nodes:
            return "No explored shape is known yet."
        xs = [node.position[0] for node in self.state.nodes]
        ys = [node.position[1] for node in self.state.nodes]
        spread_x = max(xs) - min(xs)
        spread_y = max(ys) - min(ys)
        if spread_x < PLACE_MERGE_RADIUS and spread_y < PLACE_MERGE_RADIUS:
            return "The remembered places are tightly clustered near the start."
        if spread_x >= spread_y * 1.4:
            return "The explored shape spreads mostly left-right from the start."
        if spread_y >= spread_x * 1.4:
            return "The explored shape spreads mostly up-down from the start."
        return "The explored shape spreads in both horizontal and vertical directions."

    def _confidence_label(
        self,
        status: ExplorationStatus,
        gap: Mapping[str, object] | None,
    ) -> tuple[str, str]:
        low_progress_count = sum(len(node.low_progress_exits) for node in self.state.nodes)
        if status == "genuinely_exhausted":
            return ("high", "all remembered exits have been tried or blocked")
        if gap is not None:
            return ("low", "a diagonal path implies unresolved neighboring exits")
        if low_progress_count >= 3:
            return ("medium", "several exits made only weak progress")
        if status == "backtrack_to_frontier":
            return ("medium", "frontier exits remain away from the current place")
        return ("medium", "nearby untried exits remain")

    def _task_memory_sentence(self) -> str:
        object_text = (
            "object has been detected"
            if self.state.known_object is not None
            else "object has not been detected"
        )
        zone_text = (
            "green zone has been detected"
            if self.state.known_green_zone is not None
            else "green zone has not been detected"
        )
        return f"Task memory: the {object_text}, and the {zone_text}."

    def _node_to_digest(
        self,
        node: ExperienceNode | None,
        *,
        graph_distance: int | None,
    ) -> dict[str, object]:
        if node is None:
            return {}
        digest: dict[str, object] = {
            "id": f"n{node.node_id}",
            "approx_position": self._round_point(node.position),
            "visit_count": node.visit_count,
            "detections": dict(node.local_detections),
            "exit_outcomes": {
                direction: node.tried_exits[direction]
                for direction, _ in _DIRECTIONS
                if direction in node.tried_exits
            },
            "untried_exits": self._get_untried_exits(node),
        }
        if graph_distance is not None:
            digest["graph_distance"] = graph_distance
        return digest

    def _get_untried_exits(self, node: ExperienceNode) -> list[str]:
        return [
            direction
            for direction, _ in _DIRECTIONS
            if node.tried_exits.get(direction, "untried") == "untried"
        ]

    def _build_empty_coverage_mask(self) -> CoverageMask:
        """Build an empty row-major coverage mask."""
        resolution = CONFIG.coverage_grid_resolution
        return [[False for _ in range(resolution)] for _ in range(resolution)]

    def _mark_sensor_disk(self, center: Point2D) -> None:
        """Mark raster cells whose centers fall inside the sensor disk."""
        for row, col, cell_center in self._iter_coverage_cells():
            if self._is_inside_sensor_disk(cell_center, center):
                self.state.coverage_mask[row][col] = True

    def _count_searched_cells(self) -> int:
        """Count searched raster cells."""
        return sum(1 for row in self.state.coverage_mask for searched in row if searched)

    def _iter_coverage_cells(self) -> Sequence[tuple[int, int, Point2D]]:
        """Yield row, column, and cell-center coordinates for the coverage raster."""
        resolution = CONFIG.coverage_grid_resolution
        cell_width = CONFIG.workspace_width / resolution
        cell_height = CONFIG.workspace_height / resolution
        return [
            (
                row,
                col,
                ((col + 0.5) * cell_width, (row + 0.5) * cell_height),
            )
            for row in range(resolution)
            for col in range(resolution)
        ]

    def _is_inside_sensor_disk(self, point: Point2D, center: Point2D) -> bool:
        """Return whether point lies inside the observed sensor disk."""
        dx = point[0] - center[0]
        dy = point[1] - center[1]
        return dx * dx + dy * dy <= CONFIG.sensor_radius * CONFIG.sensor_radius

    def _coerce_point(self, position: Point2D) -> Point2D:
        """Normalize a 2D position to floats."""
        x, y = position
        return (float(x), float(y))

    def _round_point(self, position: Point2D) -> Point2D:
        return (round(position[0], 3), round(position[1], 3))

    def _distance(self, left: Point2D, right: Point2D) -> float:
        return hypot(left[0] - right[0], left[1] - right[1])

    def _require_str(self, data: Mapping[str, object], key: str) -> str:
        """Read a required string field from a mapping."""
        value = data.get(key)
        if not isinstance(value, str):
            raise ValueError(f"Expected '{key}' to be a string.")
        return value

    def _require_float(self, data: Mapping[str, object], key: str) -> float:
        """Read a required numeric field from a mapping."""
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"Expected '{key}' to be numeric.")
        return float(value)

    def _require_point(self, data: Mapping[str, object], key: str) -> Point2D:
        """Read a required 2D point field from a mapping."""
        value = data.get(key)
        if not isinstance(value, tuple | list) or len(value) != 2:
            raise ValueError(f"Expected '{key}' to be a 2D point.")

        x, y = value
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, int | float)
            or not isinstance(y, int | float)
        ):
            raise ValueError(f"Expected '{key}' to contain numeric coordinates.")

        return (float(x), float(y))
