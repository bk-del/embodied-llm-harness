from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import hypot, sqrt

from config import CONFIG

Point2D = tuple[float, float]
CoverageMask = list[list[bool]]

_DIAGONAL_COMPONENT = sqrt(0.5)
_EXPLORATION_DIRECTIONS: tuple[tuple[str, Point2D], ...] = (
    ("up", (0.0, 1.0)),
    ("down", (0.0, -1.0)),
    ("left", (-1.0, 0.0)),
    ("right", (1.0, 0.0)),
    ("up_left", (-_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("up_right", (_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("down_left", (-_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
    ("down_right", (_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
)


@dataclass(frozen=True)
class EntityEstimate:
    """Store a remembered entity location and confidence."""

    position: Point2D
    confidence: float


@dataclass
class ExperiencePlace:
    """Store what the agent has experienced from one remembered place."""

    place_id: str
    position: Point2D
    visit_count: int = 0
    detections: dict[str, EntityEstimate] = field(default_factory=dict)
    action_outcomes: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass
class MemoryState:
    """Store mutable within-episode memory."""

    known_green_zone: EntityEstimate | None = None
    known_object: EntityEstimate | None = None
    scan_points: list[Point2D] = field(default_factory=list)
    coverage_mask: CoverageMask = field(default_factory=list)
    recent_action_history: list[dict[str, object]] = field(default_factory=list)
    recent_trajectory: list[dict[str, object]] = field(default_factory=list)
    places: dict[str, ExperiencePlace] = field(default_factory=dict)
    current_place_id: str | None = None
    next_place_index: int = 0
    pending_detections: list[dict[str, object]] = field(default_factory=list)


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
        """Update remembered entities using the latest local detections."""
        normalized_detections: list[dict[str, object]] = []

        for detection in detections:
            entity_type = self._require_str(detection, "type")
            position = self._require_point(detection, "position")
            confidence = self._require_float(detection, "confidence")

            estimate = EntityEstimate(position=position, confidence=confidence)
            normalized_detections.append(
                {
                    "type": entity_type,
                    "position": position,
                    "confidence": confidence,
                }
            )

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

        if self.state.current_place_id is None:
            self.state.pending_detections.extend(normalized_detections)
            return

        current_place = self.state.places[self.state.current_place_id]
        self._add_detections_to_place(current_place, normalized_detections)

    def mark_position_explored(self, position: Point2D) -> None:
        """Record a sensed position and add it to the experience graph."""
        point = self._coerce_point(position)
        self.state.scan_points.append(point)
        self._mark_sensor_disk(point)

        place = self._get_or_create_place(point)
        place.visit_count += 1
        self.state.current_place_id = place.place_id

        if self.state.pending_detections:
            self._add_detections_to_place(place, self.state.pending_detections)
            self.state.pending_detections = []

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
        """Append movement outcome and update the experience graph."""
        self.state.recent_trajectory.append(
            {
                "step": step,
                "stage": stage,
                "start_position": start_position,
                "end_position": end_position,
                "requested_action": dict(requested_action),
                "applied_action": dict(applied_action)
                if applied_action is not None
                else None,
                "validator_decision": validator_decision,
            }
        )

        if len(self.state.recent_trajectory) > CONFIG.trajectory_history_size:
            self.state.recent_trajectory = self.state.recent_trajectory[
                -CONFIG.trajectory_history_size :
            ]

        self._record_action_outcome(
            start_position=start_position,
            end_position=end_position,
            requested_action=requested_action,
            applied_action=applied_action,
            validator_decision=validator_decision,
            step=step,
        )

    def to_observation_dict(self) -> dict[str, object]:
        """Build the memory snapshot exposed in the observation."""
        return {
            "known_green_zone": self._estimate_to_dict(self.state.known_green_zone),
            "known_object": self._estimate_to_dict(self.state.known_object),
            "experience_graph": self.get_experience_graph(),
            "recent_action_history": list(self.state.recent_action_history),
            "recent_trajectory": list(self.state.recent_trajectory),
        }

    def get_coverage_mask(self) -> CoverageMask:
        """Return a copy of the raster searched-area mask for rendering."""
        return [row.copy() for row in self.state.coverage_mask]

    def get_searched_area_fraction(self) -> float:
        """Return the fraction of workspace raster cells marked searched."""
        searched_count = self._count_searched_cells()
        total_count = CONFIG.coverage_grid_resolution * CONFIG.coverage_grid_resolution
        return round(searched_count / total_count, 4)

    def get_experience_graph(self) -> dict[str, object]:
        """Return a compact graph of visited places and action outcomes."""
        current_place = self._get_current_place()
        current_summary = (
            self._place_to_observation(current_place) if current_place is not None else None
        )

        return {
            "description": (
                "Agent-built memory of visited places and observed action outcomes only; "
                "unknown space is not represented until sensed or probed."
            ),
            "searched_area_fraction": self.get_searched_area_fraction(),
            "observed_points_count": len(self.state.scan_points),
            "current_place": current_summary,
            "recent_path": self._get_recent_path(),
            "nearby_places": self._get_nearby_place_observations(current_place),
            "nearest_place_with_untried_exits": (
                self._get_nearest_place_with_untried_exits(current_place)
            ),
        }

    def _build_initial_state(self) -> MemoryState:
        """Build the initial memory state for a new episode."""
        return MemoryState(coverage_mask=self._build_empty_coverage_mask())

    def _record_action_outcome(
        self,
        *,
        start_position: Point2D,
        end_position: Point2D,
        requested_action: Mapping[str, object],
        applied_action: Mapping[str, object] | None,
        validator_decision: str,
        step: int,
    ) -> None:
        """Record one attempted movement as an outcome from a remembered place."""
        action = applied_action if applied_action is not None else requested_action
        action_type = action.get("type")
        if action_type not in {"move", "scan"}:
            return

        direction = self._direction_from_action_or_delta(
            action,
            start_position,
            end_position,
        )
        if direction is None:
            return

        start_place = self._get_or_create_place(start_position)
        moved_distance = distance(start_position, end_position)

        outcome: dict[str, object] = {
            "status": "tried",
            "validator_decision": validator_decision,
            "last_step": step,
            "start_position": start_position,
            "end_position": end_position,
        }

        if validator_decision == "reject" or (
            validator_decision == "clip" and moved_distance < CONFIG.motion_substep_delta
        ):
            outcome["status"] = "blocked"
        elif moved_distance < CONFIG.scan_step * 0.5:
            outcome["status"] = "low_progress"
        else:
            end_place = self._get_or_create_place(end_position)
            outcome.update(
                {
                    "status": "moved_to_place",
                    "target_place_id": end_place.place_id,
                    "target_position": end_place.position,
                }
            )

        start_place.action_outcomes[direction] = outcome

    def _direction_from_action_or_delta(
        self,
        action: Mapping[str, object],
        start_position: Point2D,
        end_position: Point2D,
    ) -> str | None:
        """Return the nearest configured direction for a movement attempt."""
        direction_value = action.get("direction")
        direction_names = {direction for direction, _ in _EXPLORATION_DIRECTIONS}
        if isinstance(direction_value, str) and direction_value in direction_names:
            return direction_value

        dx_value = action.get("dx")
        dy_value = action.get("dy")
        if isinstance(dx_value, bool) or not isinstance(dx_value, int | float):
            dx = end_position[0] - start_position[0]
        else:
            dx = float(dx_value)

        if isinstance(dy_value, bool) or not isinstance(dy_value, int | float):
            dy = end_position[1] - start_position[1]
        else:
            dy = float(dy_value)

        magnitude = hypot(dx, dy)
        if magnitude < 1e-9:
            return None

        unit_delta = (dx / magnitude, dy / magnitude)
        return min(
            _EXPLORATION_DIRECTIONS,
            key=lambda entry: _direction_distance(unit_delta, entry[1]),
        )[0]

    def _get_or_create_place(self, position: Point2D) -> ExperiencePlace:
        """Return the existing nearby place or create a new one."""
        point = self._coerce_point(position)
        nearest_place = self._get_nearest_place(point)
        if (
            nearest_place is not None
            and distance(nearest_place.position, point) <= CONFIG.place_merge_radius
        ):
            return nearest_place

        place_id = f"p{self.state.next_place_index}"
        self.state.next_place_index += 1
        place = ExperiencePlace(place_id=place_id, position=point)
        self.state.places[place_id] = place
        return place

    def _get_nearest_place(self, position: Point2D) -> ExperiencePlace | None:
        """Return the nearest remembered place to a position."""
        if not self.state.places:
            return None

        return min(
            self.state.places.values(),
            key=lambda place: distance(place.position, position),
        )

    def _get_current_place(self) -> ExperiencePlace | None:
        """Return the current place if one has been established."""
        if self.state.current_place_id is None:
            return None
        return self.state.places.get(self.state.current_place_id)

    def _place_to_observation(self, place: ExperiencePlace) -> dict[str, object]:
        """Convert an experience place to the observation shape."""
        action_memory = self._action_memory_for_place(place)
        untried_directions = [
            direction
            for direction, _ in _EXPLORATION_DIRECTIONS
            if action_memory[direction]["status"] == "untried"
        ]

        return {
            "id": place.place_id,
            "position": place.position,
            "visit_count": place.visit_count,
            "detected_entities": {
                entity_type: self._estimate_to_dict(estimate)
                for entity_type, estimate in place.detections.items()
            },
            "action_memory": action_memory,
            "untried_directions": untried_directions,
            "exhausted": len(untried_directions) == 0,
        }

    def _action_memory_for_place(
        self,
        place: ExperiencePlace,
    ) -> dict[str, dict[str, object]]:
        """Return complete action memory for all exploration directions."""
        return {
            direction: dict(
                place.action_outcomes.get(
                    direction,
                    {"status": "untried"},
                )
            )
            for direction, _ in _EXPLORATION_DIRECTIONS
        }

    def _get_recent_path(self) -> list[dict[str, object]]:
        """Return a compact path of recently visited places."""
        recent_places: list[ExperiencePlace] = []
        seen_place_ids: set[str] = set()

        for point in self.state.scan_points[-CONFIG.trajectory_history_size :]:
            place = self._get_nearest_place(point)
            if place is None or place.place_id in seen_place_ids:
                continue
            recent_places.append(place)
            seen_place_ids.add(place.place_id)

        return [
            {
                "id": place.place_id,
                "position": place.position,
                "visit_count": place.visit_count,
            }
            for place in recent_places
        ]

    def _get_nearby_place_observations(
        self,
        current_place: ExperiencePlace | None,
    ) -> list[dict[str, object]]:
        """Return nearby remembered places without exposing a full map."""
        if current_place is None:
            return []

        other_places = [
            place
            for place in self.state.places.values()
            if place.place_id != current_place.place_id
        ]
        nearby_places = sorted(
            other_places,
            key=lambda place: distance(current_place.position, place.position),
        )[: CONFIG.experience_graph_observation_places]

        return [
            {
                "id": place.place_id,
                "position": place.position,
                "distance_from_current": round(
                    distance(current_place.position, place.position),
                    4,
                ),
                "untried_directions": self._untried_directions(place),
                "exhausted": len(self._untried_directions(place)) == 0,
            }
            for place in nearby_places
        ]

    def _get_nearest_place_with_untried_exits(
        self,
        current_place: ExperiencePlace | None,
    ) -> dict[str, object] | None:
        """Return the nearest remembered place that still has untried exits."""
        if current_place is None:
            return None

        candidates = [
            place
            for place in self.state.places.values()
            if place.place_id != current_place.place_id
            and len(self._untried_directions(place)) > 0
        ]
        if not candidates:
            return None

        nearest_place = min(
            candidates,
            key=lambda place: distance(current_place.position, place.position),
        )
        return {
            "id": nearest_place.place_id,
            "position": nearest_place.position,
            "distance_from_current": round(
                distance(current_place.position, nearest_place.position),
                4,
            ),
            "direction_from_current": self._direction_between_points(
                current_place.position,
                nearest_place.position,
            ),
            "untried_directions": self._untried_directions(nearest_place),
        }

    def _untried_directions(self, place: ExperiencePlace) -> list[str]:
        """Return directions that have not been attempted from a place."""
        return [
            direction
            for direction, _ in _EXPLORATION_DIRECTIONS
            if direction not in place.action_outcomes
        ]

    def _direction_between_points(self, start: Point2D, target: Point2D) -> str:
        """Return the closest named direction from start to target."""
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        magnitude = hypot(dx, dy)
        if magnitude == 0.0:
            return "current"

        unit_delta = (dx / magnitude, dy / magnitude)
        return min(
            _EXPLORATION_DIRECTIONS,
            key=lambda entry: _direction_distance(unit_delta, entry[1]),
        )[0]

    def _add_detections_to_place(
        self,
        place: ExperiencePlace,
        detections: Sequence[Mapping[str, object]],
    ) -> None:
        """Attach local detections to a remembered place."""
        for detection in detections:
            entity_type = self._require_str(detection, "type")
            position = self._require_point(detection, "position")
            confidence = self._require_float(detection, "confidence")
            candidate = EntityEstimate(position=position, confidence=confidence)
            place.detections[entity_type] = self._choose_better_estimate(
                place.detections.get(entity_type),
                candidate,
            )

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

    def _build_empty_coverage_mask(self) -> CoverageMask:
        """Build an empty row-major coverage mask for renderer overlays only."""
        resolution = CONFIG.coverage_grid_resolution
        return [[False for _ in range(resolution)] for _ in range(resolution)]

    def _mark_sensor_disk(self, center: Point2D) -> None:
        """Mark raster cells whose centers fall inside the observed sensor disk."""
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

    def _require_str(self, data: Mapping[str, object], key: str) -> str:
        """Read a required string field from a mapping."""
        value = data.get(key)
        if not isinstance(value, str):
            raise ValueError(f"Expected '{key}' to be a string.")
        return value

    def _require_float(self, data: Mapping[str, object], key: str) -> float:
        """Read a required numeric field from a mapping"""
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"Expected '{key}' to be numeric.")
        return float(value)

    def _require_point(self, data: Mapping[str, object], key: str) -> Point2D:
        """Read a required 2D point field from a mapping"""
        value = data.get(key)
        if not isinstance(value, tuple | list) or len(value) != 2:
            raise ValueError(f"Expected '{key}' to be a 2D point.")

        x, y = value
        if isinstance(x, bool) or not isinstance(x, int | float):
            raise ValueError(f"Expected '{key}' to contain numeric coordinates.")
        if isinstance(y, bool) or not isinstance(y, int | float):
            raise ValueError(f"Expected '{key}' to contain numeric coordinates.")

        return (float(x), float(y))


def distance(point_a: Point2D, point_b: Point2D) -> float:
    """Compute Euclidean distance between two 2D points."""
    return hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def _direction_distance(direction_a: Point2D, direction_b: Point2D) -> float:
    """Return Euclidean distance between two direction vectors."""
    return hypot(direction_a[0] - direction_b[0], direction_a[1] - direction_b[1])
