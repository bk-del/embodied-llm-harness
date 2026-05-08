from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import hypot, sqrt
from typing import Final

from config import CONFIG

Point2D = tuple[float, float]
CoverageMask = list[list[bool]]

_DIAGONAL_COMPONENT: Final[float] = sqrt(0.5)
_MEANINGFUL_COVERAGE_DELTA: Final[float] = 0.005
_LOW_PROGRESS_DISTANCE: Final[float] = CONFIG.scan_step * 0.5
_LOW_PROGRESS_WINDOW: Final[int] = 5
_OSCILLATION_WINDOW: Final[int] = 4
_FRONTIER_DIRECTIONS: tuple[tuple[str, Point2D], ...] = (
    ("up", (0.0, 1.0)),
    ("down", (0.0, -1.0)),
    ("left", (-1.0, 0.0)),
    ("right", (1.0, 0.0)),
    ("up_left", (-_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("up_right", (_DIAGONAL_COMPONENT, _DIAGONAL_COMPONENT)),
    ("down_left", (-_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
    ("down_right", (_DIAGONAL_COMPONENT, -_DIAGONAL_COMPONENT)),
)

_OPPOSITE_DIRECTIONS: dict[str, str] = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
    "up_left": "down_right",
    "up_right": "down_left",
    "down_left": "up_right",
    "down_right": "up_left",
}


@dataclass(frozen=True)
class EntityEstimate:
    """Store a remembered entity location and confidence."""

    position: Point2D
    confidence: float


@dataclass
class MemoryState:
    """Store mutable within-episode memory."""

    origin_position: Point2D | None = None
    known_green_zone: EntityEstimate | None = None
    known_object: EntityEstimate | None = None
    scan_points: list[Point2D] = field(default_factory=list)
    coverage_mask: CoverageMask = field(default_factory=list)
    recent_action_history: list[dict[str, object]] = field(default_factory=list)
    recent_trajectory: list[dict[str, object]] = field(default_factory=list)
    previous_searched_area_fraction: float = 0.0
    steps_since_meaningful_new_coverage: int = 0
    recent_low_progress_history: list[bool] = field(default_factory=list)
    recent_low_progress_moves: int = 0
    oscillation_detected: bool = False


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
        for detection in detections:
            entity_type = self._require_str(detection, "type")
            position = self._require_point(detection, "position")
            confidence = self._require_float(detection, "confidence")

            estimate = EntityEstimate(position=position, confidence=confidence)

            if entity_type == "green_zone":
                if self.state.known_green_zone is None:
                    self._mark_meaningful_progress()
                self.state.known_green_zone = self._choose_better_estimate(
                    self.state.known_green_zone,
                    estimate,
                )
            elif entity_type == "object":
                if self.state.known_object is None:
                    self._mark_meaningful_progress()
                self.state.known_object = self._choose_better_estimate(
                    self.state.known_object,
                    estimate,
                )

    def mark_position_explored(self, position: Point2D) -> None:
        """Record a sensed position and add its sensor disk to coverage."""
        point = self._coerce_point(position)
        if self.state.origin_position is None:
            self.state.origin_position = point

        previous_fraction = self.get_searched_area_fraction()
        self.state.scan_points.append(point)
        self._mark_sensor_disk(point)
        current_fraction = self.get_searched_area_fraction()
        self._update_coverage_progress(previous_fraction, current_fraction)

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
        """Append a compact movement outcome to recent trajectory memory."""
        start = self._coerce_point(start_position)
        end = self._coerce_point(end_position)
        requested_action_copy = dict(requested_action)
        applied_action_copy = dict(applied_action) if applied_action is not None else None
        movement_status = self._classify_movement_status(
            start_position=start,
            end_position=end,
            requested_action=requested_action_copy,
            applied_action=applied_action_copy,
            validator_decision=validator_decision,
        )

        self.state.recent_trajectory.append(
            {
                "step": step,
                "stage": stage,
                "start_position": start,
                "end_position": end,
                "requested_action": requested_action_copy,
                "applied_action": applied_action_copy,
                "validator_decision": validator_decision,
                "movement_status": movement_status,
            }
        )

        if len(self.state.recent_trajectory) > CONFIG.trajectory_history_size:
            self.state.recent_trajectory = self.state.recent_trajectory[
                -CONFIG.trajectory_history_size :
            ]

        if movement_status is not None:
            self._update_low_progress_history(movement_status != "moved")
            self.state.oscillation_detected = self._detect_oscillation()

    def to_observation_dict(self) -> dict[str, object]:
        """Build the memory snapshot exposed in the observation."""
        scan_points = list(self.state.scan_points)

        return {
            "known_green_zone": self._estimate_to_dict(self.state.known_green_zone),
            "known_object": self._estimate_to_dict(self.state.known_object),
            "coverage": {
                "searched_area_fraction": self.get_searched_area_fraction(),
                "observed_points_count": len(scan_points),
                "recent_observation_points": [
                    self.to_relative_position(point)
                    for point in scan_points[-CONFIG.recent_action_history_size :]
                ],
                "candidate_exploration_directions": (
                    self.get_candidate_exploration_directions()
                ),
                "steps_since_meaningful_new_coverage": (
                    self.state.steps_since_meaningful_new_coverage
                ),
                "recent_low_progress_moves": self.state.recent_low_progress_moves,
                "oscillation_detected": self.state.oscillation_detected,
            },
            "recent_action_history": list(self.state.recent_action_history),
            "recent_trajectory": self._recent_trajectory_to_observation(),
        }

    def get_coverage_mask(self) -> CoverageMask:
        """Return a copy of the raster searched-area mask for rendering."""
        return [row.copy() for row in self.state.coverage_mask]

    def get_searched_area_fraction(self) -> float:
        """Return the fraction of workspace raster cells marked searched."""
        searched_count = self._count_searched_cells()
        total_count = CONFIG.coverage_grid_resolution * CONFIG.coverage_grid_resolution
        return round(searched_count / total_count, 4)

    def get_frontier_directions(self) -> list[dict[str, object]]:
        """Estimate which scan directions would add the most new sensor coverage."""
        return self.get_candidate_exploration_directions()

    def get_candidate_exploration_directions(self) -> list[dict[str, object]]:
        """Return lightly ranked candidate directions without exposing raw scores."""
        if not self.state.scan_points:
            return []

        current_position = self.state.scan_points[-1]
        frontier_directions = [
            self._estimate_frontier_direction(direction, unit_delta, current_position)
            for direction, unit_delta in _FRONTIER_DIRECTIONS
        ]
        ranked_entries = sorted(frontier_directions, key=self._frontier_sort_key)
        return [
            {
                "direction": entry["direction"],
                "coverage_hint": self._coverage_hint(entry),
            }
            for entry in ranked_entries
        ]

    def to_relative_position(self, position: Point2D) -> Point2D:
        """Convert a world position into coordinates relative to the start."""
        point = self._coerce_point(position)
        origin = self.state.origin_position
        if origin is None:
            return point
        return (round(point[0] - origin[0], 4), round(point[1] - origin[1], 4))

    def to_world_position(self, relative_position: Point2D) -> Point2D:
        """Convert a remembered relative position back to world coordinates."""
        point = self._coerce_point(relative_position)
        origin = self.state.origin_position
        if origin is None:
            return point
        return (point[0] + origin[0], point[1] + origin[1])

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

    def _recent_trajectory_to_observation(self) -> list[dict[str, object]]:
        """Return recent trajectory with relative positions for LLM-facing memory."""
        trajectory: list[dict[str, object]] = []
        for entry in self.state.recent_trajectory:
            entry_copy = dict(entry)
            start_position = entry_copy.get("start_position")
            end_position = entry_copy.get("end_position")
            if isinstance(start_position, tuple | list) and len(start_position) == 2:
                entry_copy["start_position"] = self.to_relative_position(
                    (float(start_position[0]), float(start_position[1]))
                )
            if isinstance(end_position, tuple | list) and len(end_position) == 2:
                entry_copy["end_position"] = self.to_relative_position(
                    (float(end_position[0]), float(end_position[1]))
                )
            trajectory.append(entry_copy)
        return trajectory

    def _build_empty_coverage_mask(self) -> CoverageMask:
        """Build an empty row-major coverage mask."""
        resolution = CONFIG.coverage_grid_resolution
        return [[False for _ in range(resolution)] for _ in range(resolution)]

    def _mark_sensor_disk(self, center: Point2D) -> None:
        """Mark raster cells whose centers fall inside the sensor disk."""
        for row, col, cell_center in self._iter_coverage_cells():
            if self._is_inside_sensor_disk(cell_center, center):
                self.state.coverage_mask[row][col] = True

    def _estimate_frontier_direction(
        self,
        direction: str,
        unit_delta: Point2D,
        current_position: Point2D,
    ) -> dict[str, object]:
        """Estimate new coverage from scanning one configured step in a direction."""
        target_position, would_clip = self._clip_scan_target(current_position, unit_delta)
        new_cells = 0

        for row, col, cell_center in self._iter_coverage_cells():
            if self.state.coverage_mask[row][col]:
                continue
            if self._is_inside_sensor_disk(cell_center, target_position):
                new_cells += 1

        total_count = CONFIG.coverage_grid_resolution * CONFIG.coverage_grid_resolution
        return {
            "direction": direction,
            "estimated_new_coverage_fraction": round(new_cells / total_count, 4),
            "would_clip_to_bounds": would_clip,
        }

    def _coverage_hint(self, entry: dict[str, object]) -> str:
        new_coverage = entry["estimated_new_coverage_fraction"]
        if not isinstance(new_coverage, float):
            raise ValueError("Invalid frontier entry shape.")
        if new_coverage >= _MEANINGFUL_COVERAGE_DELTA:
            return "new_area_likely"
        if new_coverage > 0.0:
            return "some_overlap"
        return "mostly_known"

    def _frontier_sort_key(self, entry: dict[str, object]) -> tuple[float, str]:
        """Sort frontier entries by descending new coverage, then stable direction name."""
        new_coverage = entry["estimated_new_coverage_fraction"]
        direction = entry["direction"]
        if not isinstance(new_coverage, float) or not isinstance(direction, str):
            raise ValueError("Invalid frontier entry shape.")
        return (-new_coverage, direction)

    def _clip_scan_target(
        self,
        current_position: Point2D,
        unit_delta: Point2D,
    ) -> tuple[Point2D, bool]:
        """Return the bounded end point for a one-step scan direction."""
        unclipped_x = current_position[0] + unit_delta[0] * CONFIG.scan_step
        unclipped_y = current_position[1] + unit_delta[1] * CONFIG.scan_step
        clipped_x = min(max(unclipped_x, 0.0), CONFIG.workspace_width)
        clipped_y = min(max(unclipped_y, 0.0), CONFIG.workspace_height)
        return (clipped_x, clipped_y), (unclipped_x != clipped_x or unclipped_y != clipped_y)

    def _update_coverage_progress(
        self,
        previous_fraction: float,
        current_fraction: float,
    ) -> None:
        coverage_delta = current_fraction - previous_fraction
        if coverage_delta >= _MEANINGFUL_COVERAGE_DELTA:
            self._mark_meaningful_progress()
        elif self.state.scan_points:
            self.state.steps_since_meaningful_new_coverage += 1
        self.state.previous_searched_area_fraction = current_fraction

    def _mark_meaningful_progress(self) -> None:
        self.state.steps_since_meaningful_new_coverage = 0

    def _classify_movement_status(
        self,
        *,
        start_position: Point2D,
        end_position: Point2D,
        requested_action: Mapping[str, object],
        applied_action: Mapping[str, object] | None,
        validator_decision: str,
    ) -> str | None:
        action_type = requested_action.get("type")
        if action_type not in {"move", "scan"}:
            return None
        if validator_decision == "reject" or applied_action is None:
            return "blocked"

        movement_distance = self._distance(start_position, end_position)
        if movement_distance <= 1e-6:
            return "blocked"
        if validator_decision == "clip":
            return "low_progress"
        if movement_distance < _LOW_PROGRESS_DISTANCE:
            return "low_progress"
        return "moved"

    def _update_low_progress_history(self, low_progress: bool) -> None:
        self.state.recent_low_progress_history.append(low_progress)
        self.state.recent_low_progress_history = self.state.recent_low_progress_history[
            -_LOW_PROGRESS_WINDOW:
        ]
        self.state.recent_low_progress_moves = sum(
            1 for value in self.state.recent_low_progress_history if value
        )

    def _detect_oscillation(self) -> bool:
        move_entries = [
            entry
            for entry in self.state.recent_trajectory
            if isinstance(entry.get("movement_status"), str)
        ][-_OSCILLATION_WINDOW:]
        if len(move_entries) < _OSCILLATION_WINDOW:
            return False

        start = self._entry_point(move_entries[0], "start_position")
        end = self._entry_point(move_entries[-1], "end_position")
        if start is None or end is None:
            return False

        net_displacement = self._distance(start, end)
        path_distance = 0.0
        for entry in move_entries:
            entry_start = self._entry_point(entry, "start_position")
            entry_end = self._entry_point(entry, "end_position")
            if entry_start is None or entry_end is None:
                return False
            path_distance += self._distance(entry_start, entry_end)

        if (
            path_distance >= CONFIG.scan_step * 2.0
            and net_displacement <= CONFIG.scan_step * 0.75
        ):
            return True

        directions: list[str] = []
        for entry in move_entries:
            direction = self._movement_direction(entry)
            if direction is not None:
                directions.append(direction)
        return (
            len(directions) >= 4
            and directions[-1] == _OPPOSITE_DIRECTIONS.get(directions[-2])
        )

    def _movement_direction(self, entry: Mapping[str, object]) -> str | None:
        requested_action = entry.get("requested_action")
        if not isinstance(requested_action, dict):
            return None
        direction = requested_action.get("direction")
        if isinstance(direction, str):
            return direction

        start = self._entry_point(entry, "start_position")
        end = self._entry_point(entry, "end_position")
        if start is None or end is None:
            return None
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        if abs(dx) <= 1e-6 and abs(dy) <= 1e-6:
            return None
        if abs(dx) >= abs(dy):
            return "right" if dx > 0.0 else "left"
        return "up" if dy > 0.0 else "down"

    def _entry_point(
        self,
        entry: Mapping[str, object],
        key: str,
    ) -> Point2D | None:
        value = entry.get(key)
        if not isinstance(value, tuple | list) or len(value) != 2:
            return None
        x, y = value
        if not isinstance(x, int | float) or not isinstance(y, int | float):
            return None
        return (float(x), float(y))

    def _distance(self, left: Point2D, right: Point2D) -> float:
        return hypot(left[0] - right[0], left[1] - right[1])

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
        if not isinstance(value, int | float):
            raise ValueError(f"Expected '{key}' to be numeric.")
        return float(value)

    def _require_point(self, data: Mapping[str, object], key: str) -> Point2D:
        """Read a required 2D point field from a mapping"""
        value = data.get(key)
        if not isinstance(value, tuple | list) or len(value) != 2:
            raise ValueError(f"Expected '{key}' to be a 2D point.")

        x, y = value
        if not isinstance(x, int | float) or not isinstance(y, int | float):
            raise ValueError(f"Expected '{key}' to contain numeric coordinates.")

        return (float(x), float(y))
