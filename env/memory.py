from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt

from config import CONFIG

Point2D = tuple[float, float]
CoverageMask = list[list[bool]]

_DIAGONAL_COMPONENT = sqrt(0.5)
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


@dataclass(frozen=True)
class EntityEstimate:
    """Store a remembered entity location and confidence."""

    position: Point2D
    confidence: float


@dataclass
class MemoryState:
    """Store mutable within-episode memory."""

    known_green_zone: EntityEstimate | None = None
    known_object: EntityEstimate | None = None
    scan_points: list[Point2D] = field(default_factory=list)
    coverage_mask: CoverageMask = field(default_factory=list)
    recent_action_history: list[dict[str, object]] = field(default_factory=list)
    recent_trajectory: list[dict[str, object]] = field(default_factory=list)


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
                self.state.known_green_zone = self._choose_better_estimate(
                    self.state.known_green_zone,
                    estimate,
                )
            elif entity_type == "object":
                self.state.known_object = self._choose_better_estimate(
                    self.state.known_object,
                    estimate,
                )

    def mark_position_explored(self, position: Point2D) -> None:
        """Record a sensed position and add its sensor disk to coverage."""
        point = self._coerce_point(position)
        self.state.scan_points.append(point)
        self._mark_sensor_disk(point)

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

    def to_observation_dict(self) -> dict[str, object]:
        """Build the memory snapshot exposed in the observation."""
        scan_points = list(self.state.scan_points)

        return {
            "known_green_zone": self._estimate_to_dict(self.state.known_green_zone),
            "known_object": self._estimate_to_dict(self.state.known_object),
            "coverage": {
                "searched_area_fraction": self.get_searched_area_fraction(),
                "observed_points_count": len(scan_points),
                "recent_observation_points": scan_points[-CONFIG.recent_action_history_size :],
                "frontier_directions": self.get_frontier_directions(),
            },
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

    def get_frontier_directions(self) -> list[dict[str, object]]:
        """Estimate which scan directions would add the most new sensor coverage."""
        if not self.state.scan_points:
            return []

        current_position = self.state.scan_points[-1]
        frontier_directions = [
            self._estimate_frontier_direction(direction, unit_delta, current_position)
            for direction, unit_delta in _FRONTIER_DIRECTIONS
        ]
        return sorted(frontier_directions, key=self._frontier_sort_key)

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
