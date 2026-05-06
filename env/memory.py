from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from config import CONFIG

Point2D = tuple[float, float]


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
    explored_sectors: set[str] = field(default_factory=set)
    unexplored_sectors: dict[str, Point2D] = field(default_factory=dict)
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
        """Mark the sector containing a position as explored."""
        sector_id = self._get_sector_id(position)
        self.state.explored_sectors.add(sector_id)
        self.state.unexplored_sectors.pop(sector_id, None)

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
                "start_sector": self._get_sector_id(start_position),
                "end_sector": self._get_sector_id(end_position),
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
        unexplored_sectors = [
            {
                "sector_id": sector_id,
                "center": center,
            }
            for sector_id, center in self.state.unexplored_sectors.items()
        ]

        search_hint = unexplored_sectors[0] if unexplored_sectors else None

        return {
            "known_green_zone": self._estimate_to_dict(self.state.known_green_zone),
            "known_object": self._estimate_to_dict(self.state.known_object),
            "explored_sectors": sorted(self.state.explored_sectors),
            "unexplored_sectors": unexplored_sectors,
            "search_hint": search_hint,
            "recent_action_history": list(self.state.recent_action_history),
            "recent_trajectory": list(self.state.recent_trajectory),
        }

    def _build_initial_state(self) -> MemoryState:
        """Build the initial memory state for a new episode."""
        unexplored_sectors: dict[str, Point2D] = {}

        for row in range(CONFIG.search_grid_rows):
            for col in range(CONFIG.search_grid_cols):
                sector_id = self._format_sector_id(row, col)
                unexplored_sectors[sector_id] = self._get_sector_center(row, col)

        return MemoryState(unexplored_sectors=unexplored_sectors)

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

    def _get_sector_id(self, position: Point2D) -> str:
        """Map a workspace position to a grid-sector identifier."""
        x, y = position

        cell_width = CONFIG.workspace_width / CONFIG.search_grid_cols
        cell_height = CONFIG.workspace_height / CONFIG.search_grid_rows

        col = min(int(x / cell_width), CONFIG.search_grid_cols - 1)
        row = min(int(y / cell_height), CONFIG.search_grid_rows - 1)

        return self._format_sector_id(row, col)

    def _get_sector_center(self, row: int, col: int) -> Point2D:
        """Return the center point of a grid sector."""
        cell_width = CONFIG.workspace_width / CONFIG.search_grid_cols
        cell_height = CONFIG.workspace_height / CONFIG.search_grid_rows

        center_x = (col + 0.5) * cell_width
        center_y = (row + 0.5) * cell_height
        return (center_x, center_y)

    def _format_sector_id(self, row: int, col: int) -> str:
        """Format a stable sector identifier."""
        return f"r{row}_c{col}"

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
