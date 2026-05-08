from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import atan2, cos, degrees, radians, sin

from config import CONFIG
from env.kinematics import distance

Point2D = tuple[float, float]

SCAN_DIRECTIONS: tuple[str, ...] = (
    "up",
    "down",
    "left",
    "right",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
)

_POSITION_EPSILON = 1e-6
_POLAR_STATE_EXPLORED = "explored"
_POLAR_STATE_PARTIAL = "partially_explored"
_POLAR_STATE_UNKNOWN = "unknown"
_WALL_TYPE_NONE = "none"
_WALL_TYPE_WORKSPACE = "workspace_boundary"


@dataclass(frozen=True)
class EntityEstimate:
    """Store a remembered entity location and confidence in simulator coordinates."""

    position: Point2D
    confidence: float


@dataclass
class MemoryState:
    """Store mutable within-episode memory."""

    waypoint: Point2D | None = None
    known_green_zone: EntityEstimate | None = None
    known_object: EntityEstimate | None = None
    explored_positions: list[Point2D] = field(default_factory=list)
    learned_wall_contacts: list[Point2D] = field(default_factory=list)


class EpisodeMemory:
    """Track waypoint-relative within-episode memory for the agent."""

    def __init__(self) -> None:
        """Initialize empty episode memory."""
        self.state = self._build_initial_state()

    def reset(self) -> None:
        """Clear all stored memory for a new episode."""
        self.state = self._build_initial_state()

    def ensure_waypoint(self, position: Point2D) -> Point2D:
        """Set the fixed episode waypoint from the first observed end-effector position."""
        point = self._coerce_point(position)
        if self.state.waypoint is None:
            self.state.waypoint = point
        assert self.state.waypoint is not None
        return self.state.waypoint

    def update_from_detections(
        self, detections: Sequence[Mapping[str, object]]
    ) -> None:
        """Update remembered entities using latest internally sensed detections."""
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

    def mark_position_explored(self, position: Point2D) -> bool:
        """Record an actually sensed sensor footprint center.

        The internal explored coverage is the union of sensor-radius disks centered at
        these positions. The waypoint and stored points remain in simulator coordinates
        internally; the LLM-facing snapshot is derived from this coverage and converted
        to waypoint-relative polar occupancy.
        """
        point = self._coerce_point(position)
        self.ensure_waypoint(point)
        if (
            not self.state.explored_positions
            or distance(self.state.explored_positions[-1], point) > _POSITION_EPSILON
        ):
            self.state.explored_positions.append(point)
            return True

        return False

    def mark_wall_contact(self, position: Point2D) -> bool:
        """Record a workspace wall contact point earned through clipped execution."""
        point = self._coerce_point(position)
        self.ensure_waypoint(point)
        for contact in self.state.learned_wall_contacts:
            if distance(contact, point) <= _POSITION_EPSILON:
                return False
        self.state.learned_wall_contacts.append(point)
        return True

    def to_observation_dict(self, current_position: Point2D) -> dict[str, object]:
        """Build the waypoint-relative memory snapshot exposed to the LLM."""
        current_point = self._coerce_point(current_position)
        waypoint = self.ensure_waypoint(current_point)

        return {
            "waypoint_reference": "episode_start_waypoint",
            "current_position": self._relative_point_dict(current_point, waypoint),
            "current_radial_distance": self._rounded_distance(
                distance(current_point, waypoint)
            ),
            "current_bearing_deg": self._bearing_deg_or_none(current_point, waypoint),
            "known_entities": {
                "object": self._entity_to_observation(
                    self.state.known_object,
                    waypoint,
                    current_point,
                ),
                "green_zone": self._entity_to_observation(
                    self.state.known_green_zone,
                    waypoint,
                    current_point,
                ),
            },
            "search_memory": self._build_polar_occupancy_observation(
                waypoint=waypoint,
            ),
        }

    def get_explored_positions(self) -> list[Point2D]:
        """Return sensed end-effector positions for human-facing rendering."""
        return list(self.state.explored_positions)

    def _build_initial_state(self) -> MemoryState:
        """Build the initial memory state for a new episode."""
        return MemoryState()

    def _choose_better_estimate(
        self,
        current: EntityEstimate | None,
        candidate: EntityEstimate,
    ) -> EntityEstimate:
        """Keep the higher-confidence entity estimate."""
        if current is None or candidate.confidence >= current.confidence:
            return candidate
        return current

    def _entity_to_observation(
        self,
        estimate: EntityEstimate | None,
        waypoint: Point2D,
        current_position: Point2D,
    ) -> dict[str, object]:
        """Convert an internally global estimate into LLM-facing relative belief."""
        if estimate is None:
            return {
                "known": False,
                "relative_to_waypoint": None,
                "waypoint_radial_distance": None,
                "waypoint_bearing_deg": None,
                "relative_to_current_pose": None,
                "confidence": None,
            }

        distance_from_current = distance(estimate.position, current_position)
        return {
            "known": True,
            "relative_to_waypoint": self._relative_point_dict(estimate.position, waypoint),
            "waypoint_radial_distance": self._rounded_distance(
                distance(estimate.position, waypoint)
            ),
            "waypoint_bearing_deg": self._bearing_deg_or_none(
                estimate.position,
                waypoint,
            ),
            "relative_to_current_pose": {
                **self._relative_point_dict(estimate.position, current_position),
                "distance": self._rounded_distance(distance_from_current),
                "bearing_deg": self._bearing_deg_or_none(
                    estimate.position,
                    current_position,
                ),
            },
            "confidence": round(estimate.confidence, 3),
        }

    def _build_polar_occupancy_observation(
        self,
        *,
        waypoint: Point2D,
    ) -> dict[str, object]:
        """Encode actual explored coverage as fixed waypoint-centered polar cells.

        Each polar cell is sampled in world space. A cell is marked explored only when
        enough sample points fall inside the union of actual sensor footprints recorded
        in explored_positions; otherwise it stays unknown or partially_explored. This
        intentionally replaces the old radial-max boundary representation, so a farther
        explored sample never fills unknown interior space along the same angle.
        """
        angle_bins = CONFIG.polar_occupancy_angle_bins
        if angle_bins <= 0:
            raise ValueError("polar_occupancy_angle_bins must be positive.")

        radial_edges = tuple(CONFIG.polar_occupancy_radial_band_edges)
        if len(radial_edges) < 2:
            raise ValueError("polar_occupancy_radial_band_edges needs at least 2 values.")
        if any(
            radial_edges[index] >= radial_edges[index + 1]
            for index in range(len(radial_edges) - 1)
        ):
            raise ValueError("polar_occupancy_radial_band_edges must increase.")

        angle_size = 360.0 / angle_bins
        bins: list[dict[str, object]] = []
        for angle_index in range(angle_bins):
            angle_start = angle_index * angle_size
            angle_end = (angle_index + 1) * angle_size
            bands = [
                self._classify_polar_cell(
                    waypoint=waypoint,
                    angle_start_deg=angle_start,
                    angle_end_deg=angle_end,
                    radius_inner=radial_edges[band_index],
                    radius_outer=radial_edges[band_index + 1],
                )
                for band_index in range(len(radial_edges) - 1)
            ]
            bins.append(
                {
                    "angle_start_deg": round(angle_start, 4),
                    "angle_end_deg": round(angle_end, 4),
                    "bands": bands,
                }
            )

        return {
            "reference": "fixed_waypoint",
            "states": [
                _POLAR_STATE_EXPLORED,
                _POLAR_STATE_PARTIAL,
                _POLAR_STATE_UNKNOWN,
            ],
            "wall_types": [
                _WALL_TYPE_NONE,
                _WALL_TYPE_WORKSPACE,
            ],
            "angle_bin_size_deg": round(angle_size, 4),
            "radial_band_edges": [round(edge, 4) for edge in radial_edges],
            "cell_sampling": {
                "radial_samples": CONFIG.polar_occupancy_radial_samples,
                "angular_samples": CONFIG.polar_occupancy_angular_samples,
                "explored_threshold": CONFIG.polar_occupancy_explored_threshold,
                "partial_threshold": CONFIG.polar_occupancy_partial_threshold,
            },
            "bins": bins,
        }

    def get_polar_occupancy_cells(self) -> list[dict[str, object]]:
        """Return global polar cells for human-facing rendering."""
        waypoint = self.state.waypoint
        if waypoint is None:
            return []

        search_memory = self._build_polar_occupancy_observation(
            waypoint=waypoint,
        )
        bins = search_memory["bins"]
        radial_edges = CONFIG.polar_occupancy_radial_band_edges
        if not isinstance(bins, list):
            return []

        cells: list[dict[str, object]] = []
        for bin_entry in bins:
            if not isinstance(bin_entry, dict):
                continue
            bands = bin_entry.get("bands")
            if not isinstance(bands, list):
                continue
            for band_index, band in enumerate(bands):
                if not isinstance(band, dict):
                    continue
                cells.append(
                    {
                        "angle_start_deg": bin_entry["angle_start_deg"],
                        "angle_end_deg": bin_entry["angle_end_deg"],
                        "radius_inner": radial_edges[band_index],
                        "radius_outer": radial_edges[band_index + 1],
                        "coverage": band.get("coverage"),
                        "wall_contact": band.get("wall_contact"),
                        "wall_type": band.get("wall_type"),
                    }
                )
        return cells

    def _classify_polar_cell(
        self,
        *,
        waypoint: Point2D,
        angle_start_deg: float,
        angle_end_deg: float,
        radius_inner: float,
        radius_outer: float,
    ) -> dict[str, object]:
        """Classify one polar cell from sensed coverage and learned wall contacts."""
        covered_samples = 0
        in_workspace_samples = 0
        radial_samples = CONFIG.polar_occupancy_radial_samples
        angular_samples = CONFIG.polar_occupancy_angular_samples
        if radial_samples <= 0 or angular_samples <= 0:
            raise ValueError("polar occupancy sample counts must be positive.")

        for radial_index in range(radial_samples):
            radial_fraction = (radial_index + 0.5) / radial_samples
            radius = radius_inner + (radius_outer - radius_inner) * radial_fraction
            for angle_index in range(angular_samples):
                angle_fraction = (angle_index + 0.5) / angular_samples
                angle_deg = (
                    angle_start_deg
                    + (angle_end_deg - angle_start_deg) * angle_fraction
                )
                sample_point = self._point_from_relative_polar(
                    waypoint,
                    angle_deg,
                    radius,
                )
                if not self._is_inside_workspace(sample_point):
                    continue
                in_workspace_samples += 1
                if self._is_known_from_experience(sample_point):
                    covered_samples += 1

        if in_workspace_samples == 0:
            coverage = _POLAR_STATE_UNKNOWN
        else:
            covered_fraction = covered_samples / in_workspace_samples
            if covered_fraction >= CONFIG.polar_occupancy_explored_threshold:
                coverage = _POLAR_STATE_EXPLORED
            elif covered_fraction >= CONFIG.polar_occupancy_partial_threshold:
                coverage = _POLAR_STATE_PARTIAL
            else:
                coverage = _POLAR_STATE_UNKNOWN

        wall_contact = self._has_learned_wall_contact_in_cell(
            waypoint=waypoint,
            angle_start_deg=angle_start_deg,
            angle_end_deg=angle_end_deg,
            radius_inner=radius_inner,
            radius_outer=radius_outer,
        )
        return {
            "coverage": coverage,
            "wall_contact": wall_contact,
            "wall_type": _WALL_TYPE_WORKSPACE if wall_contact else _WALL_TYPE_NONE,
        }

    def _has_learned_wall_contact_in_cell(
        self,
        *,
        waypoint: Point2D,
        angle_start_deg: float,
        angle_end_deg: float,
        radius_inner: float,
        radius_outer: float,
    ) -> bool:
        for contact in self.state.learned_wall_contacts:
            radius = distance(contact, waypoint)
            if radius < radius_inner or radius > radius_outer:
                continue
            bearing = self._bearing_deg_or_none(contact, waypoint)
            if bearing is None:
                continue
            if angle_start_deg <= bearing < angle_end_deg:
                return True
        return False

    def _is_known_from_experience(self, point: Point2D) -> bool:
        sensor_radius_sq = CONFIG.sensor_radius * CONFIG.sensor_radius
        for explored_position in self.state.explored_positions:
            dx = point[0] - explored_position[0]
            dy = point[1] - explored_position[1]
            if dx * dx + dy * dy <= sensor_radius_sq:
                return True
        return False

    def _is_inside_workspace(self, point: Point2D) -> bool:
        return (
            0.0 <= point[0] <= CONFIG.workspace_width
            and 0.0 <= point[1] <= CONFIG.workspace_height
        )

    def _point_from_relative_polar(
        self,
        waypoint: Point2D,
        angle_deg: float,
        radius: float,
    ) -> Point2D:
        unit = self._unit_for_angle(angle_deg)
        return (waypoint[0] + unit[0] * radius, waypoint[1] + unit[1] * radius)

    def _unit_for_angle(self, angle_deg: float) -> Point2D:
        angle_rad = radians(angle_deg)
        return (cos(angle_rad), sin(angle_rad))

    def _relative_point_dict(self, point: Point2D, waypoint: Point2D) -> dict[str, float]:
        return {
            "dx": round(point[0] - waypoint[0], 4),
            "dy": round(point[1] - waypoint[1], 4),
        }

    def _bearing_deg_or_none(self, point: Point2D, waypoint: Point2D) -> float | None:
        dx = point[0] - waypoint[0]
        dy = point[1] - waypoint[1]
        if dx == 0.0 and dy == 0.0:
            return None
        return round((degrees(atan2(dy, dx)) + 360.0) % 360.0, 2)

    def _rounded_distance(self, value: float) -> float:
        return round(value, 4)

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
