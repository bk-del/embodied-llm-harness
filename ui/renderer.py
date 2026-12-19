from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, sin
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Wedge

from config import CONFIG
from env.kinematics import forward_kinematics
from env.memory import EpisodeMemory
from env.world import World


@dataclass
class WorldRenderer:
    enabled: bool = True

    def __post_init__(self) -> None:
        self._initialized = False
        self.fig: Any = None
        self.ax: Any = None

    def _ensure_figure(self) -> None:
        if self._initialized or not self.enabled:
            return

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self._initialized = True

    def render(self, world: World, memory: EpisodeMemory | None = None) -> None:
        if not self.enabled:
            return

        self._ensure_figure()
        assert self.ax is not None
        assert self.fig is not None

        self.ax.clear()

        # Workspace boundary
        self.ax.add_patch(
            Rectangle(
                (0.0, 0.0),
                CONFIG.workspace_width,
                CONFIG.workspace_height,
                fill=False,
                linewidth=2.0,
            )
        )

        # Robot arm
        joint_angles = world.robot.get_joint_angles()
        fk_result = forward_kinematics(joint_angles)
        joint_positions = fk_result.joint_positions
        end_effector = fk_result.end_effector_position
        end_effector_angle = fk_result.end_effector_angle
        wrist_position = joint_positions[-1]

        xs = [p[0] for p in joint_positions]
        ys = [p[1] for p in joint_positions]

        self.ax.plot(xs, ys, marker="o", linewidth=3)
        self.ax.scatter([end_effector[0]], [end_effector[1]], s=80)
        self._draw_gripper(wrist_position, end_effector_angle, world.robot.state.gripper_open)

        # Base highlight
        self.ax.scatter([CONFIG.base_x], [CONFIG.base_y], s=120)

        # Green zone
        green_zone = world.state.green_zone
        self.ax.add_patch(
            Circle(
                green_zone.center,
                green_zone.radius,
                fill=False,
                linewidth=2.5,
            )
        )
        self.ax.text(
            green_zone.center[0],
            green_zone.center[1] + 0.03,
            "Green Zone",
            ha="center",
            va="bottom",
            fontsize=9,
        )

        # Object
        object_position = world.state.object_position
        self.ax.add_patch(Circle(object_position, 0.015, fill=True))
        self.ax.text(
            object_position[0],
            object_position[1] + 0.03,
            "Object",
            ha="center",
            va="bottom",
            fontsize=9,
        )

        # Memory overlay, optional
        if memory is not None:
            memory_state = memory.state
            self._draw_search_radius_bubbles(memory)
            self._draw_polar_search_memory(memory)

            if memory_state.known_object is not None:
                ko = memory_state.known_object.position
                self.ax.scatter([ko[0]], [ko[1]], s=50, marker="x")
                self.ax.text(
                    ko[0],
                    ko[1] - 0.03,
                    f"Known Obj @{memory_state.known_object.confidence:.2f}",
                    ha="center",
                    va="top",
                    fontsize=8,
                )

            if memory_state.known_green_zone is not None:
                kg = memory_state.known_green_zone.position
                self.ax.scatter([kg[0]], [kg[1]], s=50, marker="x")
                self.ax.text(
                    kg[0],
                    kg[1] - 0.03,
                    f"Known Green @{memory_state.known_green_zone.confidence:.2f}",
                    ha="center",
                    va="top",
                    fontsize=8,
                )

        # Status text
        step = world.state.step_count
        remaining = CONFIG.step_budget - step
        stage = world.state.stage
        gripper_open = world.robot.state.gripper_open
        holding_object = world.robot.state.holding_object

        title = (
            f"Step: {step} | Remaining: {remaining} | Stage: {stage}\n"
            f"End effector: ({end_effector[0]:.3f}, {end_effector[1]:.3f}) | "
            f"Gripper open: {gripper_open} | Holding: {holding_object}"
        )
        self.ax.set_title(title)

        self.ax.set_xlim(-0.05, CONFIG.workspace_width + 0.05)
        self.ax.set_ylim(-0.05, CONFIG.workspace_height + 0.05)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(CONFIG.render_pause_seconds)

    def _draw_search_radius_bubbles(self, memory: EpisodeMemory) -> None:
        """Draw accumulated sensor-radius footprints for human debugging."""
        assert self.ax is not None

        explored_positions = memory.get_explored_positions()
        if not explored_positions:
            return

        for index, position in enumerate(explored_positions):
            alpha = 0.07 if index < len(explored_positions) - 1 else 0.16
            self.ax.add_patch(
                Circle(
                    position,
                    CONFIG.sensor_radius,
                    facecolor="#3b82f6",
                    edgecolor="#1d4ed8",
                    linewidth=0.8,
                    alpha=alpha,
                    zorder=0,
                )
            )

        latest_position = explored_positions[-1]
        self.ax.scatter(
            [latest_position[0]],
            [latest_position[1]],
            s=24,
            color="#1d4ed8",
            zorder=3,
        )

    def _draw_polar_search_memory(self, memory: EpisodeMemory) -> None:
        """Draw waypoint-centered polar occupancy without filling unknown interiors."""
        assert self.ax is not None

        waypoint = memory.state.waypoint
        if waypoint is None:
            return

        self.ax.scatter(
            [waypoint[0]],
            [waypoint[1]],
            s=130,
            marker="*",
            color="#7a3db8",
            label="Waypoint",
            zorder=5,
        )
        self.ax.text(
            waypoint[0],
            waypoint[1] - 0.035,
            "Waypoint",
            ha="center",
            va="top",
            fontsize=8,
            color="#7a3db8",
        )

        cells = memory.get_polar_occupancy_cells()
        for cell in cells:
            coverage = cell.get("coverage")
            wall_contact = cell.get("wall_contact") is True
            if coverage == "explored":
                facecolor = "#2563eb"
                alpha = 0.15
            elif coverage == "partially_explored":
                facecolor = "#60a5fa"
                alpha = 0.08
            else:
                facecolor = "none"
                alpha = 0.0

            radius_outer = _require_float(cell, "radius_outer")
            radius_inner = _require_float(cell, "radius_inner")
            angle_start = _require_float(cell, "angle_start_deg")
            angle_end = _require_float(cell, "angle_end_deg")
            edgecolor = "#dc2626" if wall_contact else "#64748b"
            linewidth = 0.8 if wall_contact else 0.35
            hatch = "///" if wall_contact else None
            self.ax.add_patch(
                Wedge(
                    waypoint,
                    radius_outer,
                    angle_start,
                    angle_end,
                    width=radius_outer - radius_inner,
                    facecolor=facecolor,
                    edgecolor=edgecolor,
                    linewidth=linewidth,
                    alpha=alpha if facecolor != "none" else 0.28,
                    hatch=hatch,
                    zorder=1,
                )
            )

        for contact in memory.get_learned_wall_contacts():
            self.ax.scatter(
                [contact[0]],
                [contact[1]],
                s=80,
                marker="X",
                color="#dc2626",
                edgecolor="#7f1d1d",
                linewidth=0.8,
                zorder=6,
            )
            self.ax.text(
                contact[0],
                contact[1] + 0.025,
                "Wall",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#dc2626",
                zorder=6,
            )

    def _draw_gripper(
        self,
        wrist_position: tuple[float, float],
        wrist_angle: float,
        gripper_open: bool,
    ) -> None:
        """Draw a simple two-finger gripper aligned to the wrist orientation."""
        assert self.ax is not None

        forward = (cos(wrist_angle), sin(wrist_angle))
        lateral = (-sin(wrist_angle), cos(wrist_angle))
        half_width = (
            CONFIG.gripper_open_width
            if gripper_open
            else CONFIG.gripper_closed_width
        ) / 2.0

        palm_center = wrist_position
        finger_starts = [
            (
                palm_center[0] + lateral[0] * half_width,
                palm_center[1] + lateral[1] * half_width,
            ),
            (
                palm_center[0] - lateral[0] * half_width,
                palm_center[1] - lateral[1] * half_width,
            ),
        ]

        self.ax.plot(
            [finger_starts[0][0], finger_starts[1][0]],
            [finger_starts[0][1], finger_starts[1][1]],
            linewidth=2.0,
            color="black",
        )

        for finger_start in finger_starts:
            finger_end = (
                finger_start[0] + forward[0] * CONFIG.gripper_finger_length,
                finger_start[1] + forward[1] * CONFIG.gripper_finger_length,
            )
            self.ax.plot(
                [finger_start[0], finger_end[0]],
                [finger_start[1], finger_end[1]],
                linewidth=2.0,
                color="black",
            )

    def close(self) -> None:
        if self._initialized and self.fig is not None:
            plt.close(self.fig)
        self._initialized = False
        self.fig = None
        self.ax = None


def _require_float(data: Mapping[str, object], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected polar cell {key!r} to be numeric.")
    return float(value)
