from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from config import CONFIG
from env.kinematics import forward_kinematics


@dataclass
class WorldRenderer:
    enabled: bool = True

    def __post_init__(self) -> None:
        self._initialized = False
        self.fig = None
        self.ax = None

    def _ensure_figure(self) -> None:
        if self._initialized or not self.enabled:
            return

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self._initialized = True

    def render(self, world, memory=None) -> None:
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

        # Optional search grid
        for row in range(1, CONFIG.search_grid_rows):
            y = row * (CONFIG.workspace_height / CONFIG.search_grid_rows)
            self.ax.plot([0.0, CONFIG.workspace_width], [y, y], linestyle=":", linewidth=0.8)

        for col in range(1, CONFIG.search_grid_cols):
            x = col * (CONFIG.workspace_width / CONFIG.search_grid_cols)
            self.ax.plot([x, x], [0.0, CONFIG.workspace_height], linestyle=":", linewidth=0.8)

        # Robot arm
        joint_angles = world.robot.get_joint_angles()
        fk_result = forward_kinematics(joint_angles)
        joint_positions = fk_result.joint_positions
        end_effector = fk_result.end_effector_position

        xs = [p[0] for p in joint_positions]
        ys = [p[1] for p in joint_positions]

        self.ax.plot(xs, ys, marker="o", linewidth=3)
        self.ax.scatter([end_effector[0]], [end_effector[1]], s=80)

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

            explored = memory_state.explored_sectors
            if explored:
                for sector_id in sorted(explored):
                    try:
                        row_str, col_str = sector_id.split("_")
                        row = int(row_str[1:])
                        col = int(col_str[1:])
                        cell_w = CONFIG.workspace_width / CONFIG.search_grid_cols
                        cell_h = CONFIG.workspace_height / CONFIG.search_grid_rows
                        cx = (col + 0.5) * cell_w
                        cy = (row + 0.5) * cell_h
                        self.ax.text(cx, cy, "E", ha="center", va="center", fontsize=8, alpha=0.6)
                    except Exception:
                        pass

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

    def close(self) -> None:
        if self._initialized and self.fig is not None:
            plt.close(self.fig)
        self._initialized = False
        self.fig = None
        self.ax = None
