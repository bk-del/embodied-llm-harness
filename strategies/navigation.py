"""Episode-local navigation memory, without access to the simulator."""

from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass, field
from typing import Any

from config import CONFIG

STRATEGIES = ("assisted_polar", "experience_graph", "adaptive_grid", "tool_agent")
Point = tuple[float, float]
Cell = tuple[int, int]


@dataclass
class Navigation:
    name: str
    previous: Point | None = None
    edges: list[tuple[Point, Point, object, object]] = field(default_factory=list)
    seen: dict[float, set[Cell]] = field(default_factory=lambda: {0.04: set(), 0.12: set()})
    walls: set[Point] = field(default_factory=set)
    samples: int = 0

    def integrate(self, centers: list[Point], contacts: list[Point], origin: Point) -> None:
        """Rasterize only new sensor footprints in the initial waypoint frame."""
        if self.name not in ("adaptive_grid", "tool_agent"):
            return
        for x, y in centers[self.samples :]:
            x, y = x - origin[0], y - origin[1]
            for size, cells in self.seen.items():
                n = math.ceil(CONFIG.sensor_radius / size)
                i, j = round(x / size), round(y / size)
                for a in range(i - n, i + n + 1):
                    for b in range(j - n, j + n + 1):
                        if math.hypot(a * size - x, b * size - y) <= CONFIG.sensor_radius:
                            cells.add((a, b))
        self.samples = len(centers)
        self.walls.update((x - origin[0], y - origin[1]) for x, y in contacts)

    def grid(self, here: Point) -> dict[str, Any]:
        result = {}
        for size, cells in self.seen.items():
            cx, cy = (round(v / size) for v in here)
            walls = {(round(x / size), round(y / size)) for x, y in self.walls}

            def symbol(x: int, y: int, walls: set[Cell] = walls, cells: set[Cell] = cells) -> str:
                if (x, y) in walls:
                    return "#"
                return "." if (x, y) in cells else "?"

            result[str(size)] = [
                "".join(symbol(x, y) for x in range(cx - 6, cx + 7))
                for y in range(cy + 6, cy - 7, -1)
            ]
        return result

    def observe(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self.name == "assisted_polar":
            return obs
        data = {k: v for k, v in obs.items() if k not in ("recommended_actions", "search_memory")}
        pos = data["relative_state"]["current_position"]
        here = (pos["dx"], pos["dy"])
        feedback = data["transition_feedback"]
        if self.previous is not None and self.name in ("experience_graph", "tool_agent"):
            self.edges.append(
                (self.previous, here, feedback["requested_action"], feedback["validator_decision"])
            )
        self.previous = here
        if self.name == "experience_graph":
            data["edges"] = self.edges[-30:]
        if self.name == "adaptive_grid":
            data["grids"] = self.grid(here)
        if self.name == "tool_agent":
            data["queries"] = []
        return data

    def query(self, request: dict[str, Any]) -> object:
        tool = request.get("tool")
        if tool == "grid" and self.previous is not None:
            return self.grid(self.previous)
        if tool == "graph":
            return self.edges[-30:]
        if tool == "calculate":
            try:
                a, b = request["a"], request["b"]
                if type(a) not in (int, float) or type(b) not in (int, float):
                    return "Expected numbers"
                op = {
                    "+": operator.add,
                    "-": operator.sub,
                    "*": operator.mul,
                    "/": operator.truediv,
                }
                value = op[request["op"]](float(a), float(b))
                if math.isfinite(value):
                    return value
            except (ArithmeticError, KeyError, TypeError):
                pass
        return "Invalid query"


def navigation_prompt(obs: dict[str, Any], allow_queries: bool = True) -> str:
    tools = ""
    if allow_queries and "queries" in obs and len(obs["queries"]) < 2:
        tools = (
            'You may instead request data with {"tool":"graph"}, {"tool":"grid"} '
            'or {"tool":"calculate","a":1,"op":"+","b":2} (+ - * /). '
            "At most two queries before each action. "
        )
    return (
        "Explore to find the object and green zone, pick up the object and release inside "
        "the zone. Choose your own numerical moves. Avoid repeating failed attempts. "
        "Positions are relative to the starting waypoint. Edges show recent transitions "
        "[from,to,request,result]. Grids are centered at your nearest cell, keyed by cell "
        "size, +y up and +x right. ? unknown, . sensed center, # wall contact. "
        "Choose an available action. Return JSON only, e.g. "
        '{"thought":"","action":{"type":"move","dx":0.01,"dy":0.02}}. '
        "Gripper actions use type only. " + tools + json.dumps(obs, separators=(",", ":"))
    )
