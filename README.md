# embodied-llm-harness

This harness runs a fixed-base 2D robot arm with structured observations and an
LLM planner. The agent must find an object, pick it up, find the green zone, and
place the object inside it.

The agent-facing spatial model is waypoint-relative and current-pose-relative.
At episode start, the initial end-effector position becomes a fixed waypoint.
The LLM receives current position, known targets, recent motion, and a fixed
waypoint-centered polar occupancy map of searched space. Absolute simulator
coordinates remain internal to execution, memory updates, terminal debugging,
and rendering.

Search memory is derived from actual end-effector sensor footprints. Each polar
cell is reported as explored, partially explored, or unknown, so holes and
disconnected searched regions remain visible instead of being filled by an outer
hull.
