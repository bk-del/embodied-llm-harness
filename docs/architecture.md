# Who chooses the move?

The agent loop in `main.py` owns simulation, validation and sensing. Executed
movement samples the sensor disk along the path. Entity coordinates are exact
once detected. The starting end-effector pose anchors the coordinate frame.
The simulator keeps absolute positions internally.

Each episode gets a new `Navigation` instance. The grid integrates sampled disks
and wall contacts in waypoint coordinates. Each 13 by 13 window uses fixed
spacing (0.04 or 0.12). A sensed cell center does not guarantee that the arm
can reach it. The experience graph uses an edge list with actual endpoints,
including failed attempts. Only the latest 30 edges reach the model.

The assisted controller retains its existing prompt and fallback behavior.
The other strategies omit numerical recommendations and polar coverage from
the model input. The model supplies dx and dy. Invalid replies consume turns
without moving. The tool agent can inspect the same two memories and perform
binary arithmetic. Queries do not advance physics or uncover hidden geometry.

All strategies share scripted task stages, action masks, readiness signals,
movement clipping and inverse kinematics. Gripper orientation uses simulator
object geometry. These experiments test navigation decisions under assistance
with manipulation. They do not establish full robot autonomy.
