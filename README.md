# Embodied LLM Harness Notes

This project is exploring how much environment state an LLM planner should receive
when controlling a simple embodied robot arm. The core tension is that the agent needs
enough memory to understand where it is and what it has already explored, but it should
not be handed the full hidden environment or a hardcoded search policy.

## Search And State Representation Progression

### 1. Minimal State

The first version gave the agent only immediate observations and recent feedback. It
could eventually find the object and green drop zone, but search was very inefficient.
The agent repeatedly backtracked because it did not have a durable representation of
where it had already been or which movements had failed.

This exposed the first problem: without spatial memory, the model treats each step too
locally and has no stable sense of exploration progress.

### 2. Coverage And Search Grid Context

The next version added context about explored and unexplored areas, including a search
grid and coverage information. This greatly improved convergence and reduced bad move
attempts because the agent could reason about already searched regions.

The downside is that this starts to look like an engineered map heuristic. If the agent
is told which grid areas are unsearched, or which frontier direction has the highest
estimated new coverage, then part of the search policy is no longer being inferred by
the model. The environment is quietly steering the search.

### 3. Frontier Direction Scoring

Frontier-style information helped the agent avoid wasting steps, but it created a
representation problem. Scored frontier directions are useful, but they are also close
to saying "go this way next." That makes the planner more reliable, but less general
and less honest as an embodied reasoning experiment.

The goal is not to expose hidden object or zone locations, and not to give the agent a
full ground-truth map. The goal is to expose only what the robot could know from its own
sensor history and action outcomes.

### 4. Local Direction Memory

The current direction is to remember attempted actions from local regions: from this
area, the robot tried up, left, right, etc.; some directions moved successfully, some
were clipped or blocked, and some remain untried.

This is better than scored frontiers because it describes experience rather than
ranking actions. However, a fixed grid still bakes in a particular representation of
space. If the search strategy later becomes circular, spiral-like, or irregular, a grid
can become the wrong abstraction.

## Current Design Goal

The desired representation is universal across search spaces:

- The agent should not be told the full environment layout.
- Unknown space should remain unknown until sensed or probed.
- The memory should be built only from visited positions, sensor detections, and action
  outcomes.
- The representation should help the model understand the shape of its own exploration
  without prescribing the next action.

## Proposed Direction: Experience Graph Memory

The proposed solution is to move from grid/frontier memory toward an experience graph.
Instead of saying "you are in grid cell [2, 3]," the agent would remember places it has
actually visited and the action outcomes from those places.

Each remembered place could store:

- its approximate position,
- what was sensed there,
- which actions or directions were tried,
- whether each action moved to another remembered place,
- whether it made little progress,
- whether it was blocked or clipped,
- nearby remembered places that can be returned to.

When stuck, the agent can reason:

- if the current place has untried exits, try one;
- if all exits here are exhausted, return toward a remembered place with untried exits;
- if no remembered place has untried exits, cautiously expand away from the recent path.

This avoids revealing hidden map information while giving the model a clearer picture
of its own exploration history. It also avoids assuming that the world or the search
policy is grid-shaped, making the approach more transferable to arbitrary search spaces.

## Task Flow Adjustment

Originally, the agent had to find both the object and the green drop zone before acting.
In practice, when it found the object first, it often tried to pick it up immediately.
That behavior is logically efficient, so the task flow was adapted: the robot can pick
up the object first, then continue searching for the green drop zone while transporting
it.

## Problem with this idea
The previous method had one fundamental failure that everything else stems from.
The robot got trapped at the top boundary and never recovered.
It started at approximately y=0.47, moved upward in the first few steps, hit the top wall around step 3, and then spent the remaining 80+ steps running left and right along the ceiling. The lower 80% of the workspace was never visited.
Why it got trapped
The graph kept reporting local_frontier_available because the diagonal exits at boundary nodes — up_left, up_right, down_left, down_right — were never being marked as resolved. When the robot tried a diagonal move at the boundary, the move got clipped to a tiny lateral displacement. That displacement was small enough to merge back into the same node or create one immediately adjacent. The diagonal exit that caused the clip remained recorded as untried rather than blocked or low_progress. So the next step the model saw the same untried diagonal exits and tried again. This looped indefinitely.
Why the digest gave no signal to escape
The situation summary described the explored region as spreading in both horizontal and vertical directions, which was technically true but deeply misleading. The vertical spread was only about 0.13 units near the top wall. Nothing in the digest told the model that the vast majority of the workspace below it had never been visited. The model had no reason to move away from the boundary because the digest made the local area look like it still had useful frontiers to explore.
The two concrete bugs underneath this
First, clipped moves were not correctly updating exit outcomes. A clipped diagonal at a boundary should immediately mark that exit as low_progress or blocked. It was being left as untried.
Second, node creation was anchored to the end effector position with a merge radius smaller than the scan step, meaning nodes were being created too frequently and too close together. With a sensor radius of 0.18 and a merge radius of 0.05, the graph accumulated many redundant nodes in a tiny strip along the top boundary, making the explored region look denser and more progressed than it actually was.
The deeper architectural problem
The topological graph is good at remembering local action outcomes but blind to global spatial coverage. It can tell the model which exits it tried from a specific node but cannot tell the model that it has only covered a narrow strip near one wall while the rest of the space is completely unknown. The model needs both — local action memory and a global sense of where unexplored space likely is relative to its current position. The previous implementation had the first and almost none of the second.

## NEw method: 

The new method in one statement
Replace the pure topological graph with a two-layer system. The graph stays for local action memory. A separate coverage layer built from dead reckoning positions and sensor circles handles global spatial awareness. The model receives a digest from both layers combined. The prompt is split by exploration status so the model only reads instructions relevant to its current situation.

Layer one — local action memory (kept from before, fixed)
The experience graph stays but with two corrections.
Node creation threshold changes from scan_step * 0.5 to sensor_radius * 0.5. With sensor_radius 0.18 that means a new node only forms when the robot has moved roughly 0.09 units — not every 0.04 units as before. Nodes now represent meaningfully distinct sensed positions rather than nearly identical overlapping ones. The merge radius increases to match, roughly 0.15, so nearby revisits correctly collapse into the same node rather than spawning adjacent duplicates.
Clipped move exit resolution is fixed. If a move in direction D is clipped and the resulting displacement in the intended axis is below a small threshold — say 20% of the requested magnitude in that axis — the exit D is immediately marked low_progress at the source node. It is not left untried. This breaks the boundary loop directly. The model will no longer see untried diagonal exits at a wall node because they will have been resolved on the first clip.
These two fixes alone would have prevented the boundary trap in the previous run.

Layer two — coverage and boundary inference (new)
This is the global awareness the previous method was missing. It is built entirely from legitimate robot experience.
Every time the robot reaches a position via accepted movement, the harness records that position as a sensed circle center with radius equal to the hardware sensor_radius. This is valid — sensor_radius is a robot hardware constant, not environment knowledge.
From the accumulated list of sensed circle centers the harness computes two things:
The approximate centroid of the explored cluster in dead reckoning coordinates. This is just the mean of all visited positions relative to start. No environment knowledge needed.
The direction from the current position toward the least covered region. This is computed by looking at which compass directions from the current position have the fewest sensed circle centers within a reasonable distance. The harness checks roughly how far the robot has traveled in each direction from start and which directions are sparse. This is dead reckoning arithmetic, not map lookup.
Boundary inference comes from accumulated blocked and clipped outcomes across all nodes. If multiple nodes across multiple steps have blocked or clipped outcomes in the same direction, the harness records a soft boundary inference in that direction. Something like — upward movement has been blocked or clipped from 8 different positions, boundary likely exists above current cluster. This is built entirely from action outcomes, completely honest.
The digest then includes a coverage summary section that was absent before. It says something like — explored cluster spans approximately 0.4 units horizontally and 0.15 units vertically from start. Boundary evidence suggests walls above and to the right. Least visited direction from current position is downward and to the left. This gives the model the global pull it was missing.

The prompt split
The previous prompt gave the model all four status descriptions at once and expected it to self-select the relevant one. That was wasteful and unreliable. The new approach selects the prompt template before the LLM call based on the exploration status the harness already computed.
Four templates sharing a common header.
The common header contains the mission, the action space, the safety rules, the exit outcome interpretation, and the coverage summary from layer two. It appears in every template. It is the context that is always relevant regardless of status.
Then each template adds only the instructions for its specific situation.
local_frontier_available template
You have untried exits at your current position. Choose one from current_node.untried_exits. Prefer directions that move away from the inferred boundary directions listed in the coverage summary. Use moves within max_move_delta. Do not immediately reverse your last move.
backtrack_to_frontier template
You have exhausted exits at your current position. The nearest known frontier is listed in frontier_nodes. Move toward it using the direction and approximate step count provided. You are allowed to cross previously visited space. Use the least visited direction from the coverage summary if no frontier is nearby.
geometric_gap_implied template
A diagonal move has left an unresolved neighboring region. Probe cautiously in the direction of the implied gap using small moves. Do not assume the gap is open or blocked. If the gap direction conflicts with an inferred boundary, treat the boundary as soft evidence and probe carefully rather than avoiding entirely.
genuinely_exhausted template
No known frontiers remain. Use the coverage summary to identify the least visited direction from your current position. Move cautiously in that direction to probe for new space. Do not retrace recent steps.
The genuinely_exhausted template is where the coverage layer does its most important work. In the old system this state had no useful guidance because there was no global spatial signal. Now the model gets a concrete direction to probe derived from the coverage centroid and boundary inference.

How this fixes the boundary trap specifically
With the old method the robot hit the top wall at step 3, diagonals stayed untried, the digest kept saying local_frontier_available, and the model kept trying diagonals that got clipped. It never received a signal to move downward.
With the new method three things change at the boundary:
The first clipped diagonal marks that exit low_progress immediately. After a few steps all diagonal exits at the boundary node are resolved. The status transitions away from local_frontier_available.
The coverage layer detects that upward movement has been clipped repeatedly and records a soft boundary inference above. This appears in the coverage summary of every subsequent prompt.
Whichever status fires next — backtrack_to_frontier or genuinely_exhausted — the template for that status includes the coverage summary pointing the model toward the least visited direction, which is downward and into the unexplored interior.
The model now has a reason to move away from the boundary. Not because it was told the workspace exists below, but because its own action history told it there is a wall above and its own dead reckoning told it the explored cluster is thin and concentrated near the top.

The knowledge incorporation improvement
You asked about this separately and it connects directly to the coverage layer. The previous system incorporated knowledge only locally — what happened at this node, what is untried here. The new system incorporates knowledge at two scales.
Local scale — same as before, action outcomes at each node.
Global scale — the coverage layer synthesizes all action outcomes and all visited positions into a spatial summary that updates every step. This synthesis happens in code, not in the model. The model receives the output of that synthesis as a compact coverage summary in the shared prompt header. It is always current, always honest, and always fits in a few sentences regardless of episode length.
This is the knowledge incorporation upgrade. The model is no longer reasoning from a snapshot of local experience. It is reasoning from a procedurally maintained spatial understanding of everything the robot has done, expressed in terms the model can act on.