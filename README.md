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

