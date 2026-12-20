# Embodied LLM harness

**Work in progress**

I started this project for a past Humanoid intern challenge. The brief was
open-ended. We could choose any problem we wanted to tackle with an LLM.
The focus was on building the software harness that would guide the model
through it.

I chose to have an LLM control a simulated 2D robot arm. I wanted the arm to
discover its surroundings as it moved, then use what it learned to find an
object, pick it up and place it in a drop zone.

I've kept working on it as a fun side project since the challenge. I've been
trying different ways to show the model where it's been, what it's seen and
which moves worked. The question I keep coming back to is **how much help
can I give a smaller model while still leaving it in charge of where to move
and how far?**

## What the robot does

The arm is fixed at its base. At the start of each run, the model has an empty
map and knows the location of neither the object nor the green drop zone.

As the gripper moves, a short-range sensor reveals nearby objects and workspace
boundaries. The harness records those discoveries and the outcomes of previous
moves. The model uses that information to decide where to explore next and how
far to move the gripper horizontally and vertically (`dx` and `dy`). The map
resets between runs.

## What's still in progress

The arm has completed the task in individual runs. I'm still testing how
reliably smaller models can do it across different layouts.

The default strategy suggests numerical moves toward discovered targets.
The other three leave those numbers to the model and give it different ways
to use memory. All four share scripted task stages, movement limits and
automatic gripper alignment. The current experiments focus on navigation.

## Navigation strategies

| Strategy | Information available for navigation |
| --- | --- |
| `assisted_polar` (default) | A map of searched directions and distances, plus suggested moves toward known targets |
| `experience_graph` | The last 30 moves between positions, including failed attempts |
| `adaptive_grid` | Two maps showing the area around the gripper at different scales |
| `tool_agent` | Up to two requests for a map, movement history or arithmetic before each action |

The graph and grid are reconstructions of earlier experiments. See the
[experiment history](docs/experiments.md) for past results and the
[architecture notes](docs/architecture.md) for details on what the harness controls.

## Run locally

Use Python 3.11+ and uv. Manual mode opens a Matplotlib window and reads
commands from the terminal. Tests and manual mode need no API key.

```sh
uv sync --locked
uv run python -m pytest
uv run python main.py --mode manual --seed 42
```

For agent runs, copy `.env.example` to `.env` if needed and set
`OPENAI_API_KEY` and `OPENAI_MODEL`. These commands make paid API calls.
Omit `--headless` to watch the arm.

```sh
uv run python main.py --mode agent --strategy experience_graph --seed 42 --headless
```

## Compare strategies

Start small. This example allows up to 20 model turns per strategy.
A seed controls placement. Model outputs can still vary across repeats.

```sh
mkdir -p experiments/runs
uv run python -m evaluation.benchmark --strategies assisted_polar experience_graph adaptive_grid tool_agent --seeds 42 --max-calls 20 > experiments/runs/smoke.jsonl
```

For a longer comparison use `--seeds 0 1 2 3 4 5 6 7 8 9 --max-calls 150`.
The simulator also limits physical actions to 150. Each JSON line records
model, strategy, seed, budgets, final status, steps, rejected and clipped
actions, model turns and decision errors. Transport retries are outside the
turn count. A model failure stops the batch after writing the affected row.

Raw prompts, responses and console logs stay under ignored `tracking/`.
Keep credentials and unreviewed traces private.
