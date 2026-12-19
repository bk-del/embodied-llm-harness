# Embodied LLM harness

Can a small language model explore an unfamiliar environment and choose its own
numerical movements? This project tests that question with a fixed-base 2D arm.
The arm must discover an object and a green zone, pick up the object and place
it in the zone. Each episode starts with empty spatial memory.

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

| Strategy | Information available for navigation |
| --- | --- |
| `assisted_polar` (default) | Polar coverage and recommended numerical target moves |
| `experience_graph` | Last 30 directed transitions with requests and outcomes |
| `adaptive_grid` | Two local coverage maps at different resolutions |
| `tool_agent` | Up to two optional graph, grid or arithmetic queries before an action |

The graph and grid are reconstructions. See [historical evidence](docs/experiments.md)
and [how assistance works](docs/architecture.md) before comparing results.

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
