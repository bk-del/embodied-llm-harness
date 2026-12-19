"""Seeded headless runs. Emit one JSON record per episode."""

import argparse
import json
import os

from dotenv import load_dotenv

from agent.llm_agent import DEFAULT_MODEL
from config import CONFIG
from main import run_agent
from strategies.navigation import STRATEGIES


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategies", choices=STRATEGIES, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--max-calls", type=int, default=CONFIG.step_budget)
    args = parser.parse_args()
    if args.max_calls < 1:
        parser.error("max-calls must be positive")
    for seed in args.seeds:
        for strategy in args.strategies:
            result = run_agent(
                seed, strategy, headless=True, model=args.model, max_calls=args.max_calls
            )
            print(
                json.dumps(
                    dict(
                        result,
                        model=args.model,
                        max_calls=args.max_calls,
                        step_budget=CONFIG.step_budget,
                    )
                ),
                flush=True,
            )
            if result["status"] == "agent_error":
                raise SystemExit("Model failure. Check local tracking logs.")


if __name__ == "__main__":
    main()
