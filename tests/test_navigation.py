from collections.abc import Callable
from types import SimpleNamespace

import pytest

from agent import llm_agent
from main import run_agent
from strategies.navigation import STRATEGIES, Navigation

MOVE = '{"thought":"","action":{"type":"move","dx":-0.04,"dy":0.0}}'


Model = Callable[[list[str]], list[str]]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    prompts: list[str] = []

    def install(outputs: list[str]) -> list[str]:
        replies = iter(outputs)

        def respond(**kwargs: str) -> SimpleNamespace:
            prompts.append(kwargs["prompt"])
            return SimpleNamespace(output_text=next(replies))

        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setattr(llm_agent, "OpenAI", lambda **kwargs: None)
        monkeypatch.setattr(llm_agent, "_create_response_with_retries", respond)
        monkeypatch.setattr(llm_agent, "log_prompt", lambda **kwargs: "test")
        monkeypatch.setattr(llm_agent, "log_prompt_output", lambda **kwargs: None)
        return prompts

    return install


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_shared_episode(strategy: str, model: Model) -> None:
    prompts = model([MOVE, MOVE])
    result = run_agent(42, strategy, headless=True, max_calls=2)
    assert result["status"] == "call_limit"
    assert result["calls"] == result["steps"] == 2
    if strategy != "assisted_polar":
        assert all("recommended_actions" not in p and "search_memory" not in p for p in prompts)
    if strategy == "experience_graph":
        assert '"edges":[[[0.0,0.0]' in prompts[1]
    if strategy == "adaptive_grid":
        assert '"grids"' in prompts[1] and "..." in prompts[1]


def test_query_budget_and_no_physical_side_effects(model: Model) -> None:
    prompts = model(['{"tool":"grid"}', '{"tool":"calculate","a":3,"op":"*","b":4}', MOVE])
    result = run_agent(7, "tool_agent", headless=True, max_calls=3)
    assert result["steps"] == 1 and result["errors"] == 0
    assert '"result":12.0' in prompts[-1] and "may instead" not in prompts[-1]


def test_no_fallback_move(model: Model) -> None:
    model(["bad json", MOVE])
    result = run_agent(7, "experience_graph", headless=True, max_calls=2)
    assert result["steps"] == result["errors"] == 1


def test_grid_uses_sensed_points_only() -> None:
    nav = Navigation("adaptive_grid")
    assert nav.grid((0, 0))["0.04"][6] == "?" * 13
    nav.integrate([(1, 1)], [(1.04, 1)], (1, 1))
    assert nav.grid((0, 0))["0.04"][6] == "??.....#...??"
    assert nav.query({"tool": "calculate", "op": "/", "a": 3, "b": 0}) == "Invalid query"
