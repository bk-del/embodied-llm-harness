from __future__ import annotations

from pathlib import Path

import tracking
from tracking import log_graph_digest, log_prompt_response, tracked_terminal_output


def test_tracking_files_are_written_under_terminal_context(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(tracking, "TRACKING_DIR", tmp_path)
    monkeypatch.setattr(tracking, "PROMPTS_LOG", tmp_path / "prompts.txt")
    monkeypatch.setattr(tracking, "TERMINAL_LOG", tmp_path / "terminal_output.txt")
    monkeypatch.setattr(
        tracking,
        "GRAPH_DIGEST_LOG",
        tmp_path / "experience_graph_digest.txt",
    )

    with tracked_terminal_output():
        print("terminal line")
        log_prompt_response(prompt="prompt text", response="response text")
        log_graph_digest(
            graph={"nodes": [{"id": 0}], "edges": []},
            digest={"exploration_status": "local_frontier_available"},
        )

    assert "terminal line" in (tmp_path / "terminal_output.txt").read_text()
    prompt_log = (tmp_path / "prompts.txt").read_text()
    assert "prompt text" in prompt_log
    assert "RESPONSE:\nresponse text" in prompt_log
    graph_log = (tmp_path / "experience_graph_digest.txt").read_text()
    assert '"nodes"' in graph_log
    assert "local_frontier_available" in graph_log
