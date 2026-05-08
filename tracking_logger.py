from __future__ import annotations

import io
import json
import sys
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import TextIO

_REPO_ROOT = Path(__file__).resolve().parent
_TRACKING_DIR = _REPO_ROOT / "tracking"
_RUN_ID = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
_WRITE_LOCK = RLock()


class TeeStream(io.TextIOBase):
    """Write terminal output to both the original stream and the tracking log."""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self._primary = primary
        self._log_file = log_file

    def write(self, text: str) -> int:
        self._primary.write(text)
        self._log_file.write(text)
        return len(text)

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return self._primary.isatty()


@contextmanager
def track_terminal_output() -> Iterator[None]:
    """Tee stdout and stderr into tracking/terminal.log for one harness run."""
    tracking_dir = _ensure_tracking_dir()
    terminal_log_path = tracking_dir / "terminal.log"
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with terminal_log_path.open("a", encoding="utf-8") as terminal_log:
        terminal_log.write(f"\n===== run {_RUN_ID} started {_timestamp()} =====\n")
        terminal_log.flush()
        sys.stdout = TeeStream(original_stdout, terminal_log)
        sys.stderr = TeeStream(original_stderr, terminal_log)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            terminal_log.write(f"===== run {_RUN_ID} ended {_timestamp()} =====\n")


def log_prompt(
    *,
    model: str,
    prompt: str,
    observation: Mapping[str, object],
) -> str:
    """Append one built prompt and its source observation to tracking/prompts.jsonl."""
    prompt_id = uuid.uuid4().hex
    _append_jsonl(
        "prompts.jsonl",
        {
            "timestamp": _timestamp(),
            "run_id": _RUN_ID,
            "prompt_id": prompt_id,
            "model": model,
            "observation": observation,
            "prompt": prompt,
        },
    )
    return prompt_id


def log_prompt_output(
    *,
    prompt_id: str,
    model: str,
    raw_response: str | None,
    thought: str | None,
    action: Mapping[str, object] | None,
    error: str | None,
) -> None:
    """Append one model output or prompt failure to tracking/prompt_outputs.jsonl."""
    _append_jsonl(
        "prompt_outputs.jsonl",
        {
            "timestamp": _timestamp(),
            "run_id": _RUN_ID,
            "prompt_id": prompt_id,
            "model": model,
            "status": "error" if error else "ok",
            "raw_response": raw_response,
            "thought": thought,
            "action": dict(action) if action is not None else None,
            "error": error,
        },
    )


def _append_jsonl(file_name: str, payload: Mapping[str, object]) -> None:
    tracking_dir = _ensure_tracking_dir()
    path = tracking_dir / file_name
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as file:
            json.dump(payload, file, sort_keys=True)
            file.write("\n")


def _ensure_tracking_dir() -> Path:
    _TRACKING_DIR.mkdir(exist_ok=True)
    return _TRACKING_DIR


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()
