from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

TRACKING_DIR = Path("tracking")
PROMPTS_LOG = TRACKING_DIR / "prompts.txt"
TERMINAL_LOG = TRACKING_DIR / "terminal_output.txt"
GRAPH_DIGEST_LOG = TRACKING_DIR / "experience_graph_digest.txt"
_tracking_depth = 0


def log_prompt_response(
    *,
    prompt: str,
    response: str | None,
    error: str | None = None,
) -> None:
    """Append one LLM prompt and its response or error."""
    if not is_tracking_enabled():
        return
    parts = [
        _entry_header("LLM PROMPT"),
        prompt,
        "",
        "RESPONSE:",
        response if response is not None else "<no response>",
    ]
    if error is not None:
        parts.extend(("", "ERROR:", error))
    _append_text(PROMPTS_LOG, "\n".join(parts))


def log_graph_digest(
    *,
    graph: Mapping[str, object],
    digest: Mapping[str, object],
) -> None:
    """Append one graph and digest snapshot."""
    if not is_tracking_enabled():
        return
    payload = {
        "graph": graph,
        "digest": digest,
    }
    _append_text(
        GRAPH_DIGEST_LOG,
        "\n".join(
            [
                _entry_header("EXPERIENCE GRAPH AND DIGEST"),
                json.dumps(payload, indent=2, sort_keys=True),
            ]
        ),
    )


@contextmanager
def tracked_terminal_output() -> object:
    """Mirror stdout and stderr to the terminal tracking file."""
    global _tracking_depth
    _ensure_tracking_dir()
    with TERMINAL_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(_entry_header("TERMINAL SESSION") + "\n")
        log_file.flush()
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        _tracking_depth += 1
        sys.stdout = _TeeStream(original_stdout, log_file)
        sys.stderr = _TeeStream(original_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            _tracking_depth -= 1


def is_tracking_enabled() -> bool:
    return _tracking_depth > 0


class _TeeStream:
    """Write text to both an original stream and a log file."""

    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self._stream = stream
        self._log_file = log_file

    def write(self, text: str) -> int:
        written = self._stream.write(text)
        self._log_file.write(text)
        return written

    def flush(self) -> None:
        self._stream.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    @property
    def encoding(self) -> str | None:
        return self._stream.encoding


def _append_text(path: Path, text: str) -> None:
    _ensure_tracking_dir()
    with path.open("a", encoding="utf-8") as file:
        file.write(text)
        file.write("\n\n")


def _entry_header(title: str) -> str:
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    return f"===== {title} | {timestamp} ====="


def _ensure_tracking_dir() -> None:
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
