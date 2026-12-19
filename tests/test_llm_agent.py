from __future__ import annotations

from agent.llm_agent import _format_openai_error, _is_retryable_openai_error


class FakeOpenAIError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: object | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.code = code


def test_empty_body_404_is_retryable() -> None:
    assert _is_retryable_openai_error(
        FakeOpenAIError("Error code: 404", status_code=404, body="")
    )


def test_non_empty_body_404_is_not_retryable() -> None:
    assert not _is_retryable_openai_error(
        FakeOpenAIError(
            "Model not found",
            status_code=404,
            body={"error": {"code": "model_not_found"}},
        )
    )


def test_openai_error_formatter_includes_structured_details() -> None:
    formatted = _format_openai_error(
        FakeOpenAIError(
            "Model not found",
            status_code=404,
            body={"error": {"code": "model_not_found"}},
            code="model_not_found",
        )
    )

    assert "status_code=404" in formatted
    assert "model_not_found" in formatted
