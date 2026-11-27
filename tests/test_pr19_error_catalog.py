
import pytest

from app.models import AppError
from app.service import (
    SAFE_ERROR_MESSAGES,
    StudyService,
)


# Error kinds introduced in earlier practicals.
EXPECTED_KINDS = (
    "ai_disabled",
    "timeout",
    "deadline_exceeded",
    "provider_unavailable",
    "rate_limit",
    "client_rate_limit",
    "concurrency_limit",
    "circuit_open",
    "rag_unavailable",
    "rag_document_unsupported",
    "provider_invalid_response",
    "provider_error",
    "invalid_output",
    "auth",
    "bad_request",
    "budget",
    "empty_documents",
    "invalid_document",
    "document_missing",
    "document_too_large",
    "mid_stream",
)


SECRET = "INTERNAL_SECRET_MUST_NOT_LEAK_12345"


@pytest.mark.parametrize(
    "kind",
    EXPECTED_KINDS,
)
def test_error_catalog_contains_safe_messages(kind):
    # Every documented error must have a safe message.
    assert kind in SAFE_ERROR_MESSAGES

    message = SAFE_ERROR_MESSAGES[kind]

    assert isinstance(message, str)
    assert message.strip()
    assert len(message) <= 500

    # A raw internal exception must not be exposed.
    error = AppError(
        kind,
        SECRET,
        503,
        False,
    )

    payload = StudyService._error_payload(error)

    assert payload["kind"] == kind

    assert (
        payload["message"]
        == SAFE_ERROR_MESSAGES[kind]
    )

    assert payload["retryable"] is False

    assert SECRET not in str(payload)


def test_unknown_error_is_controlled():
    error = AppError(
        "unexpected_private_failure",
        SECRET,
        500,
        False,
    )

    payload = StudyService._error_payload(error)

    assert payload["kind"] == "internal_error"
    assert payload["status_code"] == 500
    assert payload["retryable"] is False

    assert SECRET not in str(payload)


def test_retryable_error_is_preserved():
    error = AppError(
        "provider_unavailable",
        SECRET,
        503,
        True,
    )

    payload = StudyService._error_payload(error)

    assert payload["kind"] == "provider_unavailable"
    assert payload["retryable"] is True
    assert SECRET not in str(payload)
