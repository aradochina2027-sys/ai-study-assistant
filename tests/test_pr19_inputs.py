
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


@pytest.fixture
def client(tmp_path):
    settings = replace(
        Settings(),
        llm_provider="mock",
        rag_enabled=False,
        db_path=str(tmp_path / "pr19_inputs.db"),
        log_file=str(tmp_path / "pr19_inputs.jsonl"),
    )

    app = create_app(settings)

    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "payload, expected_field",
    [
        (
            {"question": ""},
            "question",
        ),
        (
            {"question": "   "},
            "question",
        ),
        (
            {"question": "A" * 501},
            "question",
        ),
        (
            {
                "question": "Що таке Git?",
                "documents": [],
            },
            "documents",
        ),
        (
            {"question": None},
            "question",
        ),
        (
            {
                "question": "Що таке Git?",
                "documents": "data/notes.md",
            },
            "documents",
        ),
        (
            {
                "question": "Що таке Git?",
                "documents": [123],
            },
            "documents",
        ),
        (
            {},
            "question",
        ),
    ],
)
def test_invalid_input_returns_422(
    client,
    payload,
    expected_field,
):
    response = client.post(
        "/api/ask",
        json=payload,
    )

    assert response.status_code == 422

    data = response.json()

    assert "error" in data

    error = data["error"]

    assert error["kind"] == "validation_error"
    assert error["retryable"] is False

    assert isinstance(error["fields"], list)

    fields = [
        item["field"]
        for item in error["fields"]
    ]

    assert expected_field in fields


def test_unknown_request_returns_404(client):
    response = client.get(
        "/api/requests/nonexistent-pr19-request"
    )

    assert response.status_code == 404

    data = response.json()

    assert data["error"]["kind"] == "not_found"
    assert data["error"]["retryable"] is False


def test_invalid_idempotency_key_returns_400(client):
    response = client.post(
        "/api/ask",
        json={
            "question": "Що таке Git?",
            "documents": ["data/notes.md"],
        },
        headers={
            "Idempotency-Key": "bad",
        },
    )

    assert response.status_code == 400

    data = response.json()

    assert "error" in data
    assert data["error"]["retryable"] is False
