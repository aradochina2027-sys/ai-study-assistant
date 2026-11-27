
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


INVALID_REQUESTS = [
    {"question": ""},
    {"question": "   "},
    {"question": "A" * 501},
    {"question": "Що таке Git?", "documents": []},
    {"question": "Що таке Git?", "documents": "data/notes.md"},
    {"question": "Що таке Git?", "documents": [123]},
    {},
    {"question": None},
]


def make_test_app(tmp_path):
    settings = replace(
        Settings(),
        llm_provider="mock",
        rag_enabled=False,
        db_path=str(tmp_path / "pr19_pre_model.db"),
        log_file=str(tmp_path / "pr19_pre_model.jsonl"),
    )
    return create_app(settings)


def block_processing(app, monkeypatch):
    def forbidden_call(*args, **kwargs):
        raise AssertionError(
            "Invalid input reached AI processing or storage"
        )

    monkeypatch.setattr(
        app.state.service,
        "run_job",
        forbidden_call,
    )

    monkeypatch.setattr(
        app.state.storage,
        "create",
        forbidden_call,
    )

    monkeypatch.setattr(
        app.state.storage,
        "create_idempotent",
        forbidden_call,
    )


@pytest.mark.parametrize("payload", INVALID_REQUESTS)
def test_invalid_input_does_not_start_ai(
    tmp_path,
    monkeypatch,
    payload,
):
    app = make_test_app(tmp_path)
    block_processing(app, monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/api/ask",
            json=payload,
        )

    assert response.status_code == 422

    error = response.json()["error"]
    assert error["kind"] == "validation_error"
    assert error["retryable"] is False


def test_invalid_key_does_not_create_job(
    tmp_path,
    monkeypatch,
):
    app = make_test_app(tmp_path)
    block_processing(app, monkeypatch)

    with TestClient(app) as client:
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
    assert response.json()["error"]["retryable"] is False
