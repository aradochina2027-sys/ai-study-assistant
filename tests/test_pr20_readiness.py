
"""PR20 - readiness tests."""

import hashlib
import json

from dataclasses import replace
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from app import readiness
from app.main import create_app
from app.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        app_env="production",
        app_version="pr20",
        demo_token="T" * 40,
        llm_provider="mock",
        llm_model="mock-study-v1",
        rag_enabled=False,
        prompt_file="prompts/study/v6-pr19.md",
        db_path=str(tmp_path / "study.db"),
        log_file=str(tmp_path / "app.jsonl"),
        rag_index_path=str(tmp_path / "index.json"),
    )


@pytest.fixture
def ollama_settings(settings):
    return replace(
        settings,
        llm_provider="ollama",
        llm_model="qwen3:4b",
        rag_enabled=True,
        rag_embedding_model="qwen3-embedding:0.6b",
    )


def write_test_index(settings):
    document = Path("data/notes.md")

    data = {
        "schema_version": 1,
        "document": "data/notes.md",
        "document_sha256": hashlib.sha256(
            document.read_bytes()
        ).hexdigest(),
        "embedding_model": settings.rag_embedding_model,
        "max_chars": 900,
        "overlap_chars": 120,
        "dimensions": 2,
        "chunks": [
            {
                "chunk_id": "test-chunk",
                "source": "data/notes.md",
                "text": "Test document fragment",
                "start": 0,
                "end": 22,
                "embedding": [0.5, 0.5],
            }
        ],
    }

    Path(settings.rag_index_path).write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return data


def mock_models(settings):
    return {
        settings.llm_model,
        settings.rag_embedding_model,
    }


def test_mock_is_ready(settings):
    with TestClient(
        create_app(settings)
    ) as client:

        response = client.get("/api/ready")

    assert response.status_code == 200
    assert response.json()["ready"] is True

    assert response.json()["checks"][
        "rag"
    ] == "disabled"


def test_storage_failure(
    settings,
    monkeypatch,
):
    app = create_app(settings)

    monkeypatch.setattr(
        app.state.storage,
        "ready",
        lambda: False,
    )

    with TestClient(app) as client:
        response = client.get("/api/ready")

    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_missing_rag_index(
    ollama_settings,
    monkeypatch,
):
    monkeypatch.setattr(
        readiness,
        "installed_ollama_models",
        mock_models,
    )

    with TestClient(
        create_app(ollama_settings)
    ) as client:

        response = client.get("/api/ready")

    assert response.status_code == 503

    assert response.json()["checks"][
        "rag"
    ] == "unavailable"


def test_valid_rag_index(
    ollama_settings,
    monkeypatch,
):
    write_test_index(ollama_settings)

    monkeypatch.setattr(
        readiness,
        "installed_ollama_models",
        mock_models,
    )

    with TestClient(
        create_app(ollama_settings)
    ) as client:

        response = client.get("/api/ready")

    assert response.status_code == 200

    assert response.json()["checks"][
        "rag"
    ] == "ok"


def test_stale_rag_index(
    ollama_settings,
    monkeypatch,
):
    data = write_test_index(
        ollama_settings
    )

    data["document_sha256"] = "invalid-hash"

    Path(
        ollama_settings.rag_index_path
    ).write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        readiness,
        "installed_ollama_models",
        mock_models,
    )

    with TestClient(
        create_app(ollama_settings)
    ) as client:

        response = client.get("/api/ready")

    assert response.status_code == 503

    assert response.json()["checks"][
        "rag"
    ] == "unavailable"


def test_missing_ollama_model(
    ollama_settings,
    monkeypatch,
):
    write_test_index(ollama_settings)

    monkeypatch.setattr(
        readiness,
        "installed_ollama_models",
        lambda settings: set(),
    )

    with TestClient(
        create_app(ollama_settings)
    ) as client:

        response = client.get("/api/ready")

    assert response.status_code == 503

    assert response.json()["checks"][
        "provider"
    ] == "model_missing"
