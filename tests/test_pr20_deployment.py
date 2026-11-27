
"""PR20 - deployment metadata and limits."""

from dataclasses import replace

import pytest

from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        app_env="production",
        app_version="pr20",
        git_commit="test-commit-pr20",
        demo_token="T" * 40,
        llm_provider="mock",
        llm_model="mock-study-v1",
        prompt_file="prompts/study/v6-pr19.md",
        db_path=str(tmp_path / "study.db"),
        log_file=str(tmp_path / "app.jsonl"),
    )


def test_version_is_public(settings):
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/version")

    assert response.status_code == 200

    data = response.json()

    assert data["version"] == "pr20"
    assert data["git_commit"] == "test-commit-pr20"
    assert data["environment"] == "production"
    assert data["provider"] == "mock"
    assert data["model"] == "mock-study-v1"
    assert data["prompt_version"] == "v6-pr19"
    assert len(data["prompt_sha256"]) == 64
    assert data["access_protected"] is True


def test_version_does_not_expose_secrets(settings):
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/version")

    assert settings.demo_token not in response.text
    assert "demo_token" not in response.json()
    assert "llm_api_key" not in response.json()


def test_production_default_rate_limit(
    settings,
    monkeypatch,
):
    monkeypatch.delenv(
        "STUDYAI_RATE_LIMIT_MAX",
        raising=False,
    )

    with TestClient(create_app(settings)) as client:
        response = client.get("/api/health")

    assert response.json()["limits"][
        "client_requests_per_window"
    ] == 5


def test_development_default_rate_limit(
    settings,
    monkeypatch,
):
    monkeypatch.delenv(
        "STUDYAI_RATE_LIMIT_MAX",
        raising=False,
    )

    development = replace(
        settings,
        app_env="development",
        demo_token="",
    )

    with TestClient(
        create_app(development)
    ) as client:
        response = client.get("/api/health")

    assert response.json()["limits"][
        "client_requests_per_window"
    ] == 30


def test_configured_rate_limit(
    settings,
    monkeypatch,
):
    monkeypatch.setenv(
        "STUDYAI_RATE_LIMIT_MAX",
        "3",
    )

    with TestClient(create_app(settings)) as client:
        response = client.get("/api/health")

    assert response.json()["limits"][
        "client_requests_per_window"
    ] == 3
