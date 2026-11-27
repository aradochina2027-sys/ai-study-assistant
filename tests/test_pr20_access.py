
"""ПР20 — тести захисту доступу."""

from dataclasses import replace

import pytest

from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


TEST_TOKEN = "T" * 40

ORIGIN = "http://127.0.0.1:8000"


@pytest.fixture
def settings(tmp_path):
    return Settings(
        app_env="production",
        demo_token=TEST_TOKEN,
        llm_provider="mock",
        llm_model="mock-study-v1",
        rag_enabled=False,
        db_path=str(
            tmp_path / "study.db"
        ),
        log_file=str(
            tmp_path / "app.jsonl"
        ),
        cors_origin=ORIGIN,
    )


@pytest.fixture
def client(settings):
    with TestClient(
        create_app(settings)
    ) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/ask"),
        ("GET", "/api/requests/test-id"),
        (
            "POST",
            "/api/requests/test-id/cancel",
        ),
    ],
)
def test_protected_routes_require_token(
    client,
    method,
    path,
):
    response = client.request(
        method,
        path,
    )

    assert response.status_code == 401

    assert response.json()[
        "error"
    ]["kind"] == "unauthorized"

    assert response.headers[
        "Cache-Control"
    ] == "no-store"


def test_wrong_token_rejected(client):
    response = client.post(
        "/api/ask",
        headers={
            "X-Demo-Token": "wrong-token"
        },
        json={
            "question": "Git status",
            "documents": ["data/notes.md"],
        },
    )

    assert response.status_code == 401


def test_valid_token_allows_api(client):
    response = client.get(
        "/api/requests/unknown-id",
        headers={
            "X-Demo-Token": TEST_TOKEN
        },
    )

    assert response.status_code == 404


def test_health_public(client):
    response = client.get(
        "/api/health"
    )

    assert response.status_code == 200


def test_index_public(client):
    response = client.get("/")

    assert response.status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/docs",
        "/redoc",
        "/openapi.json",
    ],
)
def test_docs_disabled_in_production(
    client,
    path,
):
    response = client.get(path)

    assert response.status_code == 404


def test_development_remains_compatible(
    settings,
):
    development = replace(
        settings,
        app_env="development",
        demo_token="",
    )

    with TestClient(
        create_app(development)
    ) as client:

        response = client.get(
            "/api/requests/unknown-id"
        )

        assert response.status_code == 404


def test_cors_allows_configured_origin(
    client,
):
    response = client.options(
        "/api/ask",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": (
                "content-type,x-demo-token"
            ),
        },
    )

    assert response.status_code == 200

    assert response.headers[
        "Access-Control-Allow-Origin"
    ] == ORIGIN


def test_cors_rejects_unknown_origin(
    client,
):
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "https://example.invalid",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400

    assert (
        "Access-Control-Allow-Origin"
        not in response.headers
    )


def test_authorized_validation(client):
    response = client.post(
        "/api/ask",
        headers={
            "X-Demo-Token": TEST_TOKEN,
        },
        json={
            "question": "",
            "documents": [],
        },
    )

    assert response.status_code == 422

def test_ui_access_dialog(client):
    response = client.get("/")

    assert response.status_code == 200

    assert 'id="pr20AccessDialog"' in response.text
    assert 'type="password"' in response.text
    assert "X-Demo-Token" in response.text
    assert "protectedFetch" in response.text

    assert TEST_TOKEN not in response.text