
import json
from dataclasses import replace
from pathlib import Path

from app.main import create_app
from app.settings import Settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SNAPSHOT = PROJECT_ROOT / "docs" / "openapi.json"


def make_test_app(tmp_path):
    settings = replace(
        Settings(),
        llm_provider="mock",
        rag_enabled=False,
        db_path=str(tmp_path / "test_openapi.db"),
        log_file=str(tmp_path / "test_openapi.jsonl"),
    )

    return create_app(settings)


def test_openapi_matches_saved_snapshot(tmp_path):
    assert SNAPSHOT.exists(), (
        "Missing docs/openapi.json"
    )

    saved = json.loads(
        SNAPSHOT.read_text(encoding="utf-8")
    )

    app = make_test_app(tmp_path)
    current = app.openapi()

    assert current == saved, (
        "OpenAPI contract changed. "
        "Review the API before updating the snapshot."
    )


def test_required_routes_exist(tmp_path):
    app = make_test_app(tmp_path)
    paths = app.openapi()["paths"]

    required = {
        "/api/health": "get",
        "/api/ask": "post",
        "/api/requests/{request_id}": "get",
        "/api/requests/{request_id}/cancel": "post",
    }

    for path, method in required.items():
        assert path in paths, (
            f"Missing API route: {path}"
        )

        assert method in paths[path], (
            f"Missing HTTP method {method}: {path}"
        )


def test_ask_contract_has_expected_responses(tmp_path):
    app = make_test_app(tmp_path)

    operation = app.openapi()["paths"]["/api/ask"]["post"]

    responses = operation["responses"]

    assert "202" in responses
    assert "422" in responses


def test_api_has_documented_schemas(tmp_path):
    app = make_test_app(tmp_path)
    schema = app.openapi()

    assert "components" in schema
    assert "schemas" in schema["components"]

    components = schema["components"]["schemas"]

    assert "AskInput" in components
    assert "JobAccepted" in components
