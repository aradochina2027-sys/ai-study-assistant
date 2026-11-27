
"""ПР20 — тести конфігурації розгортання."""

from dataclasses import replace

import pytest

from app.settings import Settings, load_settings


def production_settings() -> Settings:
    return Settings(
        app_env="production",
        demo_token="T" * 40,
        llm_provider="mock",
    )


def test_development_defaults():
    settings = Settings()
    settings.validate()

    assert settings.app_env == "development"
    assert settings.port == 8000
    assert settings.is_production is False


def test_valid_production():
    settings = production_settings()
    settings.validate()

    assert settings.is_production is True


def test_production_requires_token():
    settings = replace(
        production_settings(),
        demo_token="",
    )

    with pytest.raises(
        ValueError,
        match="DEMO_TOKEN",
    ):
        settings.validate()


@pytest.mark.parametrize(
    "port",
    [0, -1, 65536],
)
def test_invalid_port(port):
    settings = Settings(port=port)

    with pytest.raises(
        ValueError,
        match="PORT",
    ):
        settings.validate()


def test_invalid_environment():
    settings = Settings(
        app_env="unknown"
    )

    with pytest.raises(
        ValueError,
        match="APP_ENV",
    ):
        settings.validate()


def test_wildcard_cors_rejected():
    settings = Settings(
        cors_origin="*"
    )

    with pytest.raises(
        ValueError,
        match="CORS_ORIGIN",
    ):
        settings.validate()


def test_production_rejects_public_binding():
    settings = replace(
        production_settings(),
        app_host="0.0.0.0",
    )

    with pytest.raises(
        ValueError,
        match="APP_HOST",
    ):
        settings.validate()


def test_secrets_not_in_settings_repr():
    settings = Settings(
        llm_api_key="synthetic-test-key",
        demo_token="synthetic-test-token",
    )

    representation = repr(settings)

    assert "synthetic-test-key" not in representation
    assert "synthetic-test-token" not in representation


def test_production_ollama_configuration():
    settings = replace(
        production_settings(),
        llm_provider="ollama",
        llm_model="qwen3:4b",
        prompt_file="prompts/study/v6-pr19.md",
        rag_enabled=True,
    )

    settings.validate()


def test_production_rejects_wrong_model():
    settings = replace(
        production_settings(),
        llm_provider="ollama",
        llm_model="wrong-model",
    )

    with pytest.raises(
        ValueError,
        match="LLM_MODEL",
    ):
        settings.validate()


def test_missing_production_environment(monkeypatch):
    monkeypatch.setenv(
        "APP_ENV", "production"
    )

    monkeypatch.delenv(
        "DEMO_TOKEN",
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="DEMO_TOKEN",
    ):
        load_settings()


def test_mock_failure_disabled_in_production():
    settings = replace(
        production_settings(),
        mock_failure_kind="timeout",
    )

    with pytest.raises(
        ValueError,
        match="Mock failure",
    ):
        settings.validate()
