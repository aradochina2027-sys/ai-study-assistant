
"""
Налаштування AI Study Assistant.

ПР15 — AI-провайдер, модель, бюджет.
ПР16 — RAG та embeddings.
ПР18 — вимикач AI.
ПР20 — робоча конфігурація розгортання.
"""

import os
import re

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


def read_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    normalized = value.strip().lower()

    if normalized in {"true", "1", "yes", "on"}:
        return True

    if normalized in {"false", "0", "no", "off"}:
        return False

    raise ValueError(
        f"Некоректне значення {name}. "
        "Використовуйте true або false."
    )


@dataclass(frozen=True)
class Settings:
    # ПР15 — основна модель.

    llm_provider: str = "mock"
    llm_model: str = "mock-study-v1"

    llm_api_key: str = field(
        default="",
        repr=False,
    )

    llm_base_url: str = "http://localhost:11434/v1"
    llm_timeout_s: float = 120.0

    # ПР18 — вимикач AI.

    ai_enabled: bool = True

    # Сховище та журналювання.

    db_path: str = "data/study.db"
    log_file: str = "logs/app.jsonl"
    app_version: str = "pr15"

    # Mock-провайдер.

    mock_delay_ms: int = 0
    mock_failure_rate: float = 0.0
    mock_failure_kind: str = "none"

    # Записаний провайдер.

    record_mode: str = "replay"
    recordings_dir: str = "tests/recordings/study"

    # Бюджет і навчальний контекст.

    daily_call_limit: int = 40
    context_max_chars: int = 10000
    prompt_file: str = "prompts/study/v1.md"

    # ПР16 — RAG.

    rag_enabled: bool = False

    rag_embedding_model: str = (
        "qwen3-embedding:0.6b"
    )

    rag_index_path: str = ".rag_index/notes.json"
    rag_top_k: int = 3
    rag_min_score: float = 0.25

    # ПР20 — розгортання.

    app_env: str = "development"
    app_host: str = "127.0.0.1"
    port: int = 8000

    demo_token: str = field(
        default="",
        repr=False,
    )

    cors_origin: str = "http://127.0.0.1:8000"
    git_commit: str = "unknown"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def validate(self) -> None:
        # Основний AI-провайдер.

        allowed_providers = {
            "mock",
            "ollama",
            "openai_compat",
            "recorded",
        }

        if self.llm_provider not in allowed_providers:
            raise ValueError("Invalid LLM_PROVIDER")

        if (
            self.llm_provider == "openai_compat"
            and not self.llm_api_key
        ):
            raise ValueError("LLM_API_KEY is required")

        if not self.llm_model.strip():
            raise ValueError("LLM_MODEL cannot be empty")

        if (
            not isfinite(self.llm_timeout_s)
            or not 0 < self.llm_timeout_s <= 600
        ):
            raise ValueError("Invalid LLM_TIMEOUT_S")

        if not isinstance(self.ai_enabled, bool):
            raise ValueError("Invalid AI_ENABLED")

        if not 0 <= self.mock_failure_rate <= 1:
            raise ValueError(
                "Invalid MOCK_FAILURE_RATE"
            )

        if self.mock_failure_kind not in {
            "none",
            "timeout",
            "rate_limit",
            "unavailable",
            "invalid_json",
            "mid_stream",
        }:
            raise ValueError(
                "Invalid MOCK_FAILURE_KIND"
            )

        if self.record_mode not in {
            "replay",
            "record",
            "passthrough",
        }:
            raise ValueError("Invalid RECORD_MODE")

        if not 1 <= self.daily_call_limit <= 10000:
            raise ValueError("Invalid DAILY_CALL_LIMIT")

        if not 1000 <= self.context_max_chars <= 200000:
            raise ValueError("Invalid CONTEXT_MAX_CHARS")

        if not self.llm_base_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("Invalid LLM_BASE_URL")

        if not Path(self.prompt_file).is_file():
            raise ValueError(
                "Prompt file not found: "
                + self.prompt_file
            )

        # Перевірка RAG.

        if not isinstance(self.rag_enabled, bool):
            raise ValueError("Invalid RAG_ENABLED")

        if not self.rag_embedding_model.strip():
            raise ValueError(
                "RAG_EMBEDDING_MODEL cannot be empty"
            )

        if not self.rag_index_path.strip():
            raise ValueError(
                "RAG_INDEX_PATH cannot be empty"
            )

        if not 1 <= self.rag_top_k <= 10:
            raise ValueError(
                "RAG_TOP_K must be between 1 and 10"
            )

        if (
            not isfinite(self.rag_min_score)
            or not -1 <= self.rag_min_score <= 1
        ):
            raise ValueError(
                "RAG_MIN_SCORE must be between -1 and 1"
            )

        # ПР20 — перевірка робочої конфігурації.

        if self.app_env not in {
            "development",
            "production",
        }:
            raise ValueError(
                "APP_ENV must be development or production"
            )

        if not self.app_host.strip():
            raise ValueError("APP_HOST cannot be empty")

        if not 1 <= self.port <= 65535:
            raise ValueError(
                "PORT must be between 1 and 65535"
            )

        if not self.db_path.strip():
            raise ValueError("DB_PATH cannot be empty")

        if not self.log_file.strip():
            raise ValueError("LOG_FILE cannot be empty")

        if not self.app_version.strip():
            raise ValueError("APP_VERSION cannot be empty")

        origin = urlsplit(self.cors_origin)

        if (
            origin.scheme not in {"http", "https"}
            or not origin.hostname
            or origin.username is not None
            or origin.password is not None
            or origin.path
            or origin.query
            or origin.fragment
            or "*" in self.cors_origin
        ):
            raise ValueError(
                "CORS_ORIGIN must be one explicit origin"
            )

        # Перевіряємо також коректність порту origin.
        _ = origin.port

        if self.is_production:
            self.validate_production()

    def validate_production(self) -> None:
        """
        Перевірка конфігурації локального
        робочого середовища.
        """

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{32,128}",
            self.demo_token,
        ):
            raise ValueError(
                "DEMO_TOKEN is required in production "
                "and must contain 32–128 URL-safe characters"
            )

        # Не відкриваємо локальну демонстрацію
        # на зовнішніх мережевих інтерфейсах.

        if self.app_host not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError(
                "Production currently requires "
                "a loopback APP_HOST"
            )

        if self.llm_provider not in {
            "mock",
            "ollama",
        }:
            raise ValueError(
                "Production supports mock or ollama"
            )

        if (
            self.mock_failure_rate != 0
            or self.mock_failure_kind != "none"
        ):
            raise ValueError(
                "Mock failure simulation is disabled "
                "in production"
            )

        if self.llm_provider == "ollama":
            if self.llm_model != "qwen3:4b":
                raise ValueError(
                    "Production requires LLM_MODEL=qwen3:4b"
                )

            expected_prompt = Path(
                "prompts/study/v6-pr19.md"
            ).resolve()

            if Path(self.prompt_file).resolve() != expected_prompt:
                raise ValueError(
                    "Production requires the evaluated "
                    "PR19 prompt v6-pr19.md"
                )

            if not self.rag_enabled:
                raise ValueError(
                    "Production requires RAG_ENABLED=true"
                )

            if (
                self.rag_embedding_model
                != "qwen3-embedding:0.6b"
            ):
                raise ValueError(
                    "Production requires the evaluated "
                    "embedding model"
                )

            if (
                self.rag_top_k != 3
                or self.rag_min_score != 0.25
            ):
                raise ValueError(
                    "Production requires the evaluated "
                    "PR19 retrieval settings"
                )

            endpoint = urlsplit(self.llm_base_url)

            if endpoint.hostname not in {
                "127.0.0.1",
                "localhost",
                "::1",
            }:
                raise ValueError(
                    "Production requires local Ollama"
                )


def load_settings() -> Settings:
    """
    Development використовує локальний .env.

    Production, заданий у середовищі процесу,
    не завантажує development-файл .env.
    """

    if os.getenv("APP_ENV", "").strip().lower() != "production":
        load_dotenv()

    app_env = os.getenv(
        "APP_ENV",
        "development",
    ).strip().lower()

    if app_env == "production":
        required = (
            "APP_HOST",
            "PORT",
            "DEMO_TOKEN",
            "LLM_PROVIDER",
            "LLM_MODEL",
            "PROMPT_FILE",
            "APP_VERSION",
            "DB_PATH",
            "LOG_FILE",
            "AI_ENABLED",
            "DAILY_CALL_LIMIT",
            "RAG_ENABLED",
            "CORS_ORIGIN",
        )

        missing = [
            name
            for name in required
            if not os.getenv(name, "").strip()
        ]

        if missing:
            raise ValueError(
                "Missing production settings: "
                + ", ".join(missing)
            )

    settings = Settings(
        llm_provider=os.getenv(
            "LLM_PROVIDER", "mock"
        ),
        llm_model=os.getenv(
            "LLM_MODEL", "mock-study-v1"
        ),
        llm_api_key=os.getenv(
            "LLM_API_KEY", ""
        ),
        llm_base_url=os.getenv(
            "LLM_BASE_URL",
            "http://localhost:11434/v1",
        ),
        llm_timeout_s=float(
            os.getenv("LLM_TIMEOUT_S", "120")
        ),
        ai_enabled=read_bool_env(
            "AI_ENABLED", True
        ),
        db_path=os.getenv(
            "DB_PATH", "data/study.db"
        ),
        log_file=os.getenv(
            "LOG_FILE", "logs/app.jsonl"
        ),
        app_version=os.getenv(
            "APP_VERSION", "pr15"
        ),
        mock_delay_ms=int(
            os.getenv("MOCK_DELAY_MS", "0")
        ),
        mock_failure_rate=float(
            os.getenv("MOCK_FAILURE_RATE", "0")
        ),
        mock_failure_kind=os.getenv(
            "MOCK_FAILURE_KIND", "none"
        ),
        record_mode=os.getenv(
            "RECORD_MODE", "replay"
        ),
        recordings_dir=os.getenv(
            "RECORDINGS_DIR",
            "tests/recordings/study",
        ),
        daily_call_limit=int(
            os.getenv("DAILY_CALL_LIMIT", "40")
        ),
        context_max_chars=int(
            os.getenv("CONTEXT_MAX_CHARS", "10000")
        ),
        prompt_file=os.getenv(
            "PROMPT_FILE", "prompts/study/v1.md"
        ),
        rag_enabled=read_bool_env(
            "RAG_ENABLED", False
        ),
        rag_embedding_model=os.getenv(
            "RAG_EMBEDDING_MODEL",
            "qwen3-embedding:0.6b",
        ),
        rag_index_path=os.getenv(
            "RAG_INDEX_PATH",
            ".rag_index/notes.json",
        ),
        rag_top_k=int(
            os.getenv("RAG_TOP_K", "3")
        ),
        rag_min_score=float(
            os.getenv("RAG_MIN_SCORE", "0.25")
        ),

        # ПР20.

        app_env=app_env,
        app_host=os.getenv(
            "APP_HOST", "127.0.0.1"
        ),
        port=int(
            os.getenv("PORT", "8000")
        ),
        demo_token=os.getenv(
            "DEMO_TOKEN", ""
        ),
        cors_origin=os.getenv(
            "CORS_ORIGIN",
            "http://127.0.0.1:8000",
        ),
        git_commit=os.getenv(
            "GIT_COMMIT", "unknown"
        ),
    )

    settings.validate()

    return settings
