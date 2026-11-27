
"""ПР20 — запуск AI Study Assistant."""

import os
import subprocess

import uvicorn

from app.init_data import (
    initialize_data,
    recover_interrupted,
)
from app.settings import load_settings


def resolve_git_commit() -> str:
    """
    Отримує ідентифікатор поточної
    версії застосунку.
    """

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )

        return result.stdout.strip()

    except (
        OSError,
        subprocess.SubprocessError,
    ):
        return os.getenv(
            "GIT_COMMIT",
            "unknown",
        )


def main():
    settings = load_settings()

    # Production буде дозволено після
    # підключення захисту HTTP-маршрутів.

    if settings.is_production:
        raise RuntimeError(
            "Production access protection "
            "has not been enabled yet"
        )

    if settings.app_host not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise RuntimeError(
            "Only local binding is allowed "
            "at this deployment stage"
        )

    os.environ["GIT_COMMIT"] = (
        resolve_git_commit()
    )

    initialize_data(settings)

    recovered = recover_interrupted(
        settings
    )

    print("AI Study Assistant")
    print("Environment:", settings.app_env)
    print("Provider:", settings.llm_provider)
    print("Model:", settings.llm_model)
    print("Recovered requests:", recovered)
    print("Workers: 1")
    print("Auto reload: disabled")
    print(
        "Address:",
        f"http://{settings.app_host}:{settings.port}",
    )

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.port,
        workers=1,
        reload=False,
        proxy_headers=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
