
"""PR20 - deployment readiness checks."""

import hashlib

from pathlib import Path
from urllib.parse import urlsplit

import httpx

from app.rag.index import load_index
from app.settings import Settings


def installed_ollama_models(
    settings: Settings,
) -> set[str]:

    url = urlsplit(
        settings.llm_base_url
    )

    tags_url = (
        f"{url.scheme}://"
        f"{url.netloc}/api/tags"
    )

    with httpx.Client(
        timeout=3.0,
        trust_env=False,
    ) as client:

        response = client.get(tags_url)
        response.raise_for_status()

        data = response.json()

    return {
        item.get("name") or item.get("model")
        for item in data["models"]
        if isinstance(item, dict)
    }


def rag_index_ready(
    settings: Settings,
) -> bool:

    try:
        document = Path("data/notes.md")

        index = load_index(
            settings.rag_index_path
        )

        expected_hash = hashlib.sha256(
            document.read_bytes()
        ).hexdigest()

        return (
            index.get("document") == "data/notes.md"
            and index.get("document_sha256")
            == expected_hash
            and index.get("embedding_model")
            == settings.rag_embedding_model
            and index.get("max_chars") == 900
            and index.get("overlap_chars") == 120
            and bool(index["chunks"])
            and index["dimensions"] > 0
        )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):
        return False


def readiness_report(
    settings: Settings,
    storage,
) -> dict:

    checks = {
        "storage": "unavailable",
        "prompt": "unavailable",
        "documents": "unavailable",
        "provider": "not_checked",
        "rag": "disabled",
        "ai": (
            "ok"
            if settings.ai_enabled
            else "disabled"
        ),
    }

    try:
        if storage.ready():
            checks["storage"] = "ok"

    except Exception:
        pass

    if Path(settings.prompt_file).is_file():
        checks["prompt"] = "ok"

    if all(
        Path(filename).is_file()
        for filename in (
            "data/notes.md",
            "data/pr19_security.md",
        )
    ):
        checks["documents"] = "ok"

    if settings.rag_enabled:
        checks["rag"] = (
            "ok"
            if rag_index_ready(settings)
            else "unavailable"
        )

    if settings.llm_provider == "mock":
        checks["provider"] = "ok"

    elif settings.llm_provider == "ollama":
        try:
            models = installed_ollama_models(
                settings
            )

            required = {
                settings.llm_model
            }

            if settings.rag_enabled:
                required.add(
                    settings.rag_embedding_model
                )

            checks["provider"] = (
                "ok"
                if required.issubset(models)
                else "model_missing"
            )

        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
        ):
            checks["provider"] = "unavailable"

    ready = (
        checks["storage"] == "ok"
        and checks["prompt"] == "ok"
        and checks["documents"] == "ok"
        and checks["provider"] == "ok"
        and checks["rag"] in {"ok", "disabled"}
        and checks["ai"] == "ok"
    )

    return {
        "status": (
            "ready"
            if ready
            else "not_ready"
        ),
        "ready": ready,
        "checks": checks,
    }
