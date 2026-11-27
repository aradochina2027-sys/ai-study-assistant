
"""ПР20 — ініціалізація та відновлення стану."""

import json
import sqlite3

from pathlib import Path

from app.budget import DailyBudget
from app.settings import Settings, load_settings
from app.storage import SQLiteStorage
from app.telemetry import Telemetry


def initialize_data(
    settings: Settings,
) -> SQLiteStorage:
    """
    Створює необхідні таблиці та каталоги.

    Повторний запуск не видаляє дані,
    результати або денний бюджет.
    """

    settings.validate()

    required_documents = (
        "data/notes.md",
        "data/pr19_security.md",
    )

    for filename in required_documents:
        if not Path(filename).is_file():
            raise RuntimeError(
                f"Required document not found: {filename}"
            )

    Path(settings.db_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Path(settings.log_file).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Path(settings.rag_index_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    telemetry = Telemetry(
        settings.log_file
    )

    storage = SQLiteStorage(
        settings.db_path,
        telemetry,
    )

    DailyBudget(
        settings.db_path,
        settings.daily_call_limit,
    )

    if not storage.ready():
        raise RuntimeError(
            "SQLite initialization failed"
        )

    return storage


def recover_interrupted(
    settings: Settings,
) -> int:
    """
    Переводить завдання, перервані зупинкою
    сервера, у контрольований стан failed.

    Викликається лише під час запуску сервера,
    коли попередній екземпляр уже зупинено.
    """

    error = {
        "kind": "request_interrupted",
        "message": (
            "Запит перервано через перезапуск "
            "сервера. Створіть новий запит."
        ),
        "status_code": 503,
        "retryable": True,
    }

    error_json = json.dumps(
        error,
        ensure_ascii=False,
    )

    with sqlite3.connect(
        settings.db_path,
        timeout=30,
    ) as db:

        db.execute("BEGIN IMMEDIATE")

        cursor = db.execute(
            """
            UPDATE requests
            SET
                status = 'failed',
                result_json = NULL,
                error_json = ?
            WHERE status IN (
                'pending',
                'running'
            )
            """,
            (error_json,),
        )

        recovered = cursor.rowcount

    return recovered


def main():
    settings = load_settings()

    initialize_data(settings)

    print("SQLITE: READY")
    print("BUDGET TABLE: READY")
    print("DOCUMENTS: READY")
    print("INITIALIZATION: COMPLETE")


if __name__ == "__main__":
    main()
