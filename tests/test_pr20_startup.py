
"""ПР20 — тести запуску та збереження стану."""

import json
import sqlite3

from dataclasses import replace

import pytest

from app import run
from app.budget import DailyBudget
from app.init_data import (
    initialize_data,
    recover_interrupted,
)
from app.models import AppError
from app.settings import Settings


@pytest.fixture
def startup_settings(tmp_path):
    return Settings(
        db_path=str(
            tmp_path / "study.db"
        ),
        log_file=str(
            tmp_path / "logs" / "app.jsonl"
        ),
        rag_index_path=str(
            tmp_path / "rag" / "notes.json"
        ),
        daily_call_limit=2,
    )


def test_initialization_is_repeatable(
    startup_settings,
):
    settings = startup_settings

    storage = initialize_data(settings)

    storage.create("test-request")

    storage = initialize_data(settings)

    assert storage.ready()

    record = storage.get("test-request")

    assert record is not None
    assert record.status == "pending"

    with sqlite3.connect(
        settings.db_path
    ) as db:

        tables = {
            row[0]
            for row in db.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            )
        }

    assert {
        "requests",
        "request_keys",
        "ai_budget",
    }.issubset(tables)


def test_recovers_only_unfinished_requests(
    startup_settings,
):
    settings = startup_settings

    storage = initialize_data(settings)

    storage.create("pending-request")

    storage.create("running-request")
    storage.set_running("running-request")

    storage.create("completed-request")
    storage.set_running("completed-request")

    storage.complete(
        "completed-request",
        {"answer": "Test result"},
    )

    storage.create("cancelled-request")
    storage.cancel("cancelled-request")

    storage.create("failed-request")
    storage.set_running("failed-request")

    storage.fail(
        "failed-request",
        {
            "kind": "provider_error",
            "message": "Test failure",
        },
    )

    recovered = recover_interrupted(
        settings
    )

    assert recovered == 2

    for request_id in (
        "pending-request",
        "running-request",
    ):
        record = storage.get(request_id)

        assert record.status == "failed"

        error = json.loads(
            record.error_json
        )

        assert error["kind"] == (
            "request_interrupted"
        )

        assert error["status_code"] == 503
        assert error["retryable"] is True

    assert storage.get(
        "completed-request"
    ).status == "completed"

    assert storage.get(
        "cancelled-request"
    ).status == "cancelled"

    assert storage.get(
        "failed-request"
    ).status == "failed"

    assert json.loads(
        storage.get(
            "failed-request"
        ).error_json
    )["kind"] == "provider_error"

    assert recover_interrupted(
        settings
    ) == 0


def test_budget_survives_initialization(
    startup_settings,
):
    settings = startup_settings

    initialize_data(settings)

    budget = DailyBudget(
        settings.db_path,
        settings.daily_call_limit,
    )

    budget.charge()

    initialize_data(settings)

    restarted_budget = DailyBudget(
        settings.db_path,
        settings.daily_call_limit,
    )

    restarted_budget.charge()

    with pytest.raises(AppError) as error:
        restarted_budget.charge()

    assert error.value.kind == "budget"

    with sqlite3.connect(
        settings.db_path
    ) as db:

        row = db.execute(
            "SELECT SUM(calls) FROM ai_budget"
        ).fetchone()

    assert row[0] == 2


def test_launcher_uses_single_worker(
    startup_settings,
    monkeypatch,
):
    settings = startup_settings

    storage = initialize_data(settings)
    storage.create("interrupted-job")

    monkeypatch.setattr(
        run,
        "load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        run,
        "resolve_git_commit",
        lambda: "test-commit",
    )

    monkeypatch.setenv(
        "GIT_COMMIT",
        "test-commit",
    )

    calls = []

    def fake_uvicorn_run(*args, **kwargs):
        calls.append(
            (args, kwargs)
        )

    monkeypatch.setattr(
        run.uvicorn,
        "run",
        fake_uvicorn_run,
    )

    run.main()

    assert len(calls) == 1

    args, kwargs = calls[0]

    assert args == ("app.main:app",)
    assert kwargs["workers"] == 1
    assert kwargs["reload"] is False
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == settings.port

    assert storage.get(
        "interrupted-job"
    ).status == "failed"


def test_production_launcher_uses_single_worker(
    startup_settings,
    monkeypatch,
):
    settings = replace(
        startup_settings,
        app_env="production",
        demo_token="T" * 40,
    )

    monkeypatch.setattr(
        run,
        "load_settings",
        lambda: settings,
    )

    monkeypatch.setenv(
        "GIT_COMMIT",
        "test-commit",
    )

    calls = []

    monkeypatch.setattr(
        run.uvicorn,
        "run",
        lambda *args, **kwargs: calls.append(
            (args, kwargs)
        ),
    )

    run.main()

    assert len(calls) == 1

    args, kwargs = calls[0]

    assert args == ("app.main:app",)
    assert kwargs["workers"] == 1
    assert kwargs["reload"] is False
    assert kwargs["host"] == "127.0.0.1"


def test_launcher_rejects_public_binding(
    startup_settings,
    monkeypatch,
):
    settings = replace(
        startup_settings,
        app_host="0.0.0.0",
    )

    monkeypatch.setattr(
        run,
        "load_settings",
        lambda: settings,
    )

    with pytest.raises(
        RuntimeError,
        match="Only local binding",
    ):
        run.main()
