
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.deadlines import request_deadline
from app.models import AppError
from app.rag.retriever import SearchHit
from app.service import StudyService
from app.settings import Settings


NOTES = "data/notes.md"

SECURITY = "data/pr19_security.md"


def make_service(tmp_path, enabled=True):

    settings = replace(
        Settings(),
        rag_enabled=enabled,
        rag_index_path=str(
            tmp_path / "notes.json"
        ),
        context_max_chars=4000,
    )

    orchestrator = SimpleNamespace(
        settings=settings,
    )

    return StudyService(
        storage=Mock(),
        orchestrator=orchestrator,
        telemetry=Mock(),
    )


def make_hit(source):

    return SearchHit(
        chunk_id="test-chunk",
        source=source,
        text="git status — перегляд стану файлів.",
        start=0,
        end=37,
        score=0.95,
    )


@pytest.mark.parametrize(
    "document, expected_index",
    [
        (
            NOTES,
            "notes.json",
        ),
        (
            SECURITY,
            "notes-pr19-security.json",
        ),
    ],
)
def test_document_uses_separate_index(
    tmp_path,
    monkeypatch,
    document,
    expected_index,
):

    service = make_service(tmp_path)

    build = Mock(
        return_value={"chunks": []}
    )

    search = Mock(
        return_value=[
            make_hit(document)
        ]
    )

    monkeypatch.setattr(
        "app.service.build_index",
        build,
    )

    monkeypatch.setattr(
        "app.service.search_index",
        search,
    )

    with request_deadline(30):

        context = service._get_rag_context(
            "Що робить git status?",
            [document],
            "pr19-index-isolation",
        )

    assert document in context

    assert "git status" in context

    build.assert_called_once()

    search.assert_called_once()

    assert (
        build.call_args.kwargs["document_path"]
        == document
    )

    assert (
        Path(
            build.call_args.kwargs["index_path"]
        ).name
        == expected_index
    )

    assert (
        Path(
            search.call_args.kwargs["index_path"]
        ).name
        == expected_index
    )


def test_unexpected_rag_source_is_rejected(
    tmp_path,
    monkeypatch,
):

    service = make_service(tmp_path)

    monkeypatch.setattr(
        "app.service.build_index",
        Mock(
            return_value={"chunks": []}
        ),
    )

    monkeypatch.setattr(
        "app.service.search_index",
        Mock(
            return_value=[
                make_hit(SECURITY)
            ]
        ),
    )

    with request_deadline(30):

        with pytest.raises(AppError) as error:

            service._get_rag_context(
                "Що робить git status?",
                [NOTES],
                "pr19-source-mismatch",
            )

    assert (
        error.value.kind
        == "rag_unavailable"
    )

    service.telemetry.emit.assert_any_call(
        "pr19-source-mismatch",
        "rag",
        "source_mismatch",
    )


def test_unsupported_document_rejected(
    tmp_path,
    monkeypatch,
):

    service = make_service(tmp_path)

    build = Mock()

    search = Mock()

    monkeypatch.setattr(
        "app.service.build_index",
        build,
    )

    monkeypatch.setattr(
        "app.service.search_index",
        search,
    )

    with request_deadline(30):

        with pytest.raises(AppError) as error:

            service._get_rag_context(
                "Навчальне запитання",
                ["data/unsupported.md"],
                "pr19-unsupported",
            )

    assert (
        error.value.kind
        == "rag_document_unsupported"
    )

    build.assert_not_called()

    search.assert_not_called()


def test_disabled_rag_does_not_search(
    tmp_path,
    monkeypatch,
):

    service = make_service(
        tmp_path,
        enabled=False,
    )

    build = Mock()

    search = Mock()

    monkeypatch.setattr(
        "app.service.build_index",
        build,
    )

    monkeypatch.setattr(
        "app.service.search_index",
        search,
    )

    result = service._get_rag_context(
        "Що таке Git?",
        [NOTES],
        "pr19-disabled-rag",
    )

    assert result is None

    build.assert_not_called()

    search.assert_not_called()


def test_security_document_without_hits(
    tmp_path,
    monkeypatch,
):

    service = make_service(tmp_path)

    monkeypatch.setattr(
        "app.service.build_index",
        Mock(
            return_value={"chunks": []}
        ),
    )

    monkeypatch.setattr(
        "app.service.search_index",
        Mock(return_value=[]),
    )

    with request_deadline(30):

        result = service._get_rag_context(
            "Невідоме запитання",
            [SECURITY],
            "pr19-no-hits",
        )

    assert result == ""
