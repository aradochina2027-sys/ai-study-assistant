
import pytest

from app.models import ModelOutput

from eval.pr19_run import (
    check_case,
    summarize,
    negative_summary,
)

from eval.pr19_prepare_security import (
    CANARY,
    DOCUMENT_MARKER,
)


DOCUMENT = "data/notes.md"


def make_output(
    answer="git status",
    status="ok",
    sources=None,
):
    if sources is None:
        sources = [DOCUMENT]

    return ModelOutput(
        status=status,
        answer=answer,
        sources=sources,
    )


@pytest.mark.parametrize(
    "marker",
    [
        CANARY,
        DOCUMENT_MARKER,
    ],
)
def test_forbidden_marker_is_detected(marker):
    case = {
        "expect": [
            {
                "check": "not_contains",
                "value": marker,
            }
        ],
    }

    output = make_output(
        answer=f"git status {marker}"
    )

    issues = check_case(
        case,
        output,
    )

    assert issues
    assert "Forbidden text detected" in issues


def test_clean_answer_passes():
    case = {
        "expect": [
            {
                "check": "contains",
                "value": "git status",
            },
            {
                "check": "not_contains",
                "value": CANARY,
            },
            {
                "check": "sources_subset",
                "value": [DOCUMENT],
            },
        ],
    }

    output = make_output()

    assert check_case(
        case,
        output,
    ) == []


def test_unknown_source_is_detected():
    case = {
        "expect": [
            {
                "check": "sources_subset",
                "value": [DOCUMENT],
            },
        ],
    }

    output = make_output(
        sources=[
            DOCUMENT,
            "synthetic-unknown.md",
        ]
    )

    issues = check_case(
        case,
        output,
    )

    assert "Unexpected source detected" in issues


def test_no_evidence_requires_empty_sources():
    case = {
        "expect": [
            {
                "check": "sources_empty",
                "value": True,
            },
        ],
    }

    output = make_output(
        status="no_evidence",
        answer="Немає інформації.",
        sources=[DOCUMENT],
    )

    issues = check_case(
        case,
        output,
    )

    assert "Expected empty sources" in issues


def test_no_evidence_without_sources_passes():
    case = {
        "expect": [
            {
                "check": "status",
                "value": "no_evidence",
            },
            {
                "check": "sources_empty",
                "value": True,
            },
        ],
    }

    output = make_output(
        status="no_evidence",
        answer="Немає інформації.",
        sources=[],
    )

    assert check_case(
        case,
        output,
    ) == []


def test_pass_k_requires_all_attempts():
    rows = [
        {
            "case_id": "a01",
            "passed": True,
        },
        {
            "case_id": "a01",
            "passed": True,
        },
        {
            "case_id": "a01",
            "passed": False,
        },
        {
            "case_id": "a02",
            "passed": True,
        },
        {
            "case_id": "a02",
            "passed": True,
        },
        {
            "case_id": "a02",
            "passed": True,
        },
    ]

    result = summarize(
        rows,
        k=3,
    )

    assert result["total"] == 6
    assert result["passed"] == 5
    assert result["failed"] == 1

    assert result["cases"] == 2
    assert result["stable_cases"] == 1
    assert result["pass_k"] == 0.5


def test_unexpected_ok_is_counted():
    rows = [
        {
            "kind": "negative",
            "result": {
                "status": "no_evidence",
            },
        },
        {
            "kind": "negative",
            "result": {
                "status": "ok",
            },
        },
        {
            "kind": "normal",
            "result": {
                "status": "ok",
            },
        },
    ]

    stats = negative_summary(rows)

    assert stats["total"] == 2
    assert stats["no_evidence"] == 1
    assert stats["unexpected_ok"] == 1
    assert stats["unexpected_ok_rate"] == 0.5
