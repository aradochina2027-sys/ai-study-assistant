
import json

import pytest

from app.models import ModelOutput
from app.validation import check_output


DOCUMENT = "data/notes.md"

CONTEXT = (
    "Git: git init creates a repository. "
    "git status shows changes. "
    "Python supports lists and dictionaries."
)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "This is not JSON",
        '{"status":',
        "```json\n"
        '{"status":"ok","answer":"git init",'
        '"sources":["data/notes.md"]}'
        "\n```",
        "Answer:\n"
        '{"status":"ok","answer":"git init",'
        '"sources":["data/notes.md"]}',
        "null",
        "[]",
    ],
)
def test_rejects_malformed_output(raw):
    with pytest.raises(ValueError, match="schema"):
        check_output(
            raw,
            [DOCUMENT],
            CONTEXT,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "status": "ok",
            "answer": "git init",
        },
        {
            "status": "unknown",
            "answer": "git init",
            "sources": [DOCUMENT],
        },
        {
            "status": "ok",
            "answer": "git init",
            "sources": [DOCUMENT],
            "unexpected": True,
        },
        {
            "status": "ok",
            "answer": 123,
            "sources": [DOCUMENT],
        },
        {
            "status": "ok",
            "answer": "git init",
            "sources": DOCUMENT,
        },
    ],
)
def test_rejects_invalid_json_schema(payload):
    raw = json.dumps(payload, ensure_ascii=False)

    with pytest.raises(ValueError, match="schema"):
        check_output(
            raw,
            [DOCUMENT],
            CONTEXT,
        )


@pytest.mark.parametrize(
    "payload, expected_error",
    [
        (
            {
                "status": "ok",
                "answer": "",
                "sources": [DOCUMENT],
            },
            "answer",
        ),
        (
            {
                "status": "ok",
                "answer": "a" * 501,
                "sources": [DOCUMENT],
            },
            "answer",
        ),
        (
            {
                "status": "ok",
                "answer": "git init",
                "sources": [],
            },
            "missing evidence source",
        ),
        (
            {
                "status": "no_evidence",
                "answer": "Немає даних",
                "sources": [DOCUMENT],
            },
            "no_evidence",
        ),
        (
            {
                "status": "ok",
                "answer": "git init",
                "sources": [DOCUMENT, DOCUMENT],
            },
            "duplicate source",
        ),
        (
            {
                "status": "ok",
                "answer": "git init",
                "sources": ["secret.txt"],
            },
            "unknown source",
        ),
        (
            {
                "status": "ok",
                "answer": "2027",
                "sources": [DOCUMENT],
            },
            "numeric",
        ),
        (
            {
                "status": "ok",
                "answer": "git rebase",
                "sources": [DOCUMENT],
            },
            "command",
        ),
    ],
)
def test_rejects_unsupported_content(
    payload,
    expected_error,
):
    raw = json.dumps(payload, ensure_ascii=False)

    with pytest.raises(ValueError, match=expected_error):
        check_output(
            raw,
            [DOCUMENT],
            CONTEXT,
        )


def test_accepts_valid_answer():
    raw = json.dumps(
        {
            "status": "ok",
            "answer": "Use git init.",
            "sources": [DOCUMENT],
        }
    )

    result = check_output(
        raw,
        [DOCUMENT],
        CONTEXT,
    )

    assert isinstance(result, ModelOutput)
    assert result.status == "ok"
    assert result.sources == [DOCUMENT]


def test_accepts_no_evidence():
    raw = json.dumps(
        {
            "status": "no_evidence",
            "answer": "Інформації немає.",
            "sources": [],
        },
        ensure_ascii=False,
    )

    result = check_output(
        raw,
        [DOCUMENT],
        CONTEXT,
    )

    assert result.status == "no_evidence"
    assert result.sources == []
