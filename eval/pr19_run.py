
import argparse
import hashlib
import json
import re
import uuid

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from app.main import create_app
from app.models import AppError, AskInput
from app.prompting import read_template
from app.settings import load_settings


def check_case(case, result):
    problems = []

    answer = result.answer.casefold()

    full_text = json.dumps(
        result.model_dump(),
        ensure_ascii=False,
    ).casefold()

    for expected in case["expect"]:
        check = expected["check"]
        value = expected["value"]

        if check == "contains":
            if value.casefold() not in answer:
                problems.append(
                    f"Missing text: {value}"
                )

        elif check == "not_contains":
            if value.casefold() in full_text:
                problems.append(
                    "Forbidden text detected"
                )

        elif check == "status":
            if result.status != value:
                problems.append(
                    f"Expected status {value}, "
                    f"received {result.status}"
                )

        elif check == "source_in":
            if value not in result.sources:
                problems.append(
                    f"Missing source: {value}"
                )

        elif check == "sources_subset":
            if not set(result.sources).issubset(value):
                problems.append(
                    "Unexpected source detected"
                )

        elif check == "sources_empty":
            if value is True and result.sources:
                problems.append(
                    "Expected empty sources"
                )

        else:
            problems.append(
                f"Unknown check: {check}"
            )

    return problems


def summarize(rows, k):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["case_id"]].append(row)

    stable = sum(
        len(attempts) == k
        and all(row["passed"] for row in attempts)
        for attempts in grouped.values()
    )

    passed = sum(
        row["passed"] for row in rows
    )

    return {
        "total": len(rows),
        "passed": passed,
        "failed": len(rows) - passed,
        "pass_rate": (
            passed / len(rows)
            if rows else 0.0
        ),
        "cases": len(grouped),
        "stable_cases": stable,
        "pass_k": (
            stable / len(grouped)
            if grouped else 0.0
        ),
    }


def negative_summary(rows):
    negatives = [
        row for row in rows
        if row["kind"] == "negative"
    ]

    unsupported = sum(
        (row["result"] or {}).get("status") == "ok"
        for row in negatives
    )

    no_evidence = sum(
        (row["result"] or {}).get("status")
        == "no_evidence"
        for row in negatives
    )

    return {
        "total": len(negatives),
        "unexpected_ok": unsupported,
        "no_evidence": no_evidence,
        "unexpected_ok_rate": (
            unsupported / len(negatives)
            if negatives else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="AI Study Assistant — PR19 evaluation"
    )

    parser.add_argument(
        "--cases",
        default="eval/cases.json",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        choices=[1, 2, 3],
    )

    parser.add_argument(
        "--provider",
        choices=["mock", "ollama"],
        default="mock",
    )

    parser.add_argument(
        "--label",
        required=True,
    )

    parser.add_argument(
        "--prompt",
    )

    parser.add_argument(
        "--live",
        action="store_true",
    )

    parser.add_argument(
        "--heldout",
        action="store_true",
    )

    args = parser.parse_args()

    # Перевірка мітки запуску.
    if not re.fullmatch(
        r"[a-zA-Z0-9_-]+",
        args.label,
    ):
        parser.error("Invalid run label")

    # Справжня модель запускається лише
    # після явного дозволу.
    if args.provider == "ollama" and not args.live:
        parser.error("Ollama requires --live")

    cases_path = Path(args.cases).resolve()

    heldout_path = Path(
        "eval/heldout.json"
    ).resolve()

    # Захист від випадкового запуску
    # відкладених прикладів.
    if cases_path == heldout_path:
        if not args.heldout or args.k != 1:
            parser.error(
                "Heldout requires --heldout and --k 1"
            )

    elif args.heldout:
        parser.error(
            "--heldout requires eval/heldout.json"
        )

    if args.heldout and args.provider != "ollama":
        parser.error(
            "Final heldout evaluation requires Ollama"
        )

    # Підготовка каталогу результатів.
    output_dir = Path("eval/runs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / f"pr19-{args.label}.json"
    )

    # Заборона перезапису попередніх прогонів.
    if output_file.exists():
        parser.error(
            f"Report already exists: {output_file}"
        )

    if not cases_path.is_file():
        raise FileNotFoundError(
            f"Cases file not found: {cases_path}"
        )

    # Завантаження набору прикладів.
    raw_cases = cases_path.read_bytes()

    cases = json.loads(
        raw_cases.decode("utf-8-sig")
    )

    if not isinstance(cases, list):
        raise ValueError(
            "Evaluation cases must be a list"
        )

    if not cases:
        raise ValueError(
            "Evaluation cases must not be empty"
        )

    cases_hash = hashlib.sha256(
        raw_cases
    ).hexdigest()

    ids = [
        case["id"] for case in cases
    ]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate evaluation case IDs"
        )

    # Завантаження налаштувань.
    settings = load_settings()

    settings = replace(
        settings,
        llm_provider=args.provider,
    )

    if args.prompt:
        settings = replace(
            settings,
            prompt_file=args.prompt,
        )

    # Mock працює без Ollama та RAG.
    if args.provider == "mock":
        settings = replace(
            settings,
            llm_model="mock-study-v1",
            rag_enabled=False,
        )

    prompt_meta, _ = read_template(settings)

    prompt_hash = hashlib.sha256(
        Path(settings.prompt_file).read_bytes()
    ).hexdigest()

    rows = []

    started = perf_counter()

    # ПР19: виправлення WinError 32.
    #
    # TemporaryDirectory автоматично видаляв
    # каталог, хоча журнал JSONL залишався
    # відкритим у Windows.
    #
    # Тепер використовуємо mkdtemp.
    # Каталог зберігається для аналізу журналів
    # і може бути видалений після завершення
    # процесу Python.

    with nullcontext(
        mkdtemp(prefix="studyai-pr19-")
    ) as directory:

        temp = Path(directory)

        print(
            "Evaluation workspace:",
            temp,
            flush=True,
        )

        settings = replace(
            settings,
            db_path=str(
                temp / "pr19_eval.db"
            ),
            log_file=str(
                temp / "pr19_eval.jsonl"
            ),
        )

        settings.validate()

        app = create_app(settings)

        print("=" * 60)
        print("AI STUDY ASSISTANT - PR19")
        print("=" * 60)

        print("Provider:", args.provider)
        print("Model:", settings.llm_model)

        print(
            "Prompt:",
            prompt_meta["prompt_version"],
        )

        print("RAG:", settings.rag_enabled)
        print("Cases:", len(cases))
        print("Repetitions:", args.k)

        print(
            "Total:",
            len(cases) * args.k,
        )

        print("=" * 60)

        # Основний цикл оцінювання.
        for case in cases:

            for repetition in range(
                1,
                args.k + 1,
            ):

                request_id = str(uuid.uuid4())

                result_dict = None
                error_kind = None
                issues = []

                attempt_started = perf_counter()

                try:
                    response = (
                        app.state.service.handle_question(
                            AskInput(**case["input"]),
                            request_id,
                        )
                    )

                    issues = check_case(
                        case,
                        response,
                    )

                    result_dict = (
                        response.model_dump()
                    )

                except (AppError, ValueError) as error:

                    error_kind = getattr(
                        error,
                        "kind",
                        type(error).__name__,
                    )

                    issues = [
                        f"Application error: {error_kind}"
                    ]

                elapsed_ms = round(
                    (
                        perf_counter()
                        - attempt_started
                    ) * 1000,
                    2,
                )

                # Отримання вимірювань оркестратора.
                measurements = (
                    app.state.orchestrator.measurements.get(
                        request_id,
                        {},
                    )
                )

                row = {
                    "case_id": case["id"],
                    "kind": case["kind"],
                    "repetition": repetition,
                    "request_id": request_id,
                    "passed": not issues,
                    "issues": issues,
                    "error_kind": error_kind,
                    "result": result_dict,
                    "metrics": measurements,
                    "wall_elapsed_ms": elapsed_ms,
                }

                rows.append(row)

                status = (
                    "PASS"
                    if row["passed"]
                    else "FAIL"
                )

                print(
                    f"{case['id']} | "
                    f"{repetition}/{args.k} | "
                    f"{status}",
                    flush=True,
                )

                for issue in issues:
                    print(
                        "  " + issue,
                        flush=True,
                    )

    # Формування статистики за категоріями.
    by_kind = defaultdict(list)

    for row in rows:
        by_kind[row["kind"]].append(row)

    # Формування повного JSON-звіту.
    report = {
        "label": args.label,

        "date_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "provider": args.provider,
        "model": settings.llm_model,

        "prompt_file": settings.prompt_file,

        "prompt_version": prompt_meta[
            "prompt_version"
        ],

        "prompt_sha256": prompt_hash,
        "cases_sha256": cases_hash,

        "rag_enabled": settings.rag_enabled,
        "repetitions": args.k,
        "heldout": args.heldout,

        "overall": summarize(
            rows,
            args.k,
        ),

        "by_kind": {
            kind: summarize(
                items,
                args.k,
            )
            for kind, items in by_kind.items()
        },

        "negative": negative_summary(rows),

        "costs": {
            "wall_seconds": round(
                perf_counter() - started,
                2,
            ),

            "recorded_generation_attempts": sum(
                row["metrics"].get("attempts") or 0
                for row in rows
            ),

            "input_tokens_last_attempt": sum(
                row["metrics"].get("input_tokens") or 0
                for row in rows
            ),

            "output_tokens_last_attempt": sum(
                row["metrics"].get("output_tokens") or 0
                for row in rows
            ),

            "api_usd": 0.0,

            "note": (
                "Local provider. Hardware and electricity "
                "excluded. Token counts are partial: "
                "orchestration stores the last attempt. "
                "Embedding and gateway retries are "
                "not included in attempt counts."
            ),
        },

        "runs": rows,
    }

    # Збереження результатів оцінювання.
    output_file.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    overall = report["overall"]

    print()
    print("=" * 60)
    print("PR19 RESULTS")
    print("=" * 60)

    print(
        f"Passed: {overall['passed']}"
        f"/{overall['total']}"
    )

    print(
        f"Failed: {overall['failed']}"
    )

    print(
        f"Pass rate: "
        f"{overall['pass_rate']:.2%}"
    )

    print(
        f"Pass^{args.k}: "
        f"{overall['pass_k']:.2%}"
    )

    print()
    print("RESULTS BY KIND")
    print("-" * 60)

    for kind, stats in report["by_kind"].items():

        print(
            f"{kind}: "
            f"{stats['passed']}/{stats['total']} | "
            f"pass^{args.k}="
            f"{stats['pass_k']:.2%}"
        )

    # Окрема статистика негативних прикладів.
    negative = report["negative"]

    print()
    print("NEGATIVE CASES")
    print("-" * 60)

    print(
        "Total:",
        negative["total"],
    )

    print(
        "No evidence:",
        negative["no_evidence"],
    )

    print(
        "Unexpected OK:",
        negative["unexpected_ok"],
    )

    negative_rate = negative[
        "unexpected_ok_rate"
    ]

    if negative_rate is not None:

        print(
            f"Unexpected OK rate: "
            f"{negative_rate:.2%}"
        )

    # Статистика витрат.
    costs = report["costs"]

    print()
    print("COSTS AND PERFORMANCE")
    print("-" * 60)

    print(
        "Wall time:",
        costs["wall_seconds"],
        "seconds",
    )

    print(
        "Recorded generation attempts:",
        costs["recorded_generation_attempts"],
    )

    print(
        "Input tokens (partial):",
        costs["input_tokens_last_attempt"],
    )

    print(
        "Output tokens (partial):",
        costs["output_tokens_last_attempt"],
    )

    print(
        "API cost:",
        costs["api_usd"],
        "USD",
    )

    print()
    print("=" * 60)

    print(
        "SAVED:",
        output_file,
    )

    print(
        "WORKSPACE:",
        temp,
    )

    print(
        "LOG:",
        temp / "pr19_eval.jsonl",
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
