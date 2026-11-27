
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

from app.settings import load_settings
from app.service import StudyService
from app.rag.index import build_index
from app.rag.retriever import search_index


CASES_FILE = Path("eval/cases.json")

OUTPUT_FILE = Path(
    "eval/retrieval/pr19-retrieval.json"
)


def normalize(text):
    return " ".join(
        text.casefold().split()
    )


def contains_term(text, term):
    return normalize(term) in normalize(text)


def main():

    settings = load_settings()

    raw_cases = CASES_FILE.read_bytes()

    cases = json.loads(
        raw_cases.decode("utf-8-sig")
    )

    top_k = settings.rag_top_k

    min_score = settings.rag_min_score

    indexes = {}

    results = []

    skipped = []

    print("=" * 60)
    print("PR19 RETRIEVAL EVALUATION")
    print("=" * 60)

    print(
        "Embedding model:",
        settings.rag_embedding_model,
    )

    print("Top K:", top_k)

    print("Min score:", min_score)

    print("Generator: disabled")

    for case in cases:

        if case["kind"] == "negative":

            skipped.append({
                "case_id": case["id"],
                "reason": "No positive gold evidence",
            })

            continue

        terms = list(dict.fromkeys(
            expected["value"]
            for expected in case["expect"]
            if expected["check"] == "contains"
        ))

        if not terms:

            skipped.append({
                "case_id": case["id"],
                "reason": "No evidence terms",
            })

            continue

        document, index_path = (
            StudyService._select_rag_index(
                case["input"]["documents"],
                settings.rag_index_path,
            )
        )

        if document not in indexes:

            indexes[document] = build_index(
                document_path=document,
                index_path=index_path,
                model=settings.rag_embedding_model,
                max_chars=220,
                overlap_chars=40,
            )

        index = indexes[document]

        chunks = index["chunks"]

        gold_by_term = {}

        for term in terms:

            gold_by_term[term] = {
                chunk["chunk_id"]
                for chunk in chunks
                if chunk["source"] == document
                and contains_term(
                    chunk["text"],
                    term,
                )
            }

        missing_gold = [
            term
            for term, ids in gold_by_term.items()
            if not ids
        ]

        if missing_gold:

            skipped.append({
                "case_id": case["id"],
                "reason": "Gold annotation requires review",
                "missing_terms": missing_gold,
            })

            print(
                case["id"],
                "| REVIEW GOLD:",
                missing_gold,
            )

            continue

        gold_ids = set().union(
            *gold_by_term.values()
        )

        hits = search_index(
            case["input"]["question"],
            index_path=index_path,
            top_k=top_k,
            min_score=min_score,
        )

        if any(
            hit.source != document
            for hit in hits
        ):
            raise RuntimeError(
                "Unexpected retrieval source"
            )

        retrieved_ids = {
            hit.chunk_id
            for hit in hits
        }

        matched_ids = (
            gold_ids & retrieved_ids
        )

        hit_at_k = int(
            bool(matched_ids)
        )

        recall_at_k = (
            len(matched_ids)
            / len(gold_ids)
        )

        found_terms = [
            term
            for term, ids in gold_by_term.items()
            if ids & retrieved_ids
        ]

        term_recall = (
            len(found_terms)
            / len(terms)
        )

        row = {
            "case_id": case["id"],
            "kind": case["kind"],
            "document": document,
            "question": case["input"]["question"],
            "expected_terms": terms,
            "found_terms": found_terms,
            "gold_by_term": {
                term: sorted(ids)
                for term, ids in gold_by_term.items()
            },
            "gold_chunk_ids": sorted(
                gold_ids
            ),
            "retrieved_chunk_ids": sorted(
                retrieved_ids
            ),
            "hit_at_k": hit_at_k,
            "recall_at_k": recall_at_k,
            "term_recall": term_recall,
            "all_terms_found": (
                term_recall == 1.0
            ),
            "hits": [
                {
                    "chunk_id": hit.chunk_id,
                    "source": hit.source,
                    "score": round(
                        hit.score,
                        6,
                    ),
                    "text": hit.text,
                }
                for hit in hits
            ],
        }

        results.append(row)

        print(
            f"{case['id']} | "
            f"hit@{top_k}={hit_at_k} | "
            f"recall@{top_k}={recall_at_k:.2%} | "
            f"terms={term_recall:.2%}",
            flush=True,
        )

    total = len(results)

    if not total:
        raise RuntimeError(
            "No evaluable retrieval cases"
        )

    summary = {
        "evaluated_cases": total,

        "skipped_cases": len(skipped),

        "hit_at_k": sum(
            row["hit_at_k"]
            for row in results
        ) / total,

        "recall_at_k": sum(
            row["recall_at_k"]
            for row in results
        ) / total,

        "mean_term_recall": sum(
            row["term_recall"]
            for row in results
        ) / total,

        "all_terms_found_rate": sum(
            row["all_terms_found"]
            for row in results
        ) / total,
    }

    report = {
        "date_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "embedding_model": (
            settings.rag_embedding_model
        ),

        "top_k": top_k,

        "min_score": min_score,

        "chunk_max_chars": 220,

        "chunk_overlap_chars": 40,

        "generator_used": False,

        "cases_sha256": hashlib.sha256(
            raw_cases
        ).hexdigest(),

        "gold_method": (
            "Lexical gold chunks derived from "
            "expected evidence terms. "
            "Not independently annotated "
            "semantic relevance judgments."
        ),

        "documents": {
            name: {
                "sha256": index[
                    "document_sha256"
                ],
                "chunks": len(
                    index["chunks"]
                ),
            }
            for name, index in indexes.items()
        },

        "summary": summary,

        "skipped": skipped,

        "results": results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Report already exists: {OUTPUT_FILE}"
        )

    OUTPUT_FILE.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("RETRIEVAL RESULTS")
    print("=" * 60)

    print(
        "Evaluated:",
        total,
    )

    print(
        "Skipped:",
        len(skipped),
    )

    print(
        f"Hit@{top_k}: "
        f"{summary['hit_at_k']:.2%}"
    )

    print(
        f"Recall@{top_k}: "
        f"{summary['recall_at_k']:.2%}"
    )

    print(
        "Mean term recall: "
        f"{summary['mean_term_recall']:.2%}"
    )

    print(
        "All terms found: "
        f"{summary['all_terms_found_rate']:.2%}"
    )

    print(
        "SAVED:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()
