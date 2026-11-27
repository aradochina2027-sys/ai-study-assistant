
"""PR20 - reproducible RAG index initialization."""

from app.rag.index import build_index
from app.readiness import rag_index_ready
from app.settings import load_settings


def main():
    settings = load_settings()

    if not settings.rag_enabled:
        print("RAG: DISABLED")
        return

    index = build_index(
        document_path="data/notes.md",
        index_path=settings.rag_index_path,
        model=settings.rag_embedding_model,
        max_chars=900,
        overlap_chars=120,
    )

    if not rag_index_ready(settings):
        raise RuntimeError(
            "RAG index validation failed"
        )

    print("RAG INDEX: READY")
    print("Model:", index["embedding_model"])
    print("Chunks:", len(index["chunks"]))
    print("Dimensions:", index["dimensions"])
    print("Document SHA256:", index["document_sha256"])
    print("INITIALIZATION: COMPLETE")


if __name__ == "__main__":
    main()
