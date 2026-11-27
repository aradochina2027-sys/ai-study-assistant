
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from app.main import create_app
from app.settings import Settings


def main():
    project_root = Path(__file__).resolve().parents[1]
    output = project_root / "docs" / "openapi.json"

    with TemporaryDirectory() as directory:
        temp = Path(directory)

        settings = replace(
            Settings(),
            llm_provider="mock",
            rag_enabled=False,
            db_path=str(temp / "openapi.db"),
            log_file=str(temp / "openapi.jsonl"),
        )

        app = create_app(settings)
        schema = app.openapi()

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            schema,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    print("OpenAPI snapshot saved:", output)
    print("Routes:", len(schema.get("paths", {})))


if __name__ == "__main__":
    main()
