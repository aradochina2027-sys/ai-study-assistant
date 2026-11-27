
"""ПР20 — фіксація встановлених залежностей."""

import platform
import sys

from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parent.parent


RUNTIME = [
    "fastapi",
    "uvicorn[standard]",
    "pydantic",
    "python-dotenv",
    "httpx",
]

DEVELOPMENT = [
    "pytest",
    "playwright",
    "pip-audit",
]


def collect_dependencies(roots):
    pending = [
        Requirement(item)
        for item in roots
    ]

    visited = set()
    packages = {}

    while pending:
        requirement = pending.pop()

        name = canonicalize_name(
            requirement.name
        )

        extras = frozenset(
            requirement.extras
        )

        key = (name, extras)

        installed = distribution(
            requirement.name
        )

        if not requirement.specifier.contains(
            installed.version,
            prereleases=True,
        ):
            raise RuntimeError(
                f"Incompatible version: {name}"
            )

        if key in visited:
            continue

        visited.add(key)

        packages[name] = installed.version

        for raw in installed.requires or []:
            dependency = Requirement(raw)

            active_extras = {
                "",
                *extras,
            }

            if dependency.marker is not None:
                active = any(
                    dependency.marker.evaluate(
                        {"extra": extra}
                    )
                    for extra in active_extras
                )

                if not active:
                    continue

            pending.append(dependency)

    return packages


def write_requirements(
    filename,
    packages,
    include_runtime=False,
):
    lines = [
        "# AI Study Assistant — PR20",
        "# Exact installed dependency versions",
        f"# Python: {platform.python_version()}",
        f"# Platform: {platform.system()}",
        f"# Architecture: {platform.machine()}",
        "",
    ]

    if include_runtime:
        lines.extend([
            "-r requirements.txt",
            "",
        ])

    for name, version in sorted(
        packages.items()
    ):
        label = name

        if name == "uvicorn":
            label = "uvicorn[standard]"

        lines.append(
            f"{label}=={version}"
        )

    path = ROOT / filename

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(
        f"CREATED: {filename} "
        f"({len(packages)} packages)"
    )


def main():
    if sys.version_info[:3] != (3, 13, 5):
        raise RuntimeError(
            "Expected Python 3.13.5"
        )

    runtime = collect_dependencies(
        RUNTIME
    )

    all_packages = collect_dependencies(
        RUNTIME + DEVELOPMENT
    )

    dev_only = {
        name: version
        for name, version in all_packages.items()
        if name not in runtime
    }

    write_requirements(
        "requirements.txt",
        runtime,
    )

    write_requirements(
        "requirements-dev.txt",
        dev_only,
        include_runtime=True,
    )

    print()
    print("Runtime packages:", len(runtime))
    print("Development packages:", len(dev_only))
    print("Total packages:", len(all_packages))
    print("DEPENDENCY LOCK: COMPLETE")


if __name__ == "__main__":
    main()
