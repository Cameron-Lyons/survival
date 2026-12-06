"""Print a pinned optional dependency from pyproject.toml as name==version."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"


def pinned_requirement(name: str, *, pyproject: Path = PYPROJECT) -> str:
    """Return ``name==version`` for an optional dependency pin in pyproject.toml.

    Looks in every ``[project.optional-dependencies]`` group. The error message
    names the fix when the pin is missing or unpinned, so CI and agents do not
    invent a second version source.
    """
    data = tomllib.loads(pyproject.read_text())
    optional = data.get("project", {}).get("optional-dependencies", {})
    matches = [
        requirement
        for group in optional.values()
        for requirement in group
        if _requirement_name(requirement) == name
    ]
    if not matches:
        raise SystemExit(
            f"{pyproject}: no optional dependency named {name!r}; add "
            f"`{name}==<version>` under [project.optional-dependencies] instead of "
            "hardcoding the version in a workflow"
        )
    if len(set(matches)) > 1:
        raise SystemExit(
            f"{pyproject}: {name!r} is pinned inconsistently in optional-dependencies: "
            f"{sorted(set(matches))}"
        )
    requirement = matches[0]
    if not requirement.startswith(f"{name}=="):
        raise SystemExit(
            f"{pyproject}: {requirement!r} must be an exact pin (`{name}==<version>`) "
            "so workflows can install the project version without hardcoding it"
        )
    return requirement


def _requirement_name(requirement: str) -> str:
    """Package name from a PEP 508 requirement with a simple name==/>=/… pin."""
    for separator in ("==", ">=", "<=", "~=", "!=", ">", "<"):
        if separator in requirement:
            return requirement.split(separator, 1)[0].strip()
    return requirement.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="optional dependency name, e.g. ruff")
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=PYPROJECT,
        help="path to pyproject.toml (default: repository root)",
    )
    args = parser.parse_args(argv)
    print(pinned_requirement(args.name, pyproject=args.pyproject))
    return 0


if __name__ == "__main__":
    sys.exit(main())
