"""Fail when GitHub workflows hardcode tool versions that pyproject.toml owns.

Dependabot bumps pins under [project.optional-dependencies], but a second
``ruff==…`` (or ``ty==…``) copy in ``.github/workflows`` drifts and becomes a
stale CI pin. Workflows must install those tools through
``scripts/project_requirement.py`` or ``uv sync`` against pyproject.toml.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PROJECT_MANAGED = ("ruff", "ty")
HARDCODED_PIN = re.compile(
    r"(?P<name>" + "|".join(map(re.escape, PROJECT_MANAGED)) + r")==(?P<version>[0-9][^\"'\s]*)"
)


def find_hardcoded_pins(workflows: Path = WORKFLOWS) -> list[str]:
    """Return error lines for hardcoded project-managed tool pins in workflows."""
    errors: list[str] = []
    for path in sorted(workflows.glob("*.yml")):
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            for match in HARDCODED_PIN.finditer(line):
                name = match.group("name")
                errors.append(
                    f"{path.as_posix()}:{lineno}: hardcoded {name}=="
                    f"{match.group('version')}. Install via "
                    f"`python3 scripts/project_requirement.py {name}` or "
                    "`uv sync` against pyproject.toml so Dependabot bumps cannot drift."
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflows",
        type=Path,
        default=WORKFLOWS,
        help="workflow directory to scan (default: .github/workflows)",
    )
    args = parser.parse_args(argv)
    errors = find_hardcoded_pins(args.workflows)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        "No hardcoded "
        + "/".join(PROJECT_MANAGED)
        + " pins in workflows; versions come from pyproject.toml"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
