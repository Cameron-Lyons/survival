"""Fail when an ``unsafe`` fn or block lacks a nearby SAFETY comment.

CONTRIBUTING requires a concrete ``SAFETY:`` invariant on every ``unsafe``
block. This check encodes that rule for ``src/**/*.rs`` so the gap cannot
return as silent ``unsafe { ... }`` call sites.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
UNSAFE_FN = re.compile(r"\bunsafe\s+fn\b")
UNSAFE_BLOCK = re.compile(r"\bunsafe\s*\{")
SAFETY = re.compile(r"(?i)\bSAFETY\b|#\s*Safety\b")
LOOKBEHIND_LINES = 12


def _strip_line_comment(line: str) -> str:
    """Remove `//` comments outside of simple double-quoted spans."""
    if "//" not in line:
        return line
    in_string = False
    for i, char in enumerate(line):
        if char == '"' and (i == 0 or line[i - 1] != "\\"):
            in_string = not in_string
        elif not in_string and line[i : i + 2] == "//":
            return line[:i]
    return line


def find_missing_safety_docs(src: Path = SRC, *, root: Path = ROOT) -> list[str]:
    """Return error lines for unsafe items without a nearby SAFETY marker."""
    errors: list[str] = []
    for path in sorted(src.rglob("*.rs")):
        lines = path.read_text().splitlines()
        for lineno, raw in enumerate(lines, start=1):
            code = _strip_line_comment(raw)
            is_fn = bool(UNSAFE_FN.search(code))
            is_block = bool(UNSAFE_BLOCK.search(code))
            if not is_fn and not is_block:
                continue
            window = "\n".join(lines[max(0, lineno - LOOKBEHIND_LINES) : lineno])
            if SAFETY.search(window):
                continue
            kind = "unsafe fn" if is_fn else "unsafe block"
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                rel = path.as_posix()
            errors.append(
                f"{rel}:{lineno}: {kind} without a nearby SAFETY comment. "
                "Document the invariant with `// SAFETY: ...` above the block "
                "(or `# Safety` on an unsafe fn) as required by CONTRIBUTING.md."
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=SRC,
        help="Rust source root to scan (default: src/)",
    )
    args = parser.parse_args(argv)
    errors = find_missing_safety_docs(args.src)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("All unsafe fns/blocks under src/ have a nearby SAFETY comment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
