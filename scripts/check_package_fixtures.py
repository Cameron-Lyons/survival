"""Fail when Rust embeds a fixture that Cargo.toml package.include omits.

``cargo package`` only ships paths listed under ``[package].include``. Rust
tests that ``include_str!`` / ``include_bytes!`` a file outside ``src/`` or
``tests/`` must list that file (or a covering glob) there, or the packaged
crate tests fail late in CI. This check names the missing allowlist entry up
front.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CARGO_TOML = ROOT / "Cargo.toml"
RUST_ROOTS = (ROOT / "src", ROOT / "tests", ROOT / "benches")
INCLUDE_MACRO = re.compile(
    r"include_(?:str|bytes)!\s*\(\s*(?P<body>concat!\s*\((?P<concat>[^;]*?)\)|\"(?P<path>[^\"]+)\")\s*\)",
    re.S,
)
STRING_LITERAL = re.compile(r"\"([^\"]*)\"")
# Paths under these package-relative prefixes are covered by the usual src/tests globs.
COVERED_PREFIXES = ("src/", "tests/")


def _cargo_includes(cargo_toml: Path = CARGO_TOML) -> list[str]:
    data = tomllib.loads(cargo_toml.read_text())
    includes = data.get("package", {}).get("include")
    if not includes:
        raise SystemExit(
            f"{cargo_toml}: [package].include is missing; cannot check fixture allowlist"
        )
    return [item.lstrip("/") for item in includes]


def _include_matches(relative: str, patterns: list[str]) -> bool:
    path = PurePosixPath(relative)
    for pattern in patterns:
        if any(part == "**" for part in PurePosixPath(pattern).parts):
            # pathlib match does not treat ** as recursive; approximate for /src/**
            if pattern.endswith("/**"):
                prefix = pattern[: -len("/**")]
                if relative == prefix or relative.startswith(prefix + "/"):
                    return True
            continue
        if path.match(pattern) or PurePosixPath(path.name).match(pattern):
            return True
        # Exact file entries.
        if relative == pattern:
            return True
    return False


def _embedded_paths(rust_file: Path) -> list[str]:
    text = rust_file.read_text()
    found: list[str] = []
    for match in INCLUDE_MACRO.finditer(text):
        if match.group("path") is not None:
            found.append(match.group("path"))
            continue
        parts = STRING_LITERAL.findall(match.group("concat") or "")
        if parts:
            found.append("".join(parts))
    return found


def find_missing_allowlist_entries(
    *,
    root: Path = ROOT,
    cargo_toml: Path | None = None,
    rust_roots: tuple[Path, ...] | None = None,
) -> list[str]:
    """Return error lines for embedded fixtures missing from package.include."""
    cargo_toml = cargo_toml or root / "Cargo.toml"
    rust_roots = rust_roots or tuple(root / name for name in ("src", "tests", "benches"))
    patterns = _cargo_includes(cargo_toml)
    errors: list[str] = []
    for rust_root in rust_roots:
        if not rust_root.exists():
            continue
        for rust_file in sorted(rust_root.rglob("*.rs")):
            for embedded in _embedded_paths(rust_file):
                resolved = (rust_file.parent / embedded).resolve()
                try:
                    relative = resolved.relative_to(root.resolve()).as_posix()
                except ValueError:
                    errors.append(
                        f"{rust_file.relative_to(root)}: embeds {embedded!r} outside the crate; "
                        "use a path under the repository"
                    )
                    continue
                if relative.startswith(COVERED_PREFIXES):
                    continue
                if _include_matches(relative, patterns):
                    continue
                cargo_label = (
                    cargo_toml.relative_to(root) if cargo_toml.is_relative_to(root) else cargo_toml
                )
                errors.append(
                    f"{rust_file.relative_to(root).as_posix()}: embeds {relative} "
                    f"via include_str!/include_bytes!, but it is not in {cargo_label} "
                    f"[package].include. Add `/{relative}` "
                    "(or a covering glob) to the allowlist."
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    errors = find_missing_allowlist_entries()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        "All Rust include_str!/include_bytes! fixtures outside src/ and tests/ "
        "are listed in Cargo.toml [package].include"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
