"""check_package_fixtures.py catches an include_str fixture missing from Cargo.toml."""

from __future__ import annotations

import importlib.util
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_package_fixtures.py"
SPEC = importlib.util.spec_from_file_location("check_package_fixtures", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
check_package_fixtures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_package_fixtures)


class CheckPackageFixturesTests(unittest.TestCase):
    def test_repo_allowlist_covers_current_embeds(self) -> None:
        self.assertEqual(check_package_fixtures.find_missing_allowlist_entries(), [])

    def test_rejects_historical_missing_python_fixture_allowlist_entry(self) -> None:
        """Reproduce forgetting to add a python/tests/fixtures JSON to Cargo.toml include."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            fixture_dir = root / "python" / "tests" / "fixtures"
            fixture_dir.mkdir(parents=True)
            fixture = fixture_dir / "aj_mean_infinite_reference.json"
            fixture.write_text("{}\n")
            (root / "tests" / "aj_mean_infinite.rs").write_text(
                textwrap.dedent(
                    """\
                    fn load() {
                        let _ = include_str!(
                            "../python/tests/fixtures/aj_mean_infinite_reference.json"
                        );
                    }
                    """
                )
            )
            cargo = root / "Cargo.toml"
            cargo.write_text(
                textwrap.dedent(
                    """\
                    [package]
                    name = "survival"
                    version = "0.0.0"
                    include = [
                      "/src/**",
                      "/tests/**",
                    ]
                    """
                )
            )
            errors = check_package_fixtures.find_missing_allowlist_entries(
                root=root, cargo_toml=cargo, rust_roots=(root / "src", root / "tests")
            )
            self.assertEqual(len(errors), 1)
            self.assertIn("aj_mean_infinite_reference.json", errors[0])
            self.assertIn("[package].include", errors[0])
            self.assertIn("Add `/python/tests/fixtures/aj_mean_infinite_reference.json`", errors[0])


if __name__ == "__main__":
    unittest.main()
