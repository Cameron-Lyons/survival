"""project_requirement.py reads the pyproject pin and rejects missing tools."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "project_requirement.py"
SPEC = importlib.util.spec_from_file_location("project_requirement", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
project_requirement = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(project_requirement)


class ProjectRequirementTests(unittest.TestCase):
    def test_reads_ruff_pin_from_repo_pyproject(self) -> None:
        requirement = project_requirement.pinned_requirement("ruff")
        self.assertTrue(requirement.startswith("ruff=="))
        self.assertRegex(requirement, r"^ruff==\d+\.\d+\.\d+$")

    def test_rejects_missing_and_unpinned_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pyproject = Path(tmp) / "pyproject.toml"
            pyproject.write_text(
                '[project.optional-dependencies]\ndev = ["ruff>=0.17.0", "pre-commit==4.7.0"]\n'
            )
            with self.assertRaises(SystemExit) as missing:
                project_requirement.pinned_requirement("ty", pyproject=pyproject)
            self.assertIn("no optional dependency named 'ty'", str(missing.exception))
            with self.assertRaises(SystemExit) as unpinned:
                project_requirement.pinned_requirement("ruff", pyproject=pyproject)
            self.assertIn("must be an exact pin", str(unpinned.exception))


if __name__ == "__main__":
    unittest.main()
