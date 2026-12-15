"""check_workflow_tool_pins.py catches the stale ruff== workflow copy."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_workflow_tool_pins.py"
SPEC = importlib.util.spec_from_file_location("check_workflow_tool_pins", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
check_workflow_tool_pins = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_workflow_tool_pins)


class CheckWorkflowToolPinsTests(unittest.TestCase):
    def test_accepts_workflows_without_hardcoded_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workflows = Path(tmp) / "workflows"
            workflows.mkdir()
            (workflows / "lint.yml").write_text(
                "jobs:\n"
                "  helpers:\n"
                "    steps:\n"
                '      - run: pip install "$(python3 scripts/project_requirement.py ruff)"\n'
            )
            self.assertEqual(check_workflow_tool_pins.find_hardcoded_pins(workflows), [])

    def test_rejects_the_historical_hardcoded_ruff_pin(self) -> None:
        """Reproduce the pre-fix lint.yml / coverage.yml pin that lagged pyproject."""
        with tempfile.TemporaryDirectory() as tmp:
            workflows = Path(tmp) / "workflows"
            workflows.mkdir()
            (workflows / "lint.yml").write_text(
                "jobs:\n"
                "  ci-helpers:\n"
                "    steps:\n"
                "      - name: Install Ruff\n"
                "        run: python -m pip install ruff==0.17.5\n"
            )
            errors = check_workflow_tool_pins.find_hardcoded_pins(workflows)
            self.assertEqual(len(errors), 1)
            self.assertIn("ruff==0.17.5", errors[0])
            self.assertIn("project_requirement.py ruff", errors[0])


if __name__ == "__main__":
    unittest.main()
