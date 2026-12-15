"""check_unsafe_safety.py catches undocumented unsafe blocks and fns."""

from __future__ import annotations

import importlib.util
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_unsafe_safety.py"
SPEC = importlib.util.spec_from_file_location("check_unsafe_safety", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
check_unsafe_safety = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_unsafe_safety)


class CheckUnsafeSafetyTests(unittest.TestCase):
    def test_repo_src_documents_every_unsafe_item(self) -> None:
        self.assertEqual(check_unsafe_safety.find_missing_safety_docs(), [])

    def test_rejects_the_historical_undocumented_readonly_view_pattern(self) -> None:
        """Reproduce the pre-fix NumPy getter pattern with no SAFETY comments."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "numpy_utils.rs").write_text(
                textwrap.dedent(
                    """\
                    pub(crate) unsafe fn readonly_view<'py>(
                        array: &Array,
                        owner: &Bound<'py, PyAny>,
                    ) -> Bound<'py, PyArray> {
                        let view = unsafe { PyArray::borrow_from_array(array, owner.clone()) };
                        view
                    }

                    fn values_array<'py>(this: &Bound<'py, Self>) -> Bound<'py, PyArray> {
                        unsafe { readonly_view(&this.get().values, this.as_any()) }
                    }
                    """
                )
            )
            errors = check_unsafe_safety.find_missing_safety_docs(src, root=Path(tmp))
            self.assertGreaterEqual(len(errors), 2)
            self.assertTrue(any("unsafe fn" in error for error in errors))
            self.assertTrue(any("unsafe block" in error for error in errors))
            self.assertTrue(any("SAFETY comment" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
