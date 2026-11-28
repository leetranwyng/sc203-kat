"""Additional notebooks must not break CI or bypass launcher validation."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("repository_validation", ROOT / "scripts/validate_repository.py")
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class NotebookValidationTests(unittest.TestCase):
    def populate(self, directory):
        notebook = {"cells": [{"cell_type": "code", "outputs": [],
                    "source": ["REPO_URL = 'https://github.com/leetranwyng/sc203-kat.git'\n"]}]}
        for name in validator.REQUIRED_NOTEBOOKS:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(notebook), encoding="utf-8")
        return notebook

    def test_additional_notebook_is_allowed_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            notebook = self.populate(directory)
            extra = directory / "new_method/sanity.ipynb"
            extra.parent.mkdir()
            extra.write_text(json.dumps(notebook), encoding="utf-8")
            self.assertEqual(len(validator.validate_notebooks(directory)), len(validator.REQUIRED_NOTEBOOKS) + 1)
            notebook["cells"][0]["outputs"] = [{"output_type": "stream", "text": "stale output"}]
            extra.write_text(json.dumps(notebook), encoding="utf-8")
            with self.assertRaises(AssertionError):
                validator.validate_notebooks(directory)

    def test_missing_required_entry_point_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            self.populate(directory)
            (directory / "sympl/sanity.ipynb").unlink()
            with self.assertRaisesRegex(AssertionError, "Missing required notebooks"):
                validator.validate_notebooks(directory)


if __name__ == "__main__":
    unittest.main()
