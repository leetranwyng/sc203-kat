"""Exercise benchmark grouping and report comparison without loading models."""

import json
import tempfile
import unittest
from pathlib import Path

from .protocol import make_row, write_rows
from .report import COMPARABILITY_KEYS, build_report


class CircularReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.output = self.parent / "bc"
        self.a_output = self.parent / "a"
        self.output.mkdir()
        self.a_output.mkdir()
        options = {"A": "red", "B": "blue"}
        reverse = {"A": "blue", "B": "red"}
        self.rows = [make_row("1", "EXAMPLE", "height_higher", "Which?", options, "A"),
                     make_row("2", "EXAMPLE-1", "height_higher", "Which?", reverse, "B"),
                     make_row("3", "EXAMPLE-flip", "height_higher", "Which?", options, "A"),
                     make_row("4", "EXAMPLE-flip-1", "height_higher", "Which?", reverse, "B")]
        self.manifest = {name: name for name in COMPARABILITY_KEYS}
        self.manifest["prompt_init"] = {"token_ids": [1, 2, 3, 4], "embedding_sha256": "abc"}
        for root in (self.output, self.a_output):
            (root / "run_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def save(self, mode, options, *, root=None, mismatch=False):
        rows = []
        for row, option in zip(self.rows, options):
            predicted = {"sample_id": row["sample_id"], "mode": mode, "prediction": option,
                         "status": "ok" if option else "error", "elapsed_s": 1.0, "optimizer_steps": 0,
                         "object_trace": [{"object_id": "one", "proposal_hash": "mismatch" if mismatch else "same",
                                           "original_grid_hash": "same"}]}
            if mode == "C":
                predicted["pre_update_prediction"] = "A"
            rows.append(predicted)
        write_rows((root or self.output) / f"predictions_{mode}.jsonl", rows)

    def test_official_circular_and_joint_flip(self):
        self.save("B", ["A", "B", "B", None])
        self.save("C", ["A", "B", "A", "B"])
        result = build_report(self.output, self.rows)
        self.assertEqual(result["modes"]["B"]["official_circular_scores"]["Overall"]["accuracy_pct"], 50)
        self.assertEqual(result["modes"]["B"]["joint_original_flip"]["both_correct"], 0)
        self.assertEqual(result["modes"]["C"]["joint_original_flip"]["both_correct"], 1)
        self.assertEqual(result["comparisons"]["C_minus_B"]["row"]["repairs"], 2)
        self.assertEqual(result["comparisons"]["C_minus_B"]["circular_group"]["repairs"], 1)
        self.assertEqual(result["comparisons"]["C_minus_C_before_update"]["row"]["repairs"], 2)
        self.assertEqual(result["modes"]["B"]["coverage_pct"], 75)

    def test_optional_a_hash_lock(self):
        self.save("B", ["A", "B", "B", None])
        self.save("C", ["A", "B", "A", "B"])
        self.save("A", ["A", "B", "B", None], root=self.a_output)
        result = build_report(self.output, self.rows, self.a_output)
        self.assertTrue(result["A_compatibility"]["compatible"])
        self.assertIn("C_minus_A", result["comparisons"])
        self.save("A", ["A", "B", "B", None], root=self.a_output, mismatch=True)
        result = build_report(self.output, self.rows, self.a_output)
        self.assertFalse(result["A_compatibility"]["compatible"])
        self.assertEqual(len(result["A_compatibility"]["hash_mismatches"]), 4)
        self.assertNotIn("C_minus_A", result["comparisons"])


if __name__ == "__main__":
    unittest.main()
