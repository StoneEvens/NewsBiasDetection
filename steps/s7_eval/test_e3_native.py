import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from common.frames import FRAME_NAMES
from steps.s7_eval.e3_checks import frame_agreement
from steps.s7_eval.run import main


class FrameAgreementTests(unittest.TestCase):
    @staticmethod
    def sample():
        first = FRAME_NAMES[0]
        absent = dict.fromkeys(FRAME_NAMES, 0)
        return [
            {"article_id": "a", "votes": {"gpt": {**absent, first: 2}, "gemma": {**absent, first: 2}}},
            {"article_id": "b", "votes": {"gpt": {**absent, first: 3}, "gemma": {**absent, first: 1}}},
            {"article_id": "c", "votes": None},
        ]

    def test_pooled_alpha_keeps_all_frames_including_constant_ones(self):
        result = frame_agreement(self.sample())
        first = result["per_frame"][FRAME_NAMES[0]]
        self.assertEqual((result["paired_articles"], result["excluded_articles"]), (2, 1))
        self.assertEqual(first["pair_counts"], {"00": 0, "01": 1, "10": 0, "11": 1})
        self.assertAlmostEqual(first["alpha"], 0.0)
        self.assertIsNone(result["per_frame"][FRAME_NAMES[1]]["alpha"])
        self.assertEqual(result["overall"]["n"], 28)
        self.assertAlmostEqual(result["overall"]["alpha"], 1 - 55 / 159)
        self.assertEqual(result["exact_set_agreement_rate"], 0.5)

    def test_cli_reads_s4_jsonl_and_writes_direct_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "s4_frames_llm_v2.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in self.sample()), encoding="utf-8-sig")
            output = root / "output" / "s7"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["E3", "--input", str(source), "--output-dir", str(output)]), 0)
            summary = json.loads((output / "s7_e3_result_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(summary, frame_agreement(self.sample()))
            metrics = (output / "s7_e3_metrics_v1.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(metrics), 15)
            self.assertEqual(len(list(output.glob("runs/*_E3.csv"))), 1)

    def test_duplicate_articles_fail_validation(self):
        row = self.sample()[0]
        with self.assertRaisesRegex(ValueError, "article_id 重複"):
            frame_agreement([row, row])

    def test_cli_compares_original_strengths_with_both_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "frames.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in self.sample()), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["E3", "--strength-agreement", "--input", str(source),
                                       "--output-dir", folder]), 0)
            result = json.loads((root / "s7_e3_result_v1.json").read_text(encoding="utf-8"))
            self.assertEqual((result["matrix_rows"], result["matrix_columns"]), ("gemma", "gpt"))
            self.assertEqual((result["paired_articles"], result["excluded_articles"]), (2, 1))
            first = result["per_frame"][FRAME_NAMES[0]]
            self.assertEqual(first["score_pair_counts"][1][3], 1)
            self.assertEqual(first["absolute_gap_counts"], [1, 0, 1, 0])
            self.assertEqual(first["exact_agreement_rate"], 0.5)
            self.assertAlmostEqual(first["ordinal_alpha"], -0.5)
            self.assertAlmostEqual(first["linear_weighted_kappa"], 0)
            constant = result["per_frame"][FRAME_NAMES[1]]
            self.assertIsNone(constant["ordinal_alpha"])
            self.assertIsNone(constant["linear_weighted_kappa"])
            self.assertEqual(constant["exact_agreement_rate"], 1)
            self.assertEqual(result["overall"]["n"], 28)
