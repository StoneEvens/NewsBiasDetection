"""E2 對齊 eval_v2 的 nominal alpha、分母與空資料語意。"""
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from common.contracts import validate
from common.io import read_jsonl
from steps.s7_eval import NODES
from steps.s7_eval.run import main


def topics(pairs):
    return [{"cap_code_gpt": a, "cap_code_gemma": b, "agree": True} for a, b in pairs]


class NativeE2Test(unittest.TestCase):
    def calculate(self, pairs):
        with redirect_stdout(StringIO()):
            rows = NODES["E2"](topics(pairs))
        self.assertFalse(validate("s7_metrics", [r.row() for r in rows]))
        return {r.metric: r.value for r in rows}

    def test_model_keys_come_from_the_file(self):   # Plan C: cap_code_<key>, keys from the config
        rows = [{"cap_code_qwen": a, "cap_code_gemma": b, "agree": a == b} for a, b in [(5, 5), (5, 8), (8, 8)]]
        with redirect_stdout(StringIO()):
            result = {r.metric: r.value for r in NODES["E2"](rows)}
        self.assertEqual(result["consensus_count"], 2)
        with self.assertRaises(ValueError):
            NODES["E2"]([{"cap_code_qwen": 5, "agree": True}])

    def test_alpha_missing_and_disagreement_ignore_merged_agree(self):
        result = self.calculate([(5, 5), (5, 8), (8, 8), (None, 5)])
        self.assertAlmostEqual(result["alpha"], 4 / 9)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["valid_count"], 3)
        self.assertEqual(result["missing_count"], 1)
        self.assertEqual(result["consensus_count"], 2)
        self.assertEqual(result["consensus_rate"], 0.5)

    def test_empty_constant_all_missing_and_perfect(self):
        self.assertIsNone(self.calculate([])["alpha"])
        self.assertIsNone(self.calculate([])["agreement_rate_topic_5"])
        self.assertIsNone(self.calculate([])["consensus_rate"])
        self.assertIsNone(self.calculate([(5, 5)])["alpha"])
        self.assertIsNone(self.calculate([(None, 5)])["alpha"])
        self.assertIsNone(self.calculate([(None, 5)])["agreement_rate_topic_5"])
        self.assertEqual(self.calculate([(5, 5), (8, 8)])["alpha"], 1)

    def test_two_independent_model_labels_are_required(self):
        with self.assertRaises(ValueError):
            NODES["E2"]([{"agree": True, "cap_code": 5}])

    def test_cli_preserves_overall_fields_and_adds_per_topic(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"NBD_DATA": folder, "NBD_DATASET": "news"}):
            source = Path(folder) / "topics.jsonl"
            rows = topics([(5, 5), (5, 8), (8, 8), (None, 5)])
            rows[1] = dict(reversed(list(rows[1].items())))
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8-sig")
            output = Path(folder) / "s7"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["E2", "--input", str(source), "--output-dir", str(output)]), 0)
            result = json.loads((output / "s7_e2_result_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(set(result), {"total", "valid_count", "missing_count", "consensus_count",
                                           "consensus_rate", "alpha", "interpretation", "per_topic"})
            self.assertAlmostEqual(result["alpha"], 4 / 9)
            self.assertEqual(result["consensus_rate"], 0.5)
            topic = result["per_topic"]["5"]
            self.assertAlmostEqual(topic["alpha"], 4 / 9)
            self.assertEqual(topic["agreement_rate"], 2 / 3)
            self.assertEqual(topic["selected_by"], {"gemma": 1, "gpt": 2})
            self.assertEqual((topic["n"], topic["both_selected"], topic["one_selected"]), (3, 1, 1))
            self.assertIsNone(result["per_topic"]["0"]["alpha"])
            self.assertEqual(result["per_topic"]["0"]["agreement_rate"], 1)
            self.assertNotIn("11", result["per_topic"])
            metrics = read_jsonl(output / "s7_e2_metrics_v1.jsonl")
            self.assertEqual(len(metrics), 48)
            by_name = {row["metric"]: row for row in metrics}
            self.assertEqual(by_name["agreement_rate_topic_5"]["value"], 2 / 3)
            self.assertEqual(by_name["agreement_rate_topic_5"]["n"], 3)
            self.assertFalse(validate("s7_metrics", metrics))


if __name__ == "__main__":
    unittest.main()
