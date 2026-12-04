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
        self.assertIsNone(self.calculate([])["consensus_rate"])
        self.assertIsNone(self.calculate([(5, 5)])["alpha"])
        self.assertIsNone(self.calculate([(None, 5)])["alpha"])
        self.assertEqual(self.calculate([(5, 5), (8, 8)])["alpha"], 1)

    def test_two_independent_model_labels_are_required(self):
        with self.assertRaises(ValueError):
            NODES["E2"]([{"agree": True, "cap_code": 5}])

    def test_cli_json_result_has_same_v2_fields(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"NBD_DATA": folder, "NBD_DATASET": "news"}):
            source = Path(folder) / "topics.jsonl"
            source.write_text("\n".join(map(json.dumps, topics([(5, 5), (8, 8), (None, 5)]))), encoding="utf-8-sig")
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["E2", "--input", str(source)]), 0)
            result = json.loads((Path(folder) / "news/s7/s7_e2_result_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(set(result), {"total", "valid_count", "missing_count", "consensus_count",
                                           "consensus_rate", "alpha", "interpretation"})
            self.assertEqual(result["alpha"], 1)
            self.assertEqual(result["consensus_rate"], 2 / 3)
            self.assertFalse(validate("s7_metrics", read_jsonl(Path(folder) / "news/s7/s7_e2_metrics_v1.jsonl")))


if __name__ == "__main__":
    unittest.main()
