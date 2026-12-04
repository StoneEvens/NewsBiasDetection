"""Topic Control 原生 CLI 與交付格式的整合測試。"""
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from common.contracts import validate
from common.io import read_jsonl
from steps.s7_eval import NODES
from steps.s7_eval.run import main
from steps.s7_eval.topic_control_checks import topic_control


class NativeTopicControlTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "news"          # <NBD_DATA>/<dataset>/ (Plan D)
        self.root.mkdir()
        env = patch.dict(os.environ, {"NBD_DATA": temp.name, "NBD_DATASET": "news"})
        env.start()
        self.addCleanup(env.stop)
        self.data = json.loads((Path(__file__).parent / "examples/topic_control_example.json").read_text())
        self.source = self.root / "input.json"
        self.save()

    def save(self):
        self.source.write_text(json.dumps(self.data), encoding="utf-8-sig")

    def run_cli(self, *extra):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(["E6c", "--input", str(self.source), *extra])

    def test_full_output_matches_v2_core_and_metric_contract(self):
        self.assertEqual(self.run_cli(), 0)
        raw = self.root / "s7/s7_e6c_result_v1.json"
        result = json.loads(raw.read_text(encoding="utf-8"))
        with redirect_stdout(StringIO()):
            expected = topic_control(**{key: self.data[key] for key in (
                "base_scores", "tc_scores", "real", "topics", "base_pred", "tc_pred", "min_per_class", "frame_names")})
            node_metrics = NODES["E6c"](self.data)
        self.assertEqual(result, expected)
        rows = read_jsonl(self.root / "s7/s7_e6c_metrics_v1.jsonl")
        self.assertEqual(rows, [m.row() for m in node_metrics])
        self.assertFalse(validate("s7_metrics", rows))
        self.assertTrue(all(row["node"] == "E6c" for row in rows))
        self.assertTrue(raw.with_suffix(".md").exists())
        self.assertEqual(len(list((self.root / "s7/runs").glob("*.csv"))), 1)
        self.assertTrue(next((self.root / "s7/runs").glob("*.csv")).name.endswith("_E6c.csv"))
        original = raw.read_bytes()
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(raw.read_bytes(), original)
        self.assertTrue((self.root / "s7/s7_e6c_result_v2.json").exists())

    def test_node_renamed_and_old_output_files_are_preserved(self):
        self.assertIn("E6c", NODES)
        self.assertNotIn("E6a_topic_control", NODES)
        old = self.root / "s7/s7_topic_control_result_v1.json"
        old.parent.mkdir()
        old.write_text('{"legacy": true}', encoding="utf-8")
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(json.loads(old.read_text()), {"legacy": True})
        self.assertTrue((self.root / "s7/s7_e6c_result_v1.json").exists())

    def test_minimum_support_override_preserves_nulls(self):
        self.assertEqual(self.run_cli("--min-per-class", "5"), 0)
        result = json.loads((self.root / "s7/s7_e6c_result_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(result["within_topic_valid_groups"], 0)
        self.assertIsNone(result["delta"]["within_topic_auc"])
        self.assertEqual(result["within_topic_excluded_groups"], 2)

    def test_default_reads_latest_version_from_nbd_data(self):
        destination = self.root / "s6/s6_topic_control_v2.json"
        destination.parent.mkdir()
        destination.write_bytes(self.source.read_bytes())
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["E6c"]), 0)

    def test_bad_ids_and_nonfinite_scores_rejected_before_output(self):
        for key, value in (("article_ids", ["dup"] * 4), ("article_ids", ["one"]),
                           ("base_scores", [[float("nan")]] * 4), ("real", [[None]] * 4)):
            with self.subTest(key=key):
                original = self.data[key]
                self.data[key] = value
                self.save()
                with self.assertRaises(SystemExit) as error:
                    self.run_cli()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse((self.root / "s7").exists())
                self.data[key] = original


if __name__ == "__main__":
    unittest.main()
