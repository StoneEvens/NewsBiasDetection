"""原生 E4 整合測試，亦可用 unittest 執行。"""
import csv
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from common.contracts import validate
from common.io import read_jsonl
from steps.s7_eval import NODES
from steps.s7_eval.e4_io import load_inputs
from steps.s7_eval.run import main


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class NativeE4Test(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "news"     # <NBD_DATA>/<dataset>/ (Plan D)
        environment = patch.dict(os.environ, {"NBD_DATA": temporary.name, "NBD_DATASET": "news"})
        environment.start()
        self.addCleanup(environment.stop)
        self.folder = self.root / "s5" / "score"
        self.folder.mkdir(parents=True)
        write_csv(self.folder / "docs.csv", [{"doc_id": "b"}, {"doc_id": "a"}])
        write_csv(self.folder / "axes.csv", [{"axis_id": "x", "left": "弱", "right": "強"},
                                           {"axis_id": "y", "left": "危險", "right": "安全"}])
        (self.folder / "info.json").write_text(json.dumps({"axes": 2, "articles": 2, "axis_file": "axes_v2.csv"}))
        np.save(self.folder / "bias.npy", np.array([[1., 2.], [3., 4.]]))

    def run_cli(self, args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(args)

    def test_default_cli_versions_outputs(self):
        self.assertEqual(self.run_cli(["E4"]), 0)
        first = self.root / "s7" / "s7_e4_metrics_v1.jsonl"
        original = first.read_bytes()
        rows = read_jsonl(first)
        self.assertFalse(validate("s7_metrics", rows))
        values = {r["metric"]: r["value"] for r in rows}
        self.assertEqual(values["included_axes"], 2)
        self.assertIsNone(values["article_coverage"])
        self.assertEqual(values["high_correlation_pairs"], 1)
        self.assertTrue(first.with_suffix(".md").exists())
        raw = self.root / "s7" / "s7_e4_result_v1.json"
        raw_original = raw.read_bytes()
        result = json.loads(raw_original)
        self.assertEqual(result["metrics"], rows)
        self.assertEqual(result["high_correlation_pairs"][0]["axis_a"], "x")
        self.assertEqual(result["high_correlation_pairs"][0]["axis_b"], "y")
        self.assertIn("correlation", result["high_correlation_pairs"][0])
        self.assertTrue(raw.with_suffix(".md").exists())
        self.assertEqual(self.run_cli(["E4"]), 0)
        self.assertTrue((self.root / "s7" / "s7_e4_metrics_v2.jsonl").exists())
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(raw.read_bytes(), raw_original)
        self.assertTrue((self.root / "s7" / "s7_e4_result_v2.json").exists())
        self.assertEqual(len(list((self.root / "s7" / "runs").glob("*.csv"))), 2)

    def test_explicit_input_and_expected_population(self):
        expected = self.root / "population.csv"
        write_csv(expected, [{"article_id": name} for name in ("a", "b", "c")])
        self.assertEqual(self.run_cli(["E4", "--score-dir", str(self.folder), "--expected-docs", str(expected)]), 0)
        rows = read_jsonl(self.root / "s7" / "s7_e4_metrics_v1.jsonl")
        self.assertEqual(next(r["value"] for r in rows if r["metric"] == "article_coverage"), 2 / 3)
        result = json.loads((self.root / "s7" / "s7_e4_result_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(result["missing_article_ids"], ["c"])
        self.assertEqual(result["expected_article_count"], 3)

    def test_full_result_preserves_nonfinite_and_constant_axis_details(self):
        np.save(self.folder / "bias.npy", np.array([[np.nan, 2.], [3., 2.]]))
        self.assertEqual(self.run_cli(["E4"]), 0)
        result = json.loads((self.root / "s7" / "s7_e4_result_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(result["invalid_article_ids"], ["b"])
        self.assertEqual(result["nonfinite_axis_ids"], ["x"])
        self.assertEqual(result["constant_axes"], ["y"])
        self.assertEqual(result["nonfinite_value_count"], 1)
        self.assertIsNone(result["article_coverage"])

    def test_existing_full_result_is_not_overwritten(self):
        result_path = self.root / "s7" / "s7_e4_result_v1.json"
        result_path.parent.mkdir()
        result_path.write_text('{"keep": true}', encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_cli(["E4"])
        self.assertEqual(json.loads(result_path.read_text()), {"keep": True})
        self.assertFalse((self.root / "s7" / "s7_e4_metrics_v1.jsonl").exists())

    def test_missing_data_has_clear_error(self):
        error_output = StringIO()
        with redirect_stderr(error_output), self.assertRaises(SystemExit) as caught:
            main(["E4", "--score-dir", str(self.root / "missing")])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("docs.csv", error_output.getvalue())
        self.assertFalse((self.root / "s7").exists())

    def test_misaligned_matrix_rejected(self):
        np.save(self.folder / "bias.npy", np.zeros((2, 3)))
        with self.assertRaises(SystemExit) as caught:
            self.run_cli(["E4"])
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse((self.root / "s7").exists())

    def test_nonfinite_remains_failed_metric(self):
        np.save(self.folder / "bias.npy", np.array([[np.nan, 2.], [3., 4.]]))
        with redirect_stdout(StringIO()):
            rows = NODES["E4"](*load_inputs())
        metric = next(row for row in rows if row.metric == "nonfinite_values")
        self.assertEqual(metric.value, 1)
        self.assertIs(metric.passed, False)

    def test_e4_options_rejected_for_e2(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_cli(["E2", "--score-dir", str(self.folder)])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
