import json
import random
import unittest
from contextlib import redirect_stdout
from io import StringIO

from steps.s7_eval.topic_control_checks import _auc, _topic_r2, topic_control


class TopicControlTest(unittest.TestCase):
    def evaluate(self, **kwargs):
        args = dict(
            base_scores=[[0], [1], [10], [11]],
            tc_scores=[[0], [1], [0], [1]],
            real=[[0], [1], [0], [1]], topics=["a", "a", "b", "b"],
            base_pred=[[0], [1], [1], [1]], tc_pred=[[0], [1], [0], [1]],
            min_per_class=1, frame_names=["Economic"],
        )
        args.update(kwargs)
        with redirect_stdout(StringIO()):
            return topic_control(**args)

    def test_four_metrics_by_hand(self):
        r = self.evaluate()
        self.assertAlmostEqual(r["baseline"]["mean_topic_r2"], 100 / 101)
        self.assertEqual(r["topic_controlled"]["mean_topic_r2"], 0)
        self.assertEqual(r["baseline"]["mean_roc_auc"], 0.75)
        self.assertEqual(r["topic_controlled"]["mean_roc_auc"], 1)
        self.assertEqual(r["baseline"]["micro_f1"], 0.8)
        self.assertEqual(r["topic_controlled"]["micro_f1"], 1)
        self.assertEqual(r["baseline"]["within_topic_auc"], 1)
        self.assertEqual(r["topic_controlled"]["within_topic_auc"], 1)
        self.assertLess(r["delta"]["mean_topic_r2"], 0)
        self.assertEqual(r["per_frame"][0]["frame"], "Economic")
        json.dumps(r, allow_nan=False)

    def test_minimum_support_and_same_groups(self):
        r = self.evaluate(min_per_class=5)
        self.assertEqual(r["within_topic_valid_groups"], 0)
        self.assertEqual(r["within_topic_excluded_groups"], 2)
        self.assertIsNone(r["baseline"]["within_topic_auc"])
        self.assertIsNone(r["delta"]["within_topic_auc"])

    def test_constant_scores_and_single_class(self):
        r = self.evaluate(base_scores=[[1]] * 4, real=[[0]] * 4)
        self.assertIsNone(r["baseline"]["mean_topic_r2"])
        self.assertEqual(r["baseline"]["r2_defined_frames"], 0)
        self.assertIsNone(r["baseline"]["mean_roc_auc"])
        self.assertIsNone(r["label_reference"]["mean_topic_r2"])
        json.dumps(r, allow_nan=False)

    def test_auc_ties_and_pairwise_definition(self):
        self.assertEqual(_auc([0, 1], [1, 1]), 0.5)
        rng = random.Random(42)
        y = [0] * 5 + [1] * 4
        for _ in range(20):
            scores = [rng.randrange(4) for _ in y]
            expected = sum((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j])
                           for i in range(5, 9) for j in range(5)) / 20
            self.assertAlmostEqual(_auc(y, scores), expected)

    def test_r2_matches_direct_ols(self):
        import numpy as np
        values = np.asarray([0, 2, 3, 4, 8, 9], dtype=float)
        groups = {"a": [0, 1], "b": [2, 3], "c": [4, 5]}
        design = np.asarray([[1, int(i in groups["b"]), int(i in groups["c"])] for i in range(6)])
        fitted = design @ np.linalg.lstsq(design, values, rcond=None)[0]
        expected = 1 - np.sum((values - fitted) ** 2) / np.sum((values - values.mean()) ** 2)
        self.assertAlmostEqual(_topic_r2(values.tolist(), groups), expected)

    def test_accepts_stone_numpy_arrays(self):
        import numpy as np
        r = self.evaluate(real=np.asarray([[0], [1], [0], [1]]),
                          base_pred=np.asarray([[False], [True], [True], [True]]),
                          tc_scores=np.asarray([[0], [1], [0], [1]], dtype=float))
        self.assertEqual(r["topic_controlled"]["micro_f1"], 1)

    def test_rejects_invalid_input(self):
        for kwargs in (
            {"base_scores": [[1]]}, {"base_scores": [[float("nan")]] * 4},
            {"real": [[None]] * 4}, {"topics": ["a", None, "b", "b"]},
            {"min_per_class": 0}, {"frame_names": ["a", "b"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.evaluate(**kwargs)


if __name__ == "__main__":
    unittest.main()
