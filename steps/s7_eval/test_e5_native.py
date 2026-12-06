"""E5 原型的單元測試（模擬資料），亦可用 unittest 執行。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from steps.s7_eval.e5_checks import e5, essence, group_matrix, topic_weights


def synthetic(n=1500, p=120, seed=0):
    """5 個框架；框架 4 的樣貌是框架 3 加一點雜訊（刻意做成分不開）。"""
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 1, (5, p))
    true[4] = true[3] + rng.normal(0, 0.3, p)
    Y = (rng.random((n, 5)) < [0.3, 0.2, 0.1, 0.15, 0.15]).astype(int)
    X = Y @ (0.3 * true) + rng.normal(0, 1, (n, p))
    G = np.eye(6)[rng.integers(0, 6, n)]
    return X, Y, G


class E5Test(unittest.TestCase):
    def test_flags_the_planted_pair(self):
        X, Y, G = synthetic()
        rows, pairs, summary = e5(X, Y, G, [f"f{i}" for i in range(5)], {"essence": "blend"},
                                  n_boot=30, n_halves=5, log=None)
        self.assertEqual({pairs[0]["frame_a"], pairs[0]["frame_b"]}, {"f3", "f4"})
        self.assertEqual(sorted(summary["validity"]["frames_gap_below_0.1"]), ["f3", "f4"])
        for r in rows:
            self.assertGreater(r["split_half_sb"], 0.8)
            if r["frame"] in ("f0", "f1", "f2"):
                self.assertGreater(r["gap"], 0.5)

    def test_noise_has_no_split_half_reliability(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(3000, 200))
        Y = (rng.random((3000, 3)) < 0.2).astype(int)
        rows, _, _ = e5(X, Y, None, ["a", "b", "c"], n_boot=20, n_halves=10, log=None)
        for r in rows:
            self.assertLess(abs(r["split_half_sb"]), 0.3)
            self.assertGreater(r["boot_cos_median"], 0.5)      # bootstrap 偏樂觀，所以以對半為主

    def test_small_frames_have_no_essence(self):
        X, Y, G = synthetic()
        Y = Y.copy()
        Y[:, 2] = 0
        Y[:3, 2] = 1
        E, ok = essence(X, Y, G, "today")
        self.assertFalse(ok[2])
        self.assertTrue(np.all(E[2] == 0))
        rows, _, _ = e5(X, Y, G, [f"f{i}" for i in range(5)], n_boot=5, n_halves=2, log=None)
        self.assertFalse(rows[2]["ok"])

    def test_topic_essence_needs_groups(self):
        X, Y, _ = synthetic(n=200)
        with self.assertRaises(ValueError):
            essence(X, Y, None, "blend")

    def test_topic_weights(self):
        self.assertEqual(topic_weights((3, 3)), {"cap:3": 1.0})
        self.assertEqual(topic_weights((3, 5)), {"cap:3": 0.5, "cap:5": 0.5})
        self.assertEqual(topic_weights((None, 5)), {"cap:5": 0.5})
        self.assertEqual(topic_weights((None, None)), {})
        G = group_matrix([{"cap:1": 1.0}, {"cap:1": 0.5, "cap:2": 0.5}, {}])
        self.assertEqual(G.tolist(), [[1.0, 0.0], [0.5, 0.5], [0.0, 0.0]])

    def test_cli_on_a_tiny_pack(self):
        from common.frames import FRAME_NAMES
        from steps.s7_eval.e5_io import main
        frames = sorted(FRAME_NAMES)
        rng = np.random.default_rng(2)
        n, p = 120, 6
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "s4/cook").mkdir(parents=True)
            (root / "s3/cap").mkdir(parents=True)
            docs = [f"https://x/{i}" for i in range(n)]
            np.save(root / "s4/cook/bias.npy", rng.normal(size=(n, p)).astype(np.float32))
            pd.DataFrame({"axis_id": [f"左{j}|右{j}" for j in range(p)], "left": "l", "right": "r"}) \
                .to_csv(root / "s4/cook/axes.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({"doc_id": docs}).to_csv(root / "s4/cook/docs.csv", index=False, encoding="utf-8-sig")
            lab = pd.DataFrame((rng.random((n, len(frames))) < 0.3).astype(int), columns=frames)
            lab.insert(0, "doc_id", docs)
            lab.to_csv(root / "s4/cook/labels.csv", index=False, encoding="utf-8-sig")
            for m in ("gptoss", "gemma"):
                with open(root / f"s3/cap/labels_{m}_cook.jsonl", "w", encoding="utf-8") as fh:
                    for d in docs:
                        fh.write(json.dumps({"doc_id": d, "labels": [str(rng.integers(1, 4))], "valid": True}) + "\n")
            out = root / "out"
            main(["--pack", str(root), "--dataset", "cook", "--axes", "all", "--essence", "blend",
                  "--boot", "5", "--halves", "2", "--out", str(out)])
            fr = pd.read_csv(out / "e5_frames.csv", encoding="utf-8-sig")
            self.assertEqual(len(fr), len(frames))
            summary = json.loads((out / "e5_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["essence"], "blend")
            self.assertEqual(summary["features"], p)


if __name__ == "__main__":
    unittest.main()
