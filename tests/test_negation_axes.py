"""Stage 7 part B: negation axes added to design B's axes; the run comparison (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steps.s6_frame_model.experiments import negation_axes as NA  # noqa: E402


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    vocab_list = [f"w{i}" for i in range(30)]
    vocab = {w: i for i, w in enumerate(vocab_list)}
    S = rng.normal(size=(30, 5)).astype(np.float32)                     # 5 axes, the 4th is equal|unequal
    tokens = [list(rng.choice(vocab_list + ["的", "了"], 25)) for _ in range(12)]
    D = {"vocab": vocab, "tokens": tokens, "S": S, "cols": np.array([0, 1, 3]),
         "axes": pd.DataFrame({"axis_id": ["a0", "a1", "a2", "equal|unequal", "a4"]})}
    D["B"] = NA.article_scores(tokens, vocab, S.astype(np.float64))
    D["Xa"] = D["B"][:, D["cols"]]
    ws = rng.normal(size=(30, 3, 3)).astype(np.float32)                 # vocab x axes x (raw, clean1, clean3)
    ex = {"axis_id": np.array(["equal|unequal", "fair|unfair", "insecure|secure"]),
          "left": np.array(["平等", "公平", "不安全"]), "right": np.array(["不平等", "不公平", "安全"]),
          "versions": np.array(["raw", "clean1", "clean3"]), "vocabulary": np.array(vocab_list), "word_scores": ws}
    rev = pd.DataFrame({"axis_id": ["equal|unequal", "fair|unfair", "insecure|secure"], "ok": ["yes", "yes", "no"],
                        "version": ["clean1", "", ""]})
    return D, ex, rev


def test_sets_choose_axes_and_versions():
    _, ex, rev = _setup()
    assert NA.choose(ex, rev, "ok") == [("equal|unequal", 1), ("fair|unfair", 2)]
    assert NA.choose(ex, rev, "all") == [("equal|unequal", 1), ("fair|unfair", 2), ("insecure|secure", 2)]
    assert NA.choose(ex, rev, "ok_raw") == [("equal|unequal", 0), ("fair|unfair", 0)]
    with pytest.raises(ValueError):
        NA.choose(ex, rev, "bad")


def test_extend_replaces_the_raw_axis_and_scores_articles_as_s5():
    D, ex, rev = _setup()
    added, replaced = NA.extend(D, ex, rev, "ok")
    assert added == ["equal|unequal", "fair|unfair"] and replaced == ["equal|unequal"]
    assert list(D["cols"]) == [0, 1, 5, 6]                               # raw equal|unequal (3) out, 2 new in
    assert list(D["axes"]["axis_id"][5:]) == ["neg:equal|unequal", "neg:fair|unfair"]
    want = NA.article_scores(D["tokens"], D["vocab"], ex["word_scores"][:, :2, :][:, [0, 1], [1, 2]])
    assert np.allclose(D["Xa"][:, 2:], want, atol=1e-6)
    assert D["S"].shape == (30, 7) and np.allclose(D["S"][:, 5], ex["word_scores"][:, 0, 1])


def test_ok_raw_keeps_the_axis_already_there():
    D, ex, rev = _setup()
    added, replaced = NA.extend(D, ex, rev, "ok_raw")
    assert added == ["fair|unfair"] and replaced == [] and list(D["cols"]) == [0, 1, 3, 5]


def test_other_vocabulary_is_refused():
    D, ex, rev = _setup()
    ex["vocabulary"] = ex["vocabulary"][::-1]
    with pytest.raises(RuntimeError, match="vocabulary"):
        NA.extend(D, ex, rev, "ok")


def test_export_and_compare_runs(tmp_path):
    from steps.s6_frame_model.experiments import compare_runs as CR
    from steps.s6_frame_model.frames import FRAMES
    from tools.axis_preparation import negation_check as NC
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_negation_check import _world
    vocab, W, get, cand = _world()
    _, dirs, _, _ = NC.check(vocab, W, get, cand, NC.PREFIXES)
    np.savez(tmp_path / "directions.npz", **dirs)
    p = NC.export(None, W, vocab, get, cand, NC.PREFIXES, tmp_path)
    z = np.load(p)
    assert list(z["axis_id"]) == ["secure|insecure", "equal|unequal"] and z["word_scores"].shape == (len(vocab), 2, 3)
    a = NC.axis_vector(get, "安全", "不安全")
    assert np.allclose(z["word_scores"][:, 0, 0], W @ a, atol=1e-5)
    # compare_runs on two made-up runs
    rng = np.random.default_rng(0)
    Y = (rng.random((80, len(FRAMES))) < 0.3).astype(int)
    for run, noise in (("base", 1.0), ("better", 0.3)):
        d = {"Y": Y}
        for sd in (1, 2):
            S = Y + noise * rng.normal(size=Y.shape)
            d[f"m__{sd}__S"], d[f"m__{sd}__P"] = S, S > 0.5
        (tmp_path / run).mkdir()
        np.savez(tmp_path / run / "scores.npz", **d)
    pr, pf = CR.compare(tmp_path, "base:m", ["better:m"], n_boot=20)
    assert len(pr) == 2 and (pr["d_auc"] > 0).all() and (pr["d_f1"] > 0).all()
    assert list(pf.columns) == ["base:m", "better:m", "diff better:m"] and len(pf) == len(FRAMES)
