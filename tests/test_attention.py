"""Plan E stage 1 (steps/s6_frame_model/experiments/attention.py): sentence ends, units, pooling."""
import numpy as np
import scipy.sparse as sp

from steps.s6_frame_model.experiments.attention import (attention_weights, make_units, padded, pool,
                                                        sentence_ends, unit_bias, unit_counts)
from steps.s6_frame_model.frames import Projection


def test_sentence_ends_follow_the_text():
    text = "政府宣布 800 萬補助。民眾說：「太少了！」\n記者問為什麼"
    tokens = ["政府", "宣布", "800萬", "補助", "。", "民眾", "說", "：", "「", "太少", "了", "！", "」", "記者", "問", "為什麼"]
    assert sentence_ends(text, tokens) == [5, 13, 16]


def test_sentence_ends_without_punctuation_is_one_sentence():
    assert sentence_ends("一 二 三", ["一", "二", "三"]) == [3]


def test_tokens_not_in_the_text_stay_in_their_sentence():
    assert sentence_ends("甲乙。丙丁。", ["甲", "乙", "XX", "。", "丙", "丁", "。"]) == [4, 7]


def test_units_merge_until_minimum_and_short_end_joins():
    ends = [2, 4, 7, 8]                     # four sentences
    counts = np.array([1, 1, 1, 0, 1, 1, 1, 1])
    assert make_units(ends, counts, n_min=2) == [(0, 2), (2, 8)]         # (2, 4) has 1 word: merges on; end (7, 8) joins
    assert make_units(ends, counts, n_min=100) == [(0, 8)]


def test_windows():
    assert make_units([2, 4, 7], None, window=2) == [(0, 4), (2, 7)]
    assert make_units([2, 4], None, window=3) == [(0, 4)]


def test_pooling_methods():
    Su = np.array([[1.0], [3.0], [2.0], [5.0]])
    P = np.array([[0, 1, 2], [3, -1, -1]])
    assert np.allclose(pool(Su, P, "unit_mean")[:, 0], [2.0, 5.0])
    assert np.allclose(pool(Su, P, "max")[:, 0], [3.0, 5.0])
    assert np.allclose(pool(Su, P, "top2")[:, 0], [2.5, 5.0])
    soft = pool(Su, P, "soft", np.array([1.0]), np.array([1.0]))[:, 0]
    w = attention_weights([1.0, 3.0, 2.0], 1.0, 1.0)
    assert np.isclose(soft[0], (w * [1, 3, 2]).sum()) and np.isclose(soft[1], 5.0)
    near_mean = pool(Su, P, "soft", np.array([1e-9]), np.array([1.0]))[0, 0]
    near_max = pool(Su, P, "soft", np.array([1e3]), np.array([1.0]))[0, 0]
    assert np.isclose(near_mean, 2.0) and np.isclose(near_max, 3.0)


def test_pool_keeps_nan_frames_and_empty_articles():
    Su = np.array([[1.0, np.nan], [2.0, np.nan]])
    P = np.array([[0, 1], [-1, -1]])
    for m in ["unit_mean", "max", "top3"]:
        out = pool(Su, P, m)
        assert np.isnan(out[:, 1]).all() and np.isnan(out[1, 0]) and not np.isnan(out[0, 0])
    out = pool(Su, P, "soft", np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert np.isnan(out[:, 1]).all() and np.isnan(out[1, 0])


def test_padded():
    P = padded(np.array([0, 0, 2, 0]), 3)
    assert P.tolist() == [[0, 1, 3], [-1, -1, -1], [2, -1, -1]]


def test_one_unit_reduces_to_the_article_score():
    rng = np.random.default_rng(0)
    vocab = {f"w{i}": i for i in range(30)}
    S = rng.normal(size=(30, 6))
    toks = [[f"w{j}" for j in rng.integers(0, 30, 40)] for _ in range(60)]
    ends = [[len(t)] for t in toks]                       # one sentence each
    C, art, n, _ = unit_counts(toks, ends, vocab, n_min=10)
    U = unit_bias(C, S, n, np.arange(6))
    F = sp.csr_matrix(C)                                  # articles = units here
    X = np.asarray(F @ S) / n[:, None]
    Y = (rng.random((60, 3)) < 0.4).astype(int)
    m = Projection().fit(X, Y, 3)
    out = pool(m.score(U), padded(art, 60), "unit_mean")
    assert np.allclose(out, m.score(X), atol=1e-4)


def test_count_weighted_unit_mean_is_the_article():
    rng = np.random.default_rng(1)
    vocab = {f"w{i}": i for i in range(20)}
    S = rng.normal(size=(20, 4))
    toks = [f"w{j}" for j in rng.integers(0, 20, 50)]
    C, art, n, _ = unit_counts([toks], [[10, 25, 50]], vocab, n_min=1)
    U = unit_bias(C, S, n, np.arange(4))
    whole = np.mean([S[vocab[t]] for t in toks], axis=0)
    assert np.allclose((U * n[:, None]).sum(0) / n.sum(), whole, atol=1e-5)
