"""E5 的 essence 必須與 S6 最終模型的 essence 相同（steps/s7_eval/e5_checks.py 另寫了一份，
因為步驟之間不能 import 對方的內部模組；放在 tests/，這裡可以同時讀兩邊）。"""
import numpy as np
import pytest

from steps.s6_frame_model.frames import Projection, topic_weights as s6_topic_weights
from steps.s7_eval.e5_checks import essence, topic_weights


def _data(seed=0, n=600, p=40, K=4, groups=5):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, K)) < [0.3, 0.2, 0.1, 0.02]).astype(int)
    X = Y @ rng.normal(0, 0.4, (K, p)) + rng.normal(size=(n, p))
    G = np.zeros((n, groups))
    a, b = rng.integers(0, groups, n), rng.integers(0, groups, n)
    for i in range(n):
        if a[i] == b[i]:
            G[i, a[i]] = 1.0
        else:
            G[i, a[i]] = G[i, b[i]] = 0.5
    return X, Y, G


@pytest.mark.parametrize("mode", ["today", "within_topic", "blend"])
@pytest.mark.parametrize("k", ["estimate", 4.0])
def test_essence_matches_s6(mode, k):
    X, Y, G = _data()
    m = Projection(mode, k, 3).fit(X, Y, 5, G)
    E, ok = essence(X, Y, G, mode, k, 5, 3)
    assert (ok == m.ok).all()
    np.testing.assert_allclose(E, m.E, atol=1e-10)


def test_topic_weights_match_s6():
    for codes in [(1, 1), (1, 2), (None, 2), (None, None)]:
        assert topic_weights(codes) == s6_topic_weights(codes)
