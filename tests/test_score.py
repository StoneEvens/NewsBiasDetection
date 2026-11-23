"""S5 (score) on tiny made-up data (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from steps.s5_microframe.score import bias_intensity, word_axis_scores  # noqa: E402

rng = np.random.default_rng(0)


def unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def test_matrix_calculation_equals_word_by_word_loop():
    W, A = unit(rng.standard_normal((30, 8))), unit(rng.standard_normal((5, 8)))
    D0 = rng.integers(0, 4, size=(12, 30)).astype(np.float32)
    D0[:, 0] += 1                                       # no empty article
    F = sp.csr_matrix(D0)
    S = word_axis_scores(W, A)
    B, I, mu = bias_intensity(F, S)
    D = F.toarray()
    for d in range(D.shape[0]):
        n = D[d].sum()
        for a in range(A.shape[0]):
            s = [W[w] @ A[a] for w in range(30)]        # cosine: both unit length
            b = sum(D[d, w] * s[w] for w in range(30)) / n
            assert np.isclose(B[d, a], b, atol=1e-6)
    m = B.mean(axis=0)
    assert np.allclose(mu, m, atol=1e-7)
    for d in range(D.shape[0]):
        for a in range(A.shape[0]):
            i = sum(D[d, w] * (W[w] @ A[a] - m[a]) ** 2 for w in range(30)) / D[d].sum()
            assert np.isclose(I[d, a], i, atol=1e-6)
    assert (I >= 0).all()


def test_right_pole_words_give_positive_bias():
    left, right = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    axis = unit((right - left)[None, :])
    W = unit(np.array([[0.1, 1, 0.2], [1, 0.1, 0.2], [0.3, 0.3, 1]]))   # right-ish, left-ish, neutral
    S = word_axis_scores(W, axis)
    assert S[0, 0] > 0 > S[1, 0] and abs(S[2, 0]) < 1e-6
    F = sp.csr_matrix(np.array([[3, 0, 1], [0, 2, 1]], dtype=np.float32))
    B, I, _ = bias_intensity(F, S)
    assert B[0, 0] > 0 > B[1, 0]
