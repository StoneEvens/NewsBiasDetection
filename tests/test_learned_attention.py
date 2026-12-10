"""Plan E stage 3 (steps/s6_frame_model/experiments/learned_attention.py). Needs PyTorch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from steps.s6_frame_model.experiments.attention import padded, pool  # noqa: E402
from steps.s6_frame_model.experiments.learned_attention import (Batch, article_logits, init_params,  # noqa: E402
                                                                paired, predict, train)


def _units(seed=0, n_art=40, p=6, K=2):
    rng = np.random.default_rng(seed)
    per = rng.integers(1, 6, n_art)
    art = np.repeat(np.arange(n_art), per)
    Z = rng.normal(size=(len(art), p))
    return rng, art, Z, per


def test_zero_query_is_the_unit_mean():
    rng, art, Z, per = _units()
    W, b = rng.normal(size=(2, 6)), rng.normal(size=2)
    lg, A = article_logits(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(W), torch.tensor(b),
                           torch.zeros(2, 6, dtype=torch.float64))
    S = Z @ W.T + b
    want = np.array([S[art == a].mean(0) for a in range(40)])
    assert np.allclose(lg.numpy(), want)
    assert np.allclose(np.bincount(art, weights=A[:, 0].numpy()), 1.0)


def test_start_is_stage1_soft_rescaled():
    rng, art, Z, _ = _units(1)
    Wt = rng.normal(size=(2, 6))
    c, spread, alpha, b = np.array([0.5, 2.0]), np.array([1.3, 0.7]), np.array([2.0, -0.5]), np.array([0.1, 0.3])
    lg, _ = article_logits(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(alpha[:, None] * Wt),
                           torch.tensor(b), torch.tensor((c / spread)[:, None] * Wt))
    soft = pool(Z @ Wt.T, padded(art, 40), "soft", c, spread)
    assert np.allclose(lg.numpy(), alpha * soft + b)


def test_no_attention_is_the_unit_score():
    rng = np.random.default_rng(2)
    Z, W, b = rng.normal(size=(10, 4)), rng.normal(size=(3, 4)), rng.normal(size=3)
    lg, A = article_logits(torch.tensor(Z), torch.arange(10), 10, torch.tensor(W), torch.tensor(b))
    assert A is None and np.allclose(lg.numpy(), Z @ W.T + b)


def test_gradients():
    rng, art, Z, _ = _units(3, n_art=8, p=3)
    W = torch.tensor(rng.normal(size=(2, 3)), requires_grad=True)
    b = torch.tensor(rng.normal(size=2), requires_grad=True)
    Q = torch.tensor(rng.normal(size=(2, 3)), requires_grad=True)
    f = lambda W, b, Q: article_logits(torch.tensor(Z), torch.tensor(art), 8, W, b, Q)[0]  # noqa: E731
    assert torch.autograd.gradcheck(f, (W, b, Q))


def test_batch_renumbers_articles():
    art = np.array([0, 0, 1, 2, 2, 2, 3])
    B = Batch(np.arange(14.0).reshape(7, 2), art, np.array([2, 0]))
    assert B.n == 2 and B.units.tolist() == [0, 1, 3, 4, 5] and B.art.tolist() == [1, 1, 0, 0, 0]


def test_training_finds_the_sentence():
    """The frame sits in one sentence (axis 0 high); the start also leans on a noise axis (1).
    Training lowers the held-out loss and moves the weight off the noise axis."""
    rng = np.random.default_rng(4)
    n_art, p = 400, 5
    per = rng.integers(4, 9, n_art)
    art = np.repeat(np.arange(n_art), per)
    Z = rng.normal(size=(len(art), p))
    y = rng.random(n_art) < 0.4
    first = np.r_[0, np.cumsum(per)[:-1]]
    Z[first[y], 0] += 3.0
    Y = y[:, None].astype(int)
    fit, hold = np.arange(300), np.arange(300, 400)
    Wt = np.array([[1.0, 1.0, 0, 0, 0]])
    Su = Z @ Wt.T
    P = padded(art, n_art)
    ok = np.array([True])
    W0, b0, Q0, c, spread = init_params(Su, P[fit], Y[fit], Wt, ok, True)
    bf, bh = Batch(Z, art, fit, Y[fit]), Batch(Z, art, hold, Y[hold])
    params, rec = train(bf, bh, W0, b0, Q0, ok, lam=0.001, max_epochs=300)
    assert rec["hold_loss_best"] < rec["hold_loss_start"]
    assert params["W"][0, 1] / params["W"][0, 0] < W0[0, 1] / W0[0, 0]
    S, A = predict(params, bh, ok)
    assert S.shape == (100, 1) and A is not None


def test_paired_identical_arms():
    rng = np.random.default_rng(5)
    Y = (rng.random((50, 2)) < 0.5).astype(int)
    S = rng.normal(size=(50, 2))
    r = paired(Y, S, S > 0, S, S > 0, rng, 20)
    assert r["d_auc"] == 0 and r["d_f1"] == 0 and r["auc_ahead_share"] == 0


# --------------------------------------------------------------------- stage 3b (scaled) ----
from steps.s6_frame_model.experiments.learned_attention import (_ratio, _whitened, predict_scaled,  # noqa: E402
                                                                scaled_weights, train_scaled)


def _closed_form(seed=6, n_art=60, p=5, K=2):
    from steps.s6_frame_model.frames import Projection
    rng, art, Z, _ = _units(seed, n_art=n_art, p=p)
    X = np.array([Z[art == a].mean(0) for a in range(n_art)])
    Y = (rng.random((n_art, K)) < 0.4).astype(int)
    return rng, art, Z, X, Y, Projection().fit(X, Y, 3)


def test_scaled_start_is_today():
    rng, art, Z, X, Y, m = _closed_form()
    ok = m.ok
    Za = ((X - m.mu) / m.sd).astype(np.float32)
    alpha, b = np.array([1.7, 0.4]), np.array([0.2, -0.1])
    B = _whitened(Batch(Za, np.arange(60), np.arange(60), Y), m.precision)
    S, _ = predict_scaled({"g": np.zeros(5), "alpha": alpha, "b": b}, np.where(ok[:, None], m.E, 0), B, ok)
    want = alpha * m.score(X) + b
    assert np.allclose(S[:, ok], want[:, ok], atol=1e-4)


def test_scaled_attention_start_is_stage1():
    rng, art, Z, X, Y, m = _closed_form(7)
    ok = m.ok
    Zs = ((Z - m.mu) / m.sd).astype(np.float32)
    c, spread = np.array([0.5, 2.0]), np.array([1.1, 0.8])
    alpha, b = np.array([1.3, 0.6]), np.array([0.0, 0.5])
    B = _whitened(Batch(Zs, art, np.arange(60), Y), m.precision)
    params = {"g": np.zeros(5), "alpha": alpha, "b": b, "ga": np.zeros(5), "tau": c / spread}
    S, _ = predict_scaled(params, np.where(ok[:, None], m.E, 0), B, ok)
    soft = pool(m.score(Z), padded(art, 60), "soft", c, spread)
    assert np.allclose(S[:, ok], (alpha * soft + b)[:, ok], atol=1e-4)


def test_scaled_weights_keep_signs():
    E = np.array([[1.0, -2.0, 0.0], [0.5, 0.5, -1.0]])
    W, Q = scaled_weights(E, np.array([0.3, -1.0, 2.0]), np.array([1.0, 2.0]), np.zeros(3), np.array([1.0, 1.0]))
    assert np.array_equal(np.sign(W), np.sign(E)) and np.allclose(Q, E)
    assert np.allclose(_ratio(2.5 * E, E), [2.5, 2.5])


def test_scaled_gradients():
    rng, art, Z, _ = _units(8, n_art=8, p=3)
    E = torch.tensor(rng.normal(size=(2, 3)))
    g, ga = torch.zeros(3, dtype=torch.float64, requires_grad=True), torch.zeros(3, dtype=torch.float64, requires_grad=True)
    a, b, t = (torch.tensor(rng.normal(size=2), requires_grad=True) for _ in range(3))

    def f(g, ga, a, b, t):
        W, Q = scaled_weights(E, g, a, ga, t)
        return article_logits(torch.tensor(Z), torch.tensor(art), 8, W, b, Q)[0]
    assert torch.autograd.gradcheck(f, (g, ga, a, b, t))


def test_scaled_training_damps_a_noise_axis():
    """The essence leans on a noise axis (1) as much as on the signal axis (0); the shared
    scaling learns to count axis 1 less."""
    rng = np.random.default_rng(9)
    n, p = 500, 4
    X = rng.normal(size=(n, p))
    y = (X[:, 0] + 0.3 * rng.normal(size=n)) > 0.5
    Y = y[:, None].astype(int)
    E = np.array([[1.0, 1.0, 0.0, 0.0]])
    P = np.eye(p)
    fit, hold = np.arange(400), np.arange(400, 500)
    bf = _whitened(Batch(X, np.arange(n), fit, Y[fit]), P)
    bh = _whitened(Batch(X, np.arange(n), hold, Y[hold]), P)
    params, S_hold, rec = train_scaled(bf, bh, E, np.array([1.0]), np.array([-1.0]), None, np.array([True]), 0.0001)
    d = np.exp(params["g"])
    assert rec["hold_loss_best"] < rec["hold_loss_start"] and d[0] > d[1]


# ------------------------------------------------------------- stage 4a (several heads) ----
from steps.s6_frame_model.experiments.learned_attention import (article_logits_mh, head_diversity,  # noqa: E402
                                                                head_starts, predict_mh, train_mh)


def test_one_head_is_stage3():
    rng, art, Z, _ = _units(10)
    W, b, Q = rng.normal(size=(2, 6)), rng.normal(size=2), rng.normal(size=(2, 6))
    one, _ = article_logits(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(W), torch.tensor(b), torch.tensor(Q))
    mh, A = article_logits_mh(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(W), torch.tensor(b),
                              torch.tensor(head_starts(Q, 1, 0)), torch.ones(2, 1, dtype=torch.float64))
    assert np.allclose(one.numpy(), mh.numpy()) and A.shape == (len(art), 2, 1)


def test_two_heads_mix_their_pools():
    rng, art, Z, _ = _units(11)
    W, b = rng.normal(size=(2, 6)), rng.normal(size=2)
    Q = rng.normal(size=(2, 2, 6))
    beta = np.array([[0.3, 0.7], [0.5, 0.5]])
    mh, _ = article_logits_mh(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(W), torch.tensor(b),
                              torch.tensor(Q), torch.tensor(beta))
    p = [article_logits(torch.tensor(Z), torch.tensor(art), 40, torch.tensor(W), torch.tensor(b),
                        torch.tensor(Q[:, h, :]))[0].numpy() for h in range(2)]
    assert np.allclose(mh.numpy(), beta[:, 0] * p[0] + beta[:, 1] * p[1])


def test_head_starts_push():
    Q0 = np.array([[3.0, 4.0, 0.0]])
    Qh = head_starts(Q0, 3, 1)
    d = np.linalg.norm(Qh - Q0[:, None, :], axis=2)
    assert Qh.shape == (1, 3, 3) and np.allclose(d, 0.5) and not np.allclose(Qh[0, 0], Qh[0, 1])


def test_mh_gradients():
    rng, art, Z, _ = _units(12, n_art=8, p=3)
    W, b = (torch.tensor(rng.normal(size=s_), requires_grad=True) for s_ in [(2, 3), (2,)])
    Q, beta = (torch.tensor(rng.normal(size=s_), requires_grad=True) for s_ in [(2, 2, 3), (2, 2)])
    f = lambda W, b, Q, beta: article_logits_mh(torch.tensor(Z), torch.tensor(art), 8, W, b, Q, beta)[0]  # noqa: E731
    assert torch.autograd.gradcheck(f, (W, b, Q, beta))


def test_identical_heads_stay_identical():
    """Without the push the heads get the same gradients: the push is what lets them split."""
    rng = np.random.default_rng(13)
    n_art, p = 200, 4
    per = rng.integers(3, 7, n_art)
    art = np.repeat(np.arange(n_art), per)
    Z = rng.normal(size=(len(art), p))
    Y = (rng.random((n_art, 1)) < 0.4).astype(int)
    fit, hold = np.arange(150), np.arange(150, 200)
    bf, bh = Batch(Z, art, fit, Y[fit]), Batch(Z, art, hold, Y[hold])
    Q0 = rng.normal(size=(1, p))
    Qh = np.repeat(Q0[:, None, :], 2, axis=1)
    ok = np.array([True])
    params, _, _ = train_mh(bf, bh, rng.normal(size=(1, p)), np.zeros(1), Qh, ok, 0.001, max_epochs=30, patience=1000)
    assert np.allclose(params["Q"][0, 0], params["Q"][0, 1], atol=1e-5)
    S, A = predict_mh(params, bh, ok)
    div = head_diversity(A, bh.art_np, ok)
    assert np.isclose(div[0]["same_top_unit"], 1.0)
