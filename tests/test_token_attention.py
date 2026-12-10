"""Plan E stage 4b (steps/s6_frame_model/experiments/token_attention.py). Needs PyTorch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from steps.s6_frame_model.experiments import token_attention as TA  # noqa: E402


def _setup(seed=0, p=5):
    rng = np.random.default_rng(seed)
    vocab = {f"w{i}": i for i in range(12)}
    modifiers = ["不", "但"]
    toks = [["w1", "不", "w2", "x9", "w3", "w4"], ["w5", "但", "w6", "w7", "w8", "w9", "w10"]]
    unit_art = np.array([0, 1, 1])
    ranges = [(0, 6), (0, 3), (3, 7)]
    T = TA.build_tokens(toks, unit_art, ranges, vocab, modifiers)
    Sx = torch.tensor(rng.normal(size=(12, p)), dtype=torch.float32)
    return rng, vocab, modifiers, toks, unit_art, ranges, T, Sx


def test_build_tokens_keeps_content_and_modifiers():
    _, _, _, _, _, _, T, _ = _setup()
    assert T["kind"].tolist() == [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]       # x9 (no score) left out
    assert T["unit_start"].tolist() == [0, 5, 8] and T["unit_end"].tolist() == [5, 8, 12]


def _params(cfg, rng, p=5, n_mod=2):
    base = {"W": np.zeros((2, p)), "b": np.zeros(2), "Q": np.zeros((2, p))}
    if cfg["heads"] > 1:
        base["Q"] = np.zeros((2, cfg["heads"], p))
        base["beta"] = np.full((2, cfg["heads"]), 1 / cfg["heads"])
    return TA.init_params(base, n_mod, p, cfg, 1, "cpu")


def test_start_is_the_plain_unit_mean():
    rng, vocab, mods, toks, unit_art, ranges, T, Sx = _setup()
    b = TA.TokenBatch(T, unit_art, np.array([0, 1]), np.zeros((2, 2)), "cpu")
    mu, sd = torch.zeros(5), torch.ones(5)
    want = []
    for a, (st, en) in zip(unit_art, ranges):
        ids = [vocab[t] for t in toks[a][st:en] if t in vocab]
        want.append(Sx[ids].mean(0).numpy())
    for cfg in TA.ARMS.values():
        P = _params(cfg, rng)
        got = TA.unit_bias(P, b, Sx, mu, sd, cfg).numpy()
        assert np.allclose(got, np.array(want), atol=1e-6)


def test_mixing_reweighting_equals_the_mixed_mean():
    rng, vocab, mods, toks, unit_art, ranges, T, Sx = _setup(1)
    cfg = {"mod": False, "mix": True, "heads": 1}
    b = TA.TokenBatch(T, unit_art, np.array([0, 1]), np.zeros((2, 2)), "cpu")
    mu, sd = torch.zeros(5), torch.ones(5)
    P = _params(cfg, rng)
    P["Aq"], P["Ak"] = torch.randn(TA.DK, 5), torch.randn(TA.DK, 5)
    P["pos"], P["gamma"] = torch.randn(2 * TA.WINDOW), torch.tensor(0.7)
    got, det = TA.unit_bias(P, b, Sx, mu, sd, cfg, details=True)
    # explicit x' = x + gamma (sum a x_s - x) for every content word, then the unit mean
    kind, ids, unit = b.kind.numpy(), b.id.numpy(), b.unit.numpy()
    X = np.zeros((len(kind), 5))
    X[kind == 0] = Sx.numpy()[ids[kind == 0]]
    A = det["A"].numpy()
    Xp = X.copy()
    for t in range(len(kind)):
        if kind[t] != 0 or A[t].sum() == 0:
            continue
        mix = sum(A[t, i] * X[t + o] for i, o in enumerate(TA._offs()) if 0 <= t + o < len(kind))
        Xp[t] = X[t] + 0.7 * (mix - X[t])
    want = np.array([Xp[(unit == u) & (kind == 0)].mean(0) for u in range(3)])
    assert np.allclose(got.numpy(), want, atol=1e-5)


def test_a_negative_modifier_flips_the_next_word():
    rng, vocab, mods, toks, unit_art, ranges, T, Sx = _setup(2)
    cfg = {"mod": True, "mix": False, "heads": 1}
    b = TA.TokenBatch(T, unit_art, np.array([0]), np.zeros((1, 2)), "cpu")
    mu, sd = torch.zeros(5), torch.ones(5)
    P = _params(cfg, rng)
    P["m"] = torch.tensor([-2.0, 0.0])                       # 不 = -2
    r = torch.zeros(2 * TA.WINDOW)
    r[TA._offs().index(-1)] = 1.0                            # acts on the word right after it
    P["r"], P["v"] = r, torch.full((5,), 20.0)               # every axis (u = 1)
    _, det = TA.unit_bias(P, b, Sx, mu, sd, cfg, details=True)
    F = det["F"].numpy()
    assert np.isclose(F[2], -2.0) and np.allclose(F[[0, 3, 4]], 0)   # w2 follows 不
    got = TA.unit_bias(P, b, Sx, mu, sd, cfg).numpy()[0]
    x = Sx.numpy()
    want = (x[1] - x[2] + x[3] + x[4]) / 4                   # w2 flipped: 1 + (-2) = -1
    assert np.allclose(got, want, atol=1e-6)


def test_gradients_reach_every_new_part():
    rng, vocab, mods, toks, unit_art, ranges, T, Sx = _setup(3)
    cfg = {"mod": True, "mix": True, "heads": 1}
    b = TA.TokenBatch(T, unit_art, np.array([0, 1]), np.array([[1.0, 0.0], [0.0, 1.0]]), "cpu")
    P = TA.init_params({"W": rng.normal(size=(2, 5)), "b": np.zeros(2), "Q": rng.normal(size=(2, 5))}, 2, 5, cfg, 1,
                       "cpu")
    P["gamma"] = torch.tensor(0.3)
    P["m"] = torch.tensor([0.5, -0.5])
    for v in P.values():
        v.requires_grad_(True)
    mu, sd = torch.zeros(5), torch.ones(5)
    lg, _ = TA.logits(P, b, Sx, mu, sd, mu, sd, cfg)
    torch.nn.functional.binary_cross_entropy_with_logits(lg, b.Y).backward()
    for k in ["m", "r", "v", "Aq", "Ak", "pos", "gamma"]:
        assert P[k].grad is not None and float(P[k].grad.abs().sum()) > 0, k


def test_training_learns_a_negation():
    """Articles mention the frame word w0; a label holds only when w0 is not right after 不.
    Starting from the plain mean, the modifier for 不 must turn negative."""
    rng = np.random.default_rng(7)
    vocab = {f"w{i}": i for i in range(30)}
    mods = ["不", "但"]
    toks, Y = [], []
    for _ in range(600):
        t = [f"w{j}" for j in rng.integers(1, 30, 30)]
        neg = rng.random() < 0.5
        for _ in range(4):
            pos = rng.integers(1, 29)
            t[pos] = "w0"
            if neg:
                t[pos - 1] = "不"
        toks.append(t)
        Y.append([0 if neg else 1])
    Y = np.array(Y)
    unit_art = np.arange(600)
    ranges = [(0, 30)] * 600
    T = TA.build_tokens(toks, unit_art, ranges, vocab, mods)
    S = np.zeros((30, 3))
    S[0, 0] = 1.0                                               # axis 0: the frame word
    S[1:, 1:] = rng.normal(size=(29, 2))
    Sx = torch.tensor(S, dtype=torch.float32)
    mu, sd = np.array([0.13, 0.0, 0.0]), np.array([0.07, 1.0, 1.0])
    stats = tuple(torch.tensor(x, dtype=torch.float32) for x in (mu, sd, mu, sd))
    base = {"W": np.array([[1.0, 0.0, 0.0]]), "b": np.zeros(1), "Q": np.zeros((1, 3))}
    cfg = {"base": "s1", "mod": True, "mix": False, "heads": 1}
    old = TA.MAX_EPOCHS
    TA.MAX_EPOCHS = 40
    try:
        P, S_hold, rec = TA.train(T, unit_art, np.arange(450), np.arange(450, 600), Y, Sx, stats, base,
                                  np.array([True]), cfg, 0.0, 2, 1, "cpu")
    finally:
        TA.MAX_EPOCHS = old
    assert rec["hold_loss_best"] < rec["hold_loss_start"] and float(P["m"][0]) < -0.3
    assert np.allclose(P["W"].numpy(), base["W"])                  # the base stays frozen
