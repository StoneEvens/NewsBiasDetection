"""Plan E stage 5 (steps/s6_frame_model/experiments/residual_layers.py). Needs PyTorch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from steps.s6_frame_model.experiments import residual_layers as RL  # noqa: E402
from steps.s6_frame_model.experiments import token_attention as TA  # noqa: E402
from steps.s6_frame_model.frames import Projection  # noqa: E402


def test_position_buckets():
    b = RL.position_buckets(np.array([0] + [1] * 15 + [2, 2]))
    assert b[0] == 0                                   # single unit: first, not last
    assert b[1:16].tolist() == [0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 6]
    assert b[16:].tolist() == [0, 6]


def _world(seed=0, n=40, p=6, K=2):
    rng = np.random.default_rng(seed)
    V = 25
    vocab = {f"w{i}": i for i in range(V)}
    mods = ["不", "但"]
    toks, ranges, unit_art = [], [], []
    for a in range(n):
        t = [f"w{j}" if rng.random() > 0.15 else str(rng.choice(mods)) for j in rng.integers(0, V, 40)]
        toks.append(t)
        cut = int(rng.integers(10, 30))
        ranges += [(0, cut), (cut, 40)]
        unit_art += [a, a]
    unit_art = np.array(unit_art)
    S = rng.normal(size=(V, p))
    X = np.array([np.mean([S[vocab[w]] for w in t if w in vocab], axis=0) for t in toks])
    Y = (rng.random((n, K)) < 0.4).astype(int)
    m = Projection().fit(X, Y, 3)
    T = TA.build_tokens(toks, unit_art, ranges, vocab, mods)
    T["bucket"] = RL.position_buckets(unit_art)
    return rng, m, X, Y, T, unit_art, torch.tensor(S, dtype=torch.float32), mods


def _tb(T, unit_art, arts, Y):
    tb = TA.TokenBatch(T, unit_art, arts, Y[arts], "cpu")
    tb.buckets = torch.from_numpy(T["bucket"][tb.unit_global])
    return tb


def test_every_arm_starts_at_main():
    rng, m, X, Y, T, unit_art, Sx, mods = _world()
    alpha, b = np.array([1.5, 0.7]), np.array([-0.3, 0.2])
    base = RL.Base(m, alpha, b, "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    want = alpha * m.score(X) + b
    inits = (np.full(2, 0.5), np.ones(2), np.ones(2))
    for arm, layers in RL.ARMS.items():
        P = RL.init_params(layers, 2, 6, 2, *inits, "cpu")
        got = RL.article_logits(P, tb, Sx, base, layers, tb.buckets).numpy()
        assert np.allclose(got[:, m.ok], want[:, m.ok], atol=1e-4), arm


def test_ffn_in_frame_space_equals_the_explicit_block():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(1)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    P = RL.init_params(("ffn",), 2, 6, 2, np.array([0.1, -0.2]), np.ones(2), np.ones(2), "cpu")
    P["beta"] = torch.tensor([0.8, -0.5])
    got = RL.article_logits(P, tb, Sx, base, ("ffn",), tb.buckets).numpy()
    # explicit: z' = z + sum_f beta_f max(0, W_f z - theta_f) E_f, then main on the article mean of z'
    kind, ids, unit = tb.kind.numpy(), tb.id.numpy(), tb.unit.numpy()
    art = tb.unit_art.numpy()[unit]
    W, E = base.W.numpy(), base.E.numpy()
    Z = (Sx.numpy()[ids[kind == 0]] - m.mu) / m.sd
    H = np.maximum(0, Z @ W.T - np.array([0.1, -0.2]))
    Zp = Z + (H * np.array([0.8, -0.5])) @ E
    a = art[kind == 0]
    want = np.array([Zp[a == i].mean(0) @ W.T for i in range(40)])
    assert np.allclose(got[:, m.ok], want[:, m.ok], atol=1e-4)


def test_layers_change_the_score_once_opened_and_get_gradients():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(2)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    layers = RL.LAYERS
    P = RL.init_params(layers, 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
    P["m"] = torch.tensor([0.5, -0.5])
    P["beta"] = torch.tensor([0.3, 0.3])
    P["g_w"], P["g_s"] = torch.tensor([0.5, 0.5]), torch.tensor([0.5, 0.5])
    P["pos"] = torch.randn(RL.N_BUCKETS, 2)
    P["M"] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    for v in P.values():
        v.requires_grad_(True)
    lg = RL.article_logits(P, tb, Sx, base, layers, tb.buckets)
    torch.nn.functional.binary_cross_entropy_with_logits(lg, tb.Y).backward()
    for k, v in P.items():
        assert v.grad is not None and float(v.grad.abs().sum()) > 0, k


def test_training_main_plus_frame_interaction_learns_a_pair():
    """Frame 1 is labelled whenever frame 0 is, though its own score says little: the
    interaction learns a positive M[1, 0]."""
    rng, m, X, Y, T, unit_art, Sx, mods = _world(3, n=300)
    Y = Y.copy()
    Y[:, 1] = Y[:, 0]
    s0 = m.score(X)
    Y[:, 0] = (s0[:, 0] > np.median(s0[:, 0])).astype(int)
    Y[:, 1] = Y[:, 0]
    m = Projection().fit(X, (np.c_[Y[:, 0], rng.random(300) < 0.5]).astype(int), 3)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    old = RL.MAX_EPOCHS
    RL.MAX_EPOCHS = 30
    try:
        P, S, rec = RL.train(T, unit_art, np.arange(220), np.arange(220, 300), Y, Sx, base, m.ok, ("inter",), 0.0,
                             (np.zeros(2), np.ones(2), np.ones(2)), 2, 1, "cpu")
    finally:
        RL.MAX_EPOCHS = old
    assert rec["hold_loss_best"] < rec["hold_loss_start"] and float(P["M"][1, 0]) > 0.2


def test_staged_training_keeps_the_parent_fixed():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(4, n=120)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    parent = RL.init_params(("ffn",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
    parent["beta"] = torch.tensor([0.4, -0.2])
    old = RL.MAX_EPOCHS
    RL.MAX_EPOCHS = 3
    try:
        P, S, rec = RL.train(T, unit_art, np.arange(90), np.arange(90, 120), Y, Sx, base, m.ok, ("ffn", "inter"), 0.0,
                             (np.zeros(2), np.ones(2), np.ones(2)), 2, 1, "cpu", frozen=parent, new_layers=("inter",))
    finally:
        RL.MAX_EPOCHS = old
    assert np.allclose(P["beta"].numpy(), [0.4, -0.2]) and "M" in P


def test_staged_arms_follow_their_parent():
    for arm, (parent, new) in RL.STAGED.items():
        assert set(RL.ARMS[arm]) == set(RL.ARMS[parent]) | set(new)


# ------------------------------------------------------------------- stage 5b (refit) ----
def test_reading_weights_sum_to_one():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(5)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    layers = RL.ARMS["block_sent_wp"]
    P = RL.init_params(layers, 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
    P["g_w"], P["g_s"], P["tau_w"], P["tau_s"] = (torch.tensor([0.4, 0.7]), torch.tensor([0.5, 0.2]),
                                                  torch.tensor([0.3, -0.2]), torch.tensor([1.0, 2.0]))
    _, det = RL.article_logits(P, tb, Sx, base, layers, tb.buckets, details=True)
    art = tb.unit_art[tb.unit].numpy()
    w = det["w_word"].numpy()
    assert np.allclose([w[art == a].sum(0) for a in range(40)], 1.0, atol=1e-5)


def test_refit_with_plain_readings_reproduces_main():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(6, n=120)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    layers = RL.ARMS["block_sent_wp"]
    P = RL.init_params(layers, 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")   # gates 0: plain average
    R = RL.readings(P, T, unit_art, np.arange(120), Y, Sx, base, layers, "cpu")
    Z = (X - m.mu) / m.sd
    assert np.allclose(R[:, 0, :], Z, atol=1e-4) and np.allclose(R[:, 1, :], Z, atol=1e-4)
    s = {"essence": "today", "blend_k": "estimate", "min_group_side": 3, "min_articles": 3}
    W, E, ok = RL.refit_main(R, Y, np.ones((120, 1)), s)
    assert np.allclose(W[ok], m.W[ok], rtol=1e-3, atol=1e-3)


# --------------------------------------------------------------- stage 5c (patterns) ----
def test_pattern_scaling_equals_the_explicit_weight():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(7)
    old = RL.K_PATTERNS
    RL.K_PATTERNS = 3
    try:
        base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
        tb = _tb(T, unit_art, np.arange(40), Y)
        P = RL.init_params(("pat",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
        assert P["d"].shape == (3,)
        P["d"] = torch.tensor([0.5, -0.3, 1.2])
        got = RL.article_logits(P, tb, Sx, base, ("pat",), tb.buckets).numpy()
    finally:
        RL.K_PATTERNS = old
    Sig = np.linalg.inv(m.precision)
    lam, vec = np.linalg.eigh(Sig)
    V = vec[:, np.argsort(lam)[::-1][:3]]
    Wd = m.E @ (m.precision + V @ np.diag([0.5, -0.3, 1.2]) @ V.T)
    want = ((X - m.mu) / m.sd) @ Wd.T
    assert np.allclose(got[:, m.ok], want[:, m.ok], atol=1e-3)


def test_stage5c_arms_exist():
    for a in RL.STAGE5C_ARMS:
        key = a[2:] if a.startswith("t_") else a
        assert key in RL.ARMS


# ------------------------------------------------------- stage 5d (per-frame patterns) ----
def test_per_frame_pattern_weights_equal_the_explicit_score():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(8)
    old = RL.K_PATTERNS
    RL.K_PATTERNS = 3
    try:
        base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
        tb = _tb(T, unit_art, np.arange(40), Y)
        P = RL.init_params(("ppat",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
        assert P["c"].shape == (2, 3)
        c = np.array([[0.5, -0.3, 1.2], [0.0, 0.8, -0.4]])
        P["c"] = torch.tensor(c, dtype=torch.float32)
        got = RL.article_logits(P, tb, Sx, base, ("ppat",), tb.buckets).numpy()
        lam = base.pattern_lam
    finally:
        RL.K_PATTERNS = old
    Sig = np.linalg.inv(m.precision)
    ev, vec = np.linalg.eigh(Sig)
    V = vec[:, np.argsort(ev)[::-1][:3]]
    Z = (X - m.mu) / m.sd
    want = Z @ m.W.T + ((Z @ V) / np.sqrt(lam)) @ c.T
    assert np.allclose(got[:, m.ok], want[:, m.ok], atol=1e-3)


# ------------------------------------------------------- stage 6 (weighted average) ----
def test_word_weights_give_the_weighted_average():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(9)
    old = RL.N_VOCAB
    RL.N_VOCAB = 25
    try:
        base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
        tb = _tb(T, unit_art, np.arange(40), Y)
        P = RL.init_params(("wordw",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
        om = rng.normal(size=25)
        P["omega"] = torch.tensor(om, dtype=torch.float32)
        got = RL.article_logits(P, tb, Sx, base, ("wordw",), tb.buckets).numpy()
        R = RL.reading_one(P, T, unit_art, np.arange(40), Y, Sx, base, ("wordw",), "cpu")
    finally:
        RL.N_VOCAB = old
    kind, ids = tb.kind.numpy(), tb.id.numpy()
    art = tb.unit_art.numpy()[tb.unit.numpy()]
    Z = (Sx.numpy()[ids] - m.mu) / m.sd
    want, want_R = [], []
    for a in range(40):
        sel = (art == a) & (kind == 0)
        w = np.exp(om[ids[sel]])
        r = (w[:, None] * Z[sel]).sum(0) / w.sum()
        want_R.append(r)
        want.append(m.W @ r)
    assert np.allclose(got[:, m.ok], np.array(want)[:, m.ok], atol=1e-3)
    assert np.allclose(R, np.array(want_R), atol=1e-4)


def test_attention_weights_start_uniform_and_get_gradients():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(10)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    P = RL.init_params(("attnw",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
    got = RL.article_logits(P, tb, Sx, base, ("attnw",), tb.buckets).numpy()
    assert np.allclose(got[:, m.ok], m.score(X)[:, m.ok], atol=1e-4)
    P["q"] = torch.randn(6)
    P["mw"] = torch.tensor([0.5, -0.5])
    for v in P.values():
        v.requires_grad_(True)
    lg = RL.article_logits(P, tb, Sx, base, ("attnw",), tb.buckets)
    torch.nn.functional.binary_cross_entropy_with_logits(lg, tb.Y).backward()
    for k in ("q", "posw", "mw", "rw"):
        assert P[k].grad is not None and float(P[k].grad.abs().sum()) > 0, k


# ------------------------------------------- stage 6b (word weights + modifiers + mixing) ----
def test_stage6b_arms_start_at_main():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(12)
    old = RL.N_VOCAB
    RL.N_VOCAB = 25
    try:
        base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
        tb = _tb(T, unit_art, np.arange(40), Y)
        for arm in ("mix", "wordw_mod", "wordw_mix", "wordw_mod_mix"):
            layers = RL.ARMS[arm]
            P = RL.init_params(layers, 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
            got = RL.article_logits(P, tb, Sx, base, layers, tb.buckets).numpy()
            assert np.allclose(got[:, m.ok], m.score(X)[:, m.ok], atol=1e-4), arm
    finally:
        RL.N_VOCAB = old


def test_mixing_is_the_explicit_neighbour_mix():
    """sum_t w_t x'_t with x'_t = x_t + gamma (sum_s a_ts x_s - x_t) equals the reweighting."""
    rng, m, X, Y, T, unit_art, Sx, mods = _world(13)
    base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
    tb = _tb(T, unit_art, np.arange(40), Y)
    P = RL.init_params(("mix",), 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
    P["mq"], P["mk"] = torch.randn(RL.MIX_DK, 6), torch.randn(RL.MIX_DK, 6)
    P["mpos"], P["mgamma"] = torch.randn(8), torch.tensor(0.4)
    s, content, Z = RL.word_scores(P, tb, Sx, base, ("mix",), return_z=True)
    zr = RL.z_rms(base, Sx)
    score, w = RL.weighted_average(P, tb, s, content, Z, ("mix",), zr)
    art = tb.unit_art[tb.unit]
    sums = torch.zeros(tb.n).index_add(0, art, w)
    assert torch.allclose(sums, torch.ones(tb.n), atol=1e-5)
    # explicit: uniform w0 over each article's content words, neighbours within +-4 tokens, same unit
    kind, unit, sn, zn = tb.kind.numpy(), tb.unit.numpy(), s.numpy(), (Z / zr).numpy()
    q, k = zn @ P["mq"].numpy().T, zn @ P["mk"].numpy().T
    offs = list(TA._offs())
    a_np = art.numpy()
    want = np.zeros((tb.n, s.shape[1]))
    n_c = np.bincount(a_np[kind == 0], minlength=tb.n)
    g = 0.4
    for t in np.flatnonzero(kind == 0):
        nb = [(i, t + o) for i, o in enumerate(offs) if 0 <= t + o < len(kind) and kind[t + o] == 0
              and unit[t + o] == unit[t]]
        x = sn[t]
        if nb:
            sc = np.array([q[t] @ k[j] / RL.MIX_DK ** 0.5 + float(P["mpos"][i]) for i, j in nb])
            a = np.exp(sc - sc.max())
            a /= a.sum()
            x = x + g * (sum(ai * sn[j] for ai, (_, j) in zip(a, nb)) - x)
        want[a_np[t]] += x / n_c[a_np[t]]
    assert np.allclose(score.numpy(), want, atol=1e-4)


def test_mixing_gets_gradients():
    rng, m, X, Y, T, unit_art, Sx, mods = _world(14)
    old = RL.N_VOCAB
    RL.N_VOCAB = 25
    try:
        base = RL.Base(m, np.ones(2), np.zeros(2), "cpu")
        tb = _tb(T, unit_art, np.arange(40), Y)
        layers = RL.ARMS["wordw_mod_mix"]
        P = RL.init_params(layers, 2, 6, 2, np.zeros(2), np.ones(2), np.ones(2), "cpu")
        P["mgamma"] = torch.tensor(0.3)
        P["omega"] = 0.1 * torch.randn(25)
        P["m"] = torch.tensor([0.5, -0.5])
        for v in P.values():
            v.requires_grad_(True)
        lg = RL.article_logits(P, tb, Sx, base, layers, tb.buckets)
        torch.nn.functional.binary_cross_entropy_with_logits(lg, tb.Y).backward()
        for k in ("mq", "mk", "mpos", "mgamma", "omega", "m"):
            assert P[k].grad is not None and float(P[k].grad.abs().sum()) > 0, k
    finally:
        RL.N_VOCAB = old
