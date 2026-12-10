"""S6 ours_context (Plan G): word weights and modifiers on top of main (python -m pytest tests)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import test_frames                                        # noqa: E402
from test_frames import ALL, frames_run                   # noqa: E402
from test_predict import _predict, _with_splits           # noqa: E402

from steps.s6_frame_model import context as CX            # noqa: E402

cfg = test_frames.cfg      # the shared made-up datasets (a pytest fixture)


def _toy(seed=0, n_art=12, p=5, K=3):
    rng = np.random.default_rng(seed)
    vocab_list = [f"w{i}" for i in range(20)]
    vocab = {w: i for i, w in enumerate(vocab_list)}
    mods = ["不", "很"]
    toks = [list(rng.choice(vocab_list + mods + ["123"], 30)) for _ in range(n_art)]
    Sw = rng.normal(size=(20, p)).astype(np.float32)
    W = rng.normal(size=(K, p))
    mu, sd = rng.normal(size=p) * 0.1, np.abs(rng.normal(size=p)) + 0.5
    base = CX.Base(W, mu, sd, np.ones(K, bool), np.ones(K), np.zeros(K), Sw, "cpu")
    T = CX.kept_tokens(toks, vocab, mods)
    return toks, vocab, mods, Sw, W, mu, sd, base, T


def test_starts_exactly_as_main():
    toks, vocab, mods, Sw, W, mu, sd, base, T = _toy()
    P = CX.init_params(len(vocab), len(mods), Sw.shape[1], "cpu")
    S, R = CX.score_articles(P, T, np.arange(len(toks)), base, "cpu")
    X = np.vstack([Sw[[vocab[t] for t in tk if t in vocab]].mean(0) for tk in toks])   # S5's bias
    assert np.allclose(S, ((X - mu) / sd) @ W.T, atol=1e-4)
    assert np.allclose(R, (X - mu) / sd, atol=1e-5)


def test_word_weights_and_modifiers_match_their_explicit_form():
    toks, vocab, mods, Sw, W, mu, sd, base, T = _toy(1)
    P = CX.init_params(len(vocab), len(mods), Sw.shape[1], "cpu")
    rng = np.random.default_rng(2)
    om, m, v = rng.normal(size=len(vocab)), np.array([0.8, -0.4]), rng.normal(size=Sw.shape[1])
    P["omega"], P["m"], P["v"] = (torch.tensor(x, dtype=torch.float32) for x in (om, m, v))
    S, R = CX.score_articles(P, T, np.arange(len(toks)), base, "cpu")
    r = dict(zip(CX.OFFSETS, [0.125, 0.25, 0.5, 1, 1, 0.5, 0.25, 0.125]))
    u = 1 / (1 + np.exp(-v))
    for a, tk in enumerate(toks):
        kept = [t for t in tk if t in vocab or t in mods]                 # 123 is left out
        zs, ws = [], []
        for i, t in enumerate(kept):
            if t not in vocab:
                continue
            z = (Sw[vocab[t]] - mu) / sd
            F = sum(m[mods.index(kept[i + o])] * r[o] for o in CX.OFFSETS
                    if 0 <= i + o < len(kept) and kept[i + o] in mods)
            zs.append(z + F * z * u)
            ws.append(np.exp(om[vocab[t]]))
        ws = np.array(ws) / np.sum(ws)
        want = (ws[:, None] * np.array(zs)).sum(0)
        assert np.allclose(R[a], want, atol=1e-4)
        assert np.allclose(S[a], want @ W.T, atol=1e-3)


def test_gradients_reach_every_part():
    toks, vocab, mods, Sw, W, mu, sd, base, T = _toy(3)
    P = CX.init_params(len(vocab), len(mods), Sw.shape[1], "cpu")
    P["m"] = torch.tensor([0.5, -0.5])
    P["omega"] = 0.1 * torch.randn(len(vocab))
    for x in P.values():
        x.requires_grad_(True)
    B = CX.Batch(T, np.arange(len(toks)), "cpu", (np.random.default_rng(0).random((len(toks), 3)) < 0.4).astype(int))
    score = CX.forward(P, B, base)[0]
    torch.nn.functional.binary_cross_entropy_with_logits(score, B.Y).backward()
    for k in ("omega", "m", "r_far", "v"):
        assert P[k].grad is not None and float(P[k].grad.abs().sum()) > 0, k


def test_pieces_give_the_batch_gradient_and_scores():
    """Splitting a batch by token count changes memory, not results."""
    toks, vocab, mods, Sw, W, mu, sd, base, T = _toy(4, n_art=10)
    arts = np.arange(10)
    pieces = list(CX._pieces(T, arts, 70))
    assert len(pieces) > 2 and np.array_equal(np.concatenate(pieces), arts)
    Y = (np.random.default_rng(1).random((10, 3)) < 0.4).astype(int)
    grads = []
    for parts in ([arts], pieces):
        P = CX.init_params(len(vocab), len(mods), Sw.shape[1], "cpu")
        P["m"], P["omega"] = torch.tensor([0.5, -0.5]), 0.1 * torch.ones(len(vocab))
        for x in P.values():
            x.requires_grad_(True)
        for part in parts:
            B = CX.Batch(T, part, "cpu", Y)
            lg = CX.forward(P, B, base)[0]
            (torch.nn.functional.binary_cross_entropy_with_logits(lg, B.Y) * (B.n / 10)).backward()
        grads.append({k: P[k].grad.clone() for k in P})
    for k in grads[0]:
        assert torch.allclose(grads[0][k], grads[1][k], atol=1e-6), k
    P = CX.init_params(len(vocab), len(mods), Sw.shape[1], "cpu")
    S1, _ = CX.score_articles(P, T, arts, base, "cpu")
    S2, _ = CX.score_articles(P, T, arts, base, "cpu", max_tokens=70)
    assert np.allclose(S1, S2, atol=1e-5)


def test_fit_on_train_and_predict_valid_and_test(cfg):
    from common.io import read_jsonl
    from common.paths import data_path
    from steps.s2_preprocess import load_articles
    from steps.s6_frame_model import load_predictions, predict
    c, W = cfg
    splits = _with_splits(c)
    c["news"]["frames"].update(random_sets=0, permutations=5, final_models=["ours", "ours_context"],
                               context={"max_epochs": 3, "patience": 2, "device": "cpu", "lambdas": [0.001]},
                               predict={"model": "ours_context"})
    frames_run(c["news"], W)
    out = c["news"].step_dir("frames") / "models"
    z = np.load(out / "ours_context.npz")
    meta = json.loads((out / "ours_context.json").read_text(encoding="utf-8"))
    assert meta["fit_splits"] == ["train"] and meta["base"] == "ours"
    assert set(z["article_ids"]) <= set(splits["train"]) and set(z["held_ids"]) < set(z["article_ids"])
    assert len(z["omega"]) == meta["vocabulary"] and z["held_scores"].shape == (meta["held"], len(ALL))
    rows = _predict(c["news"])
    got = {r["article_id"] for r in rows}
    learned = set(z["article_ids"]) - set(z["held_ids"])
    assert not got & learned                                              # never scored in-sample
    assert {r["article_id"] for r in rows if r["split"] in ("valid", "test")} == \
        (set(splits["valid"]) | set(splits["test"])) & got
    assert rows[0]["model_version"].startswith("ours_context-")
    con = read_jsonl(data_path("s6", "contributions", 1, dataset="news"))
    score = {(r["article_id"], f): s for r in rows for f, s in r["scores"].items()}
    for r in con:
        assert abs(sum(a["contribution"] for a in r["axes"]) + r["rest"] - score[(r["article_id"], r["frame"])]) < 1e-4
        assert "words" in r and len(r["words"]) <= 10
    cmp = (c["news"].step_dir("frames") / "predict" / "valid_compare.csv")
    assert cmp.exists() and (c["news"].step_dir("frames") / "predict" / "valid_report_ours_context.csv").exists()
    assert load_predictions(dataset="news") == rows
    # one article through the public interface equals the batch
    toks = {a["article_id"]: a["tokens"] for a in load_articles(dataset="news")}
    r0 = next(r for r in rows if r["score_source"] == "held_out")
    one = predict(dataset="news", tokens=toks[r0["article_id"]], model="ours_context")
    for f in ALL:
        if one["scores"][f] is not None:
            assert abs(one["scores"][f] - r0["scores"][f]) < 1e-4
            assert abs(sum(one["contribution"][f].values()) - one["scores"][f]) < 1e-4
    with pytest.raises(ValueError, match="tokens"):
        predict({"x": 1.0}, dataset="news", model="ours_context")
