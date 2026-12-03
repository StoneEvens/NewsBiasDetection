"""S6 (frames) on made-up data (python -m pytest tests)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, write_jsonl_gz  # noqa: E402
from steps.s6_frame_model.frames import (Projection, bh, cohens_d, compare_halves, cutoffs, run_frames,  # noqa: E402
                             within_topic_d, word_drivers)

rng = np.random.default_rng(0)


def test_cohens_d_matches_a_direct_calculation():
    X = rng.standard_normal((40, 3))
    Y = (rng.random((40, 2)) < 0.4).astype(int)
    d = cohens_d(X, Y)
    for k in range(2):
        a, b = X[Y[:, k] == 1], X[Y[:, k] == 0]
        sd = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(X) - 2))
        assert np.allclose(d[k], (a.mean(0) - b.mean(0)) / sd)


def test_within_topic_d_removes_a_topic_only_lean():
    groups = np.array(["a"] * 20 + ["b"] * 20)
    x = np.r_[np.tile([1.1, 0.9, 0.9, 1.1], 5), np.tile([0.1, -0.1], 10)]
    y = np.r_[np.tile([1, 0], 10), np.zeros(20, dtype=int)]
    X, Y = x[:, None], y[:, None]
    assert cohens_d(X, Y)[0, 0] > 0.8
    wd, used = within_topic_d(X, Y, groups, 3)
    assert used[0] == 1 and abs(wd[0, 0]) < 1e-9


def test_bh_q_values():
    assert np.allclose(bh([0.01, 0.04, 0.03, 0.2]), [0.04, 0.16 / 3, 0.16 / 3, 0.2])


def test_word_drivers_sum_to_the_bias_difference():
    F = sp.csr_matrix(rng.integers(0, 3, (30, 8)).astype(float) + 0.01)
    S = rng.standard_normal((8, 2))
    Y = (np.arange(30) % 3 == 0).astype(int)[:, None]
    n = np.asarray(F.sum(1)).ravel()
    bias = np.asarray(F @ S) / n[:, None]
    diff = bias[Y[:, 0] == 1, 0].mean() - bias[Y[:, 0] == 0, 0].mean()
    both = word_drivers(F, S, Y, 0, 0, 1, 8) + word_drivers(F, S, Y, 0, 0, -1, 8)
    assert np.isclose(sum(c for _, c in both), diff)


def test_projection_downweights_a_noisy_copy():
    # axis 0 carries the frame cleanly; axis 1 carries it too but with large noise of its own:
    # the essence sees both, the detection weights favour the clean one
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    X = np.c_[y + 0.3 * rng.standard_normal(n), y + 3.0 * rng.standard_normal(n), rng.standard_normal(n)]
    m = Projection().fit(X, y[:, None], 5)
    assert m.E[0, 0] > 0 and m.E[0, 1] > 0
    assert m.W[0, 0] > 3 * abs(m.W[0, 1])
    assert np.isclose(m.score(X)[:, 0], ((X - m.mu) / m.sd) @ m.W[0]).all()
    few = Projection().fit(X[:20], np.r_[np.ones(3), np.zeros(17)][:, None], 5)
    assert not few.ok[0] and np.isnan(few.score(X)[:, 0]).all()


def test_share_cutoff_marks_the_frame_share():
    S = np.arange(100, dtype=float)[:, None]
    Y = np.zeros((100, 1), int)
    Y[:20] = 1
    cut = cutoffs(S, Y, "share")
    assert ((S[:, 0] >= cut[0]).mean() - 0.2) < 0.02
    Y2 = (S >= 70).astype(int)
    assert cutoffs(S, Y2, "best_f1")[0] == 70 and cutoffs(S, Y2, "precision")[0] <= 70


def test_halves_agree_when_the_lean_is_the_same():
    n = 300
    Yc, Yo = (rng.random((n, 2)) < 0.3).astype(int), (rng.random((n, 2)) < 0.3).astype(int)
    lean = rng.standard_normal((2, 20))
    Xc = Yc @ lean + rng.standard_normal((n, 20))
    Xo = Yo @ lean + rng.standard_normal((n, 20))
    Yo[:, 1] = 0
    Yo[:5, 1] = 1                                            # thin in ours
    rows = compare_halves(Xc, Yc, Xo, Yo, {"bootstrap": 30, "top_k": 5, "compare_min": 15}, rng)
    assert rows[0]["d_correlation"] > 0.8 and not rows[0]["thin"] and rows[0]["corr_low"] > 0.5
    assert rows[1]["thin"]



# ------------------------------------------------- topic essences and the blend (23 Nov) ----
def _topic_data(n_per=200, seed=1):
    """Two topics; the frame is common in topic a and rare in b. Axis 0 carries the frame inside
    each topic; axis 1 only tells the topics apart (a topic lean, not framing)."""
    r = np.random.default_rng(seed)
    g = np.array(["a"] * n_per + ["b"] * n_per)
    y = np.r_[(r.random(n_per) < 0.7), (r.random(n_per) < 0.1)].astype(int)
    X = np.c_[0.8 * y + r.standard_normal(2 * n_per), 2.0 * (g == "a") + 0.3 * r.standard_normal(2 * n_per)]
    return X, y[:, None], g


def test_within_topic_essence_drops_the_topic_lean():
    X, Y, g = _topic_data()
    today = Projection("today").fit(X, Y, 5)
    within = Projection("within_topic").fit(X, Y, 5, g)
    assert abs(today.E[0, 1]) > 0.5                         # today's essence picks up the topic axis
    assert abs(within.E[0, 1]) < 0.15 and within.E[0, 0] > 0.3
    with pytest.raises(ValueError):
        Projection("within_topic").fit(X, Y, 5)             # needs the groups


def test_blend_moves_between_today_and_within_topic():
    X, Y, g = _topic_data()
    today = Projection("today").fit(X, Y, 5).E
    within = Projection("within_topic").fit(X, Y, 5, g).E
    near_within = Projection("blend", k=1e-6).fit(X, Y, 5, g)
    near_today = Projection("blend", k=1e9).fit(X, Y, 5, g)
    assert np.allclose(near_within.E, within, atol=1e-4) and np.allclose(near_today.E, today, atol=1e-4)
    m = Projection("blend", k=10).fit(X, Y, 5, g)
    assert np.isclose(m.lam[0], m.W_eff[0] / (m.W_eff[0] + 10))
    assert np.allclose(m.E, m.lam[0] * within + (1 - m.lam[0]) * today)


def test_estimated_k_is_positive_and_shrinks_little_with_plenty_of_data():
    X, Y, g = _topic_data(n_per=1000)
    m = Projection("blend", k="estimate").fit(X, Y, 5, g)
    assert np.isfinite(m.k) and m.k > 0 and m.lam[0] > 0.9
    small = Projection("blend", k="estimate").fit(*[a[::20] for a in (X, Y)], 5, g[::20])
    assert small.lam[0] < m.lam[0]                          # fewer articles: more weight on today's


def test_blend_without_usable_topics_is_todays_essence():
    X, Y, _ = _topic_data()
    g = np.array([f"t{i}" for i in range(len(X))])          # every article its own topic: no comparison
    m = Projection("blend", k="estimate").fit(X, Y, 5, g)
    assert m.lam[0] == 0 and np.allclose(m.E, Projection("today").fit(X, Y, 5).E)


def test_coder_comparison_rows():
    from steps.s6_frame_model.frames import coder_comparison
    Y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    c1 = np.array([[1, 0], [1, 1], [0, 0], [0, 0]])
    c2 = np.array([[1, 0], [0, 1], [0, 1], [0, 0]])
    rows = coder_comparison(Y, Y.astype(bool), c1, c2, ["F1", "F2"])
    allr = rows[-1]
    assert allr["frame"] == "ALL" and allr["f1_final"] == 1.0
    assert np.isclose(allr["f1_coders_mean"], (allr["f1_coder1"] + allr["f1_coder2"]) / 2)
    assert np.isclose(allr["coder1_vs_coder2"], 2 * 2 / (3 + 3))

FRAMES = ["Economic", "Morality"]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    n_c, n_o, n_ax, n_words = 120, 100, 6, 30
    vocab = [f"w{i}" for i in range(n_words)]
    W = rng.standard_normal((n_words, 16))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    conf = {"output_dir": str(tmp_path / "output"),
            "frames": {"cv_folds": 3, "inner_folds": 3, "random_sets": 3, "bootstrap": 30, "eval_bootstrap": 30,
                       "permutations": 100, "top_k": 2, "check_per_pole": 2, "curve_resamples": 2,
                       "dataset_file": str(tmp_path / "dataset.csv")}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")

    def half(n):
        Y = np.zeros((n, 2), dtype=int)
        Y[: n // 3, 0] = 1                                # Economic leans right on axis 0
        Y[::4, 1] = 1                                     # Morality: noise
        B = rng.standard_normal((n, n_ax)) * 0.01
        B[:, 0] += Y[:, 0] * 0.03
        return Y, B, np.abs(rng.standard_normal((n, n_ax))) * 0.001
    Yc, Bc, Ic = half(n_c)
    Yo, Bo, Io = half(n_o)
    cook = c.step_dir("cook")
    ids = [f"c{i}" for i in range(n_c)]
    np.save(cook / "bias.npy", Bc.astype(np.float32))
    np.save(cook / "intensity.npy", Ic.astype(np.float32))
    pd.DataFrame({"doc_id": ids}).to_csv(cook / "docs.csv", index=False)
    pd.DataFrame(Yc, columns=FRAMES).assign(doc_id=ids)[["doc_id"] + FRAMES].to_csv(cook / "labels.csv", index=False)
    pd.DataFrame({"axis_id": [f"l{j}|r{j}" for j in range(n_ax)], "left": [f"l{j}" for j in range(n_ax)],
                  "right": [f"r{j}" for j in range(n_ax)]}).to_csv(cook / "axes.csv", index=False)
    write_jsonl_gz(cook / "articles.jsonl.gz", [{"doc_id": d, "tokens": list(rng.choice(vocab, 40))} for d in ids])
    split = np.where(rng.permutation(n_c) < 40, "test", "train")
    pd.DataFrame({"web_link": ids, "dataset_splits": split}).to_csv(tmp_path / "dataset.csv", index=False)
    # ours, through the contract files (Plan C): 150 scored articles, 99 of them labelled
    monkeypatch.setenv("NBD_DATA", str(tmp_path / "output"))
    from common.frames import FRAME_NAMES
    from common.io import write_jsonl
    from common.paths import data_path
    oid = [f"o{i}" for i in range(150)]
    Ball = rng.standard_normal((150, n_ax)) * 0.01
    Iall = np.abs(rng.standard_normal((150, n_ax))) * 0.001
    lab_rows = rng.permutation(150)[:n_o]
    Ball[lab_rows], Iall[lab_rows] = Bo, Io
    for f in ("s2", "s3", "s4", "s5"):
        (tmp_path / "output" / f).mkdir(parents=True, exist_ok=True)
    write_jsonl(data_path("s2", "articles", 2),
                [{"article_id": a, "url": f"https://x/{a}", "outlet": "x", "tokens": list(rng.choice(vocab, 40))}
                 for a in oid])
    codes = [(1, 1), (2, 2), (1, 2), (None, 2), (None, None)]
    write_jsonl(data_path("s3", "topics", 1),
                [{"article_id": a, "cap_code_qa": codes[i % 5][0], "cap_code_gm": codes[i % 5][1]}
                 for i, a in enumerate(oid)])
    write_jsonl(data_path("s4", "frames_llm", 2),
                [{"article_id": oid[r], "frames_all": [f for f, y in zip(FRAMES, Yo[i]) if y],
                  "votes": {"qa": {f: 0 for f in FRAME_NAMES}, "gm": {f: 0 for f in FRAME_NAMES}}}
                 for i, r in enumerate(lab_rows) if i > 0])          # one labelled article has no vote
    axes_ids = [f"l{j}|r{j}" for j in range(n_ax)]
    pd.DataFrame({"axis_id": axes_ids, "axes_version": "t"}).to_csv(data_path("s5", "axes", 1, "csv"), index=False)
    pd.DataFrame({"row": range(150), "article_id": oid}).to_csv(data_path("s5", "score_rows", 1, "csv"), index=False)
    np.save(data_path("s5", "bias", 1, "npy"), Ball.astype(np.float32))
    np.save(data_path("s5", "intensity", 1, "npy"), Iall.astype(np.float32))
    data_path("s5", "vocabulary", 1, "txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    np.save(data_path("s5", "word_scores", 1, "npy"), rng.standard_normal((n_words, n_ax)).astype(np.float32))
    pd.DataFrame({"set": "cook", "doc_id": ids, "group": ["economy", "politics"] * (n_c // 2)}).to_csv(
        cook / "topics.csv", index=False)
    return c, W


def test_frames_step_end_to_end(cfg):
    c, W = cfg
    ev = run_frames(c, W=W)
    out = c.step_dir("frames")
    assert set(ev["design"]) == {"A", "B", "C"} and set(ev["feature_set"]) == {"axes", "topic_only", "mean_vector"}
    for d, n_test in (("A", 40), ("B", 99), ("C", 99)):
        eco = ev[(ev.design == d) & (ev.feature_set == "axes") & (ev.frame == "Economic")].iloc[0]
        assert eco["auc"] > 0.9 and eco["articles"] == n_test     # the planted lean is found
        allr = ev[(ev.design == d) & (ev.feature_set == "axes") & (ev.frame == "ALL")].iloc[0]
        assert allr["f1_low"] <= allr["f1"] <= allr["f1_high"]
    halves = pd.read_csv(out / "halves.csv")
    assert halves.set_index("frame").at["Economic", "d_correlation"] > 0.8
    rnd = pd.read_csv(out / "random_axes.csv")
    assert len(rnd) == 3 * 4 and set(rnd[rnd["set"] == "ours"]["design"]) == {"A", "B", "C"}
    assert set(pd.read_csv(out / "learning_curve.csv")["share_of_training"]) == {0.25, 0.5, 0.75, 1.0}
    prof = pd.read_csv(out / "frame_profiles.csv")
    top = prof[(prof.frame == "Economic") & (prof.score == "bias")].iloc[0]
    assert top["axis_id"] == "l0|r0" and top["d"] > 1 and top["d_ours"] > 1 and top["weight_final"] > 0
    assert prof[prof.score == "intensity"]["weight_final"].isna().all()
    for kind, n in (("pooled", 219), ("cook_coders", 120)):
        m = np.load(out / "models" / f"{kind}.npz")
        assert m["weights"].shape == (2, 6) and m["train_scores"].shape == (n, 2) and m["cutoff"].shape == (2,)
        meta = json.loads((out / "models" / f"{kind}.json").read_text(encoding="utf-8"))
        assert meta["frames"] == FRAMES and meta["articles"] == n
    chk = pd.read_csv(out / "profile_check.csv")
    assert len(chk[chk.frame == "Economic"]) == 4
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert "A:axes" in info["evaluation"] and info["ours_articles"] == 99


def test_marked_profile_check_is_kept_and_options_run(cfg):
    c, W = cfg
    c["frames"].update(random_sets=0, learning_curve=False, permutations=5, designs=["A", "C"],
                       features="bias_intensity", threshold="best_f1")
    run_frames(c, W=W)
    out = c.step_dir("frames")
    chk = pd.read_csv(out / "profile_check.csv", dtype=str, keep_default_na=False)
    chk.loc[0, "makes_sense"] = "y"
    chk.to_csv(out / "profile_check.csv", index=False, encoding="utf-8-sig")
    ev = run_frames(c, W=W)
    assert set(ev["design"]) == {"A", "C"}
    assert pd.read_csv(out / "profile_check.csv", dtype=str)["makes_sense"].iloc[0] == "y"
    assert (out / "profile_check_new.csv").exists()
    m = np.load(out / "models" / "pooled.npz")
    assert m["weights"].shape == (2, 12)


def test_refined_design_runs_with_axis_sets_and_coders(cfg, tmp_path):
    """Decided 23 Nov: blend with estimated k, designs A and B, an axis set per design, final
    models ours + cook_coders, scores against each coder, the top axes per frame."""
    c, W = cfg
    pd.DataFrame({"axis_id": ["l0|r0", "l2|r2", "l4|r4"], "left": ["l0", "l2", "l4"],
                  "right": ["r0", "r2", "r4"]}).to_csv(tmp_path / "set_a.csv", index=False)
    ds = pd.read_csv(tmp_path / "dataset.csv")
    labels = pd.read_csv(c.step_dir("cook") / "labels.csv")
    lab = labels.set_index("doc_id").loc[ds["web_link"]]
    ds["annotator_1"] = [",".join(f for f in FRAMES if r[f]) for _, r in lab.iterrows()]
    ds["annotator_2"] = ["Economic" if r["Economic"] else "" for _, r in lab.iterrows()]
    ds.to_csv(tmp_path / "dataset.csv", index=False)
    c["frames"].update(essence="blend", blend_k="estimate", designs=["A", "B"], random_sets=2,
                       axis_sets={"A": str(tmp_path / "set_a.csv")}, final_models=["ours", "cook_coders"],
                       explain_top=3, learning_curve=True)
    ev = run_frames(c, W=W)
    out = c.step_dir("frames")
    assert set(ev["design"]) == {"A", "B"}
    eco = ev[(ev.design == "B") & (ev.feature_set == "axes") & (ev.frame == "Economic")].iloc[0]
    assert eco["auc"] > 0.9
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["features_per_design"] == {"A": 3, "B": 6}
    assert info["blend_k"]["ours"] is not None and info["blend_k"]["ours"] > 0
    co = pd.read_csv(out / "coders.csv").set_index("frame")
    assert {"f1_final", "f1_coder1", "f1_coder2", "coder1_vs_coder2"} <= set(co.columns) and "ALL" in co.index
    assert np.load(out / "models" / "ours.npz")["weights"].shape == (2, 6)
    assert np.load(out / "models" / "cook_coders.npz")["weights"].shape == (2, 3)
    top = pd.read_csv(out / "frame_essence_top3.csv")
    assert top[top.frame == "Economic"].iloc[0]["axis_id"] == "l0|r0" and top.groupby("frame").size().max() == 3
    assert "weight" not in top.columns and top["reviewed"].dtype == bool
    c["frames"]["axis_sets"] = {"A": str(tmp_path / "missing_axes.csv")}
    pd.DataFrame({"axis_id": ["zz|yy"], "left": ["zz"], "right": ["yy"]}).to_csv(tmp_path / "missing_axes.csv", index=False)
    with pytest.raises(RuntimeError, match="were not scored"):
        run_frames(c, W=W)


def test_topic_half_weights():   # Plan C, decided 3 Dec
    from steps.s6_frame_model.frames import group_matrix, topic_weights
    assert topic_weights((3, 3)) == {"cap:3": 1.0}
    assert topic_weights((3, 7)) == {"cap:3": 0.5, "cap:7": 0.5}
    assert topic_weights((None, 7)) == {"cap:7": 0.5} and topic_weights((None, None)) == {}
    G = group_matrix([topic_weights((3, 7)), {}], ["cap:3", "cap:7"])
    assert G.tolist() == [[0.5, 0.5], [0.0, 0.0]]


def test_weights_of_one_match_the_labels():
    """A one-hot weight matrix gives the same essences as group labels; doubling every weight
    changes neither the within-topic d nor the essence (only counts scale)."""
    X, Y, g = _topic_data()
    G = (np.asarray(g)[:, None] == np.array(sorted(set(g)))[None, :]).astype(float)
    a = Projection("within_topic").fit(X, Y, groups=g)
    b = Projection("within_topic").fit(X, Y, groups=G)
    assert np.allclose(a.E, b.E)
    d1, _ = within_topic_d(X, Y, G, 3)
    d2, _ = within_topic_d(X, Y, 2 * G, 3)
    assert np.allclose(np.nan_to_num(d1), np.nan_to_num(d2), atol=1e-2)
