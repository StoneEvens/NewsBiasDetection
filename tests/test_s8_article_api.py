"""S8 單篇新聞分析 API（steps/s8_analysis/yanxun/article_api.py），用很小的假資料（不需要 CKIP、GPU）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.frames import FRAME_NAMES  # noqa: E402
from steps.s8_analysis.yanxun.article_api import ArticleAnalyzer  # noqa: E402

FRAMES = sorted(FRAME_NAMES)
rng = np.random.default_rng(42)


@pytest.fixture()
def root(tmp_path):
    vocab = [f"詞{i}" for i in range(40)]
    axes = pd.DataFrame({"axis_id": [f"左{j}|右{j}" for j in range(6)], "left": [f"左{j}" for j in range(6)],
                         "right": [f"右{j}" for j in range(6)], "label_left": "", "label_right": ""})
    (tmp_path / "s5" / "embed").mkdir(parents=True)
    (tmp_path / "s5" / "score").mkdir(parents=True)
    (tmp_path / "s5" / "embed" / "vocabulary.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    S = rng.uniform(-0.3, 0.3, size=(40, 6)).astype(np.float32)
    np.save(tmp_path / "s5" / "score" / "word_scores.npy", S)
    np.save(tmp_path / "s5" / "score" / "corpus_mean.npy", S.mean(0).astype(np.float64))
    axes.to_csv(tmp_path / "s5" / "score" / "axes.csv", index=False, encoding="utf-8-sig")

    feats = [1, 3, 4, 5]                                   # 模型只用部分軸，順序不同於軸表
    K, p = len(FRAMES), len(feats)
    ok = np.ones(K, bool)
    ok[3] = False
    E = rng.standard_normal((K, p))
    E[~ok] = 0
    m = {"mu": rng.normal(0, 0.01, p), "sd": rng.uniform(0.01, 0.05, p), "essence": E,
         "precision": np.eye(p), "weights": E * 2, "ok": ok, "cutoff": np.zeros(K), "share": np.full(K, 0.2),
         "train_scores": rng.standard_normal((50, K)), "train_labels": (rng.random((50, K)) < 0.2).astype(float),
         "blend_weight": np.zeros(K)}
    (tmp_path / "s6" / "models").mkdir(parents=True)
    np.savez(tmp_path / "s6" / "models" / "pooled.npz", **m)
    meta = {"labels": "test", "articles": 50, "frames": FRAMES, "threshold": "share", "essence": "blend",
            "features": [f"bias:{axes['axis_id'][j]}" for j in feats]}
    (tmp_path / "s6" / "models" / "pooled.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return tmp_path, S, m, feats


def test_scores_match_hand_calculation(root):
    path, S, m, feats = root
    a = ArticleAnalyzer(root=path)
    tokens = ["詞1"] * 3 + ["詞5", "詞7", "詞7", "不在詞彙表"]
    res = a.analyze(tokens=tokens, top_axes=3)
    counts = {1: 3, 5: 1, 7: 2}
    n = sum(counts.values())
    bias = sum(c * S[i].astype(np.float64) for i, c in counts.items()) / n
    z = (bias[feats] - m["mu"]) / m["sd"]
    want = m["weights"] @ z
    got = {f["frame"]: f for f in res["frames"]}
    for k, f in enumerate(FRAMES):
        if k == 3:
            assert got[f]["score"] is None and got[f]["explanation"] is None and not got[f]["present"]
        else:
            assert got[f]["score"] == pytest.approx(want[k], abs=1e-4)
            assert got[f]["present"] == (want[k] >= 0)
    assert res["pred_frames"] == [f["frame"] for f in res["frames"] if f["present"]]
    assert res["tokens"] == {"words": 7, "vocabulary_words": 6, "distinct_vocabulary_words": 3}
    assert any("少於" in w for w in res["warnings"])         # 6 個詞 < 30


def test_explanation_follows_essence(root):
    path, S, m, feats = root
    a = ArticleAnalyzer(root=path)
    res = a.analyze(tokens=["詞2", "詞9", "詞9", "詞30"] * 10, top_axes=2)
    f = next(x for x in res["frames"] if x["explanation"])
    k = FRAMES.index(f["frame"])
    e = m["essence"][k]
    top = np.argsort(-np.abs(e))[:2]
    axes = f["explanation"]["axes"]
    assert [x["axis_id"] for x in axes] == [f"左{feats[j]}|右{feats[j]}" for j in top]
    for x, j in zip(axes, top):
        assert x["toward"] == (f"右{feats[j]}" if e[j] > 0 else f"左{feats[j]}")
        assert x["agrees"] == (np.sign(x["article_z"]) == np.sign(e[j]))
        assert all(w["push"] > 0 for w in x["words"])


def test_needs_vocabulary_words(root):
    a = ArticleAnalyzer(root=root[0])
    with pytest.raises(ValueError):
        a.analyze(tokens=["沒有", "這些"])
    with pytest.raises(ValueError):
        a.analyze()


def test_http_api(root):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steps.s8_analysis.yanxun.article_api import create_app
    c = TestClient(create_app(ArticleAnalyzer(root=root[0])))
    assert c.get("/health").json()["frames"] == 14
    assert len(c.get("/frames").json()) == 14
    r = c.post("/analyze", json={"tokens": ["詞1", "詞2"] * 20, "top_axes": 2})
    assert r.status_code == 200 and len(r.json()["frames"]) == 14
    assert c.post("/analyze", json={"tokens": ["沒有"]}).status_code == 422


# ---------------------------------------------------- stance、intensity、standout_axes ----
def _with_reference(root):
    """在假資料上補參考分布的來源檔：Cook 10 篇 + 我們 40 篇（其中 5 篇沒有標籤，要被跳過），
    模型的 mu、sd 改成這 50 篇的平均與標準差（與真的 S6 模型一樣）。"""
    import steps.s8_analysis.yanxun.article_api as api
    path, S, m, feats = root
    r = np.random.default_rng(7)
    K = len(FRAMES)
    Bc = r.normal(0, 0.05, (10, 6)).astype(np.float32)
    Bo = r.normal(0, 0.05, (45, 6)).astype(np.float32)
    ids = [f"a{i}" for i in range(45)]
    labelled = [i for i in range(45) if i % 9 != 4]                      # 40 篇有標籤
    Yo = r.random((45, K)) < 0.3
    Yc = r.random((10, K)) < 0.3
    (path / "s4" / "cook").mkdir(parents=True)
    np.save(path / "s5" / "s5_bias_v1.npy", Bo)
    np.save(path / "s4" / "cook" / "bias.npy", Bc)
    ax = pd.read_csv(path / "s5" / "score" / "axes.csv", encoding="utf-8-sig")
    ax[["axis_id"]].to_csv(path / "s5" / "s5_axes_v1.csv", index=False)
    ax.iloc[::-1].to_csv(path / "s4" / "cook" / "axes.csv", index=False)  # 欄順序不同也要對得上
    np.save(path / "s4" / "cook" / "bias.npy", Bc[:, ::-1].copy())
    pd.DataFrame({"row": range(45), "article_id": ids}).to_csv(path / "s5" / "s5_score_rows_v1.csv", index=False)
    with open(path / "s4" / "s4_frames_llm_v2.jsonl", "w", encoding="utf-8") as fh:
        for i in range(45):
            fa = [f for k, f in enumerate(FRAMES) if Yo[i, k]] if i in labelled else None
            fh.write(json.dumps({"article_id": ids[i], "frames_all": fa}, ensure_ascii=False) + "\n")
    (path / "s3").mkdir()
    with open(path / "s3" / "s3_topics_v1.jsonl", "w", encoding="utf-8") as fh:
        for i in range(45):
            c = [12, 5, None][i % 3]
            fh.write(json.dumps({"article_id": ids[i], "cap_code": c,
                                 "cap_label": {12: "法律與犯罪", 5: "勞動"}.get(c)}, ensure_ascii=False) + "\n")
    X = np.vstack([Bc, Bo[labelled]]).astype(np.float64)[:, feats]
    Y = np.vstack([Yc, Yo[labelled]]).astype(int)
    m = dict(m, mu=X.mean(0), sd=X.std(0), train_labels=Y, train_scores=r.standard_normal((50, K)))
    np.savez(path / "s6" / "models" / "pooled.npz", **m)
    Z = (X - m["mu"]) / m["sd"]
    cap = np.array([-1] * 10 + [[12, 5, -1][i % 3] for i in labelled])
    return api, m, Z, Y.astype(bool), cap


def test_stance_intensity_and_percentiles(root):
    api, m, Z, Y, cap = _with_reference(root)
    path, S, _, feats = root
    a = ArticleAnalyzer(root=path)
    tokens = ["詞2", "詞9", "詞9", "詞30"] * 10
    res = a.analyze(tokens=tokens, cap_topic="法律與犯罪")
    assert (path / "s8" / "yanxun" / "reference" / "pooled.npz").exists()
    counts = {2: 10, 9: 20, 30: 10}
    bias = sum(c * S[i].astype(np.float64) for i, c in counts.items()) / 40
    z = (bias[feats] - m["mu"]) / m["sd"]
    E = m["essence"]

    def stance(zz, k):
        idx = np.argsort(-np.abs(E[k]), kind="stable")[:api.STANCE_AXES]
        return zz[..., idx] @ E[k, idx] / np.abs(E[k, idx]).sum()

    got = {f["frame"]: f for f in res["frames"]}
    for k, f in enumerate(FRAMES):
        if k == 3:
            assert got[f]["stance"] is None
            continue
        st = got[f]["stance"]
        assert st["value"] == pytest.approx(stance(z, k), abs=1e-3)
        assert sum(x["term"] for x in st["axes"]) == pytest.approx(stance(z, k), abs=1e-3)
        want = (stance(Z[Y[:, k]], k) < stance(z, k)).mean()
        assert st["percentile_among_frame"] == pytest.approx(want, abs=1e-3)
        assert st["reference_articles"] == Y[:, k].sum()
    I = np.sqrt((z ** 2).mean())
    It = np.sqrt((Z ** 2).mean(1))
    it = res["intensity"]
    assert it["value"] == pytest.approx(I, abs=1e-3)
    assert it["percentile"] == pytest.approx((It < I).mean(), abs=1e-3)
    if res["frames"][0]["present"]:
        k = FRAMES.index(res["frames"][0]["frame"])
        assert it["top_frame"] == FRAMES[k]
        assert it["percentile_among_top_frame"] == pytest.approx((It[Y[:, k]] < I).mean(), abs=1e-3)
    assert it["cap_topic"]["code"] == 12 and it["cap_topic"]["reference_articles"] == (cap == 12).sum()
    assert it["cap_topic"]["percentile"] == pytest.approx((It[cap == 12] < I).mean(), abs=1e-3)
    assert a.analyze(tokens=tokens, cap_topic=5)["intensity"]["cap_topic"]["label"] == "勞動"
    with pytest.raises(ValueError):
        a.analyze(tokens=tokens, cap_topic="不存在的主題")
    assert not any("參考分布" in w for w in res["warnings"])
    # 第二次直接讀快取，結果相同
    again = ArticleAnalyzer(root=path).analyze(tokens=tokens, cap_topic="12")
    assert again["intensity"] == res["intensity"]


def test_standout_axes(root, monkeypatch):
    import steps.s8_analysis.yanxun.article_api as api
    monkeypatch.setattr(api, "COVER_AXES", 2)
    path, S, m, feats = root
    a = ArticleAnalyzer(root=path)
    res = a.analyze(tokens=["詞2", "詞9", "詞9", "詞30"] * 10)
    z = np.array([x["article_z"] for x in res["standout_axes"]])
    assert len(z) == len(feats) and (np.diff(np.abs(z)) <= 1e-9).all()
    for x in res["standout_axes"]:
        j = feats.index(int(x["axis_id"].split("|")[0][1:]))
        want = [f for k, f in enumerate(FRAMES) if k != 3 and j in np.argsort(-np.abs(m["essence"][k]))[:2]]
        assert x["in_frames"] == want and x["uncovered"] == (not want)
        assert x["article_toward"] == (x["right"] if x["article_z"] > 0 else x["left"])
        assert all(w["push"] > 0 for w in x["words"]) and len(x["words"]) <= 3


def test_without_reference(root):
    res = ArticleAnalyzer(root=root[0]).analyze(tokens=["詞1", "詞2"] * 20)
    assert res["intensity"]["value"] is not None and res["intensity"]["percentile"] is None
    assert all(f["stance"]["percentile_among_frame"] is None for f in res["frames"] if f["stance"])
    assert any("參考分布" in w for w in res["warnings"])
