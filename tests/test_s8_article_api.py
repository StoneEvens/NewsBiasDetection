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
