"""S6 predictions (Plan F) on made-up data (python -m pytest tests)."""
import json

import numpy as np
import pytest

import test_frames
from test_frames import ALL, frames_run

cfg = test_frames.cfg      # the shared made-up datasets (a pytest fixture)


def _with_splits(c):
    """Our articles: every third one valid or test (the rest train); returns {split: ids}."""
    from common.io import read_jsonl, write_jsonl
    from common.paths import data_path
    path = data_path("s2", "articles", 2, dataset="news")
    arts = list(read_jsonl(path))
    for i, a in enumerate(arts):
        a["split"] = "train" if i % 3 else ("valid" if i % 2 else "test")
    write_jsonl(path, arts, overwrite=True)
    out = {}
    for a in arts:
        out.setdefault(a["split"], []).append(a["article_id"])
    return out


def _predict(c):
    import os

    from steps.s6_frame_model.predict import run_predict
    os.environ["NBD_DATASET"] = c.dataset
    try:
        return run_predict(c)
    finally:
        os.environ.pop("NBD_DATASET", None)


@pytest.fixture
def predicted(cfg):
    c, W = cfg
    splits = _with_splits(c)
    c["news"]["frames"].update(random_sets=0, permutations=5)
    frames_run(c["news"], W)
    return c["news"], splits, _predict(c["news"])


def test_predictions_cover_valid_and_test_with_the_model_learned_on_train(predicted):
    from common.io import read_jsonl
    from common.paths import data_path
    c, splits, rows = predicted
    assert {r["article_id"] for r in rows} == set(splits["valid"]) | set(splits["test"])   # all scored here
    assert {r["score_source"] for r in rows} == {"held_out"}
    m = np.load(c.step_dir("frames") / "models" / "ours.npz")
    assert set(m["article_ids"]) <= set(splits["train"])                     # learned from train only
    r = rows[0]
    assert set(r["scores"]) == set(ALL) and set(r["probabilities"]) == set(ALL)
    assert r["model_version"].startswith("ours-") and r["profile_version"] == r["model_version"]
    cut = dict(zip(ALL, m["cutoff"]))
    for row in rows:                                                          # marked = score passes the cut-off
        for f in ALL:
            sc = row["scores"][f]
            if sc is None:
                assert f not in row["pred_frames"]
            elif abs(sc - cut[f]) > 1e-5:
                assert (f in row["pred_frames"]) == (sc >= cut[f])
    assert data_path("s6", "predictions", 1, dataset="news").with_suffix(".md").exists()
    assert list(read_jsonl(data_path("s6", "predictions", 1, dataset="news"))) == rows


def test_contributions_add_up_to_the_score(predicted):
    from common.io import read_jsonl
    from common.paths import data_path
    c, splits, rows = predicted
    con = read_jsonl(data_path("s6", "contributions", 1, dataset="news"))
    assert con, "some frame should be marked"
    score = {(r["article_id"], f): s for r in rows for f, s in r["scores"].items()}
    for r in con:
        total = sum(a["contribution"] for a in r["axes"]) + r["rest"]
        assert abs(total - score[(r["article_id"], r["frame"])]) < 1e-5
        assert r["frame"] in next(p for p in rows if p["article_id"] == r["article_id"])["pred_frames"]


def test_predict_one_article_matches_the_batch(predicted):
    from steps.s5_microframe import load_scores
    from steps.s6_frame_model import predict
    c, splits, rows = predicted
    a = rows[0]["article_id"]
    sc = load_scores(article_ids=[a], feature="bias", dataset="news")
    one = predict(dict(zip(sc["axis_ids"], sc["bias"][0].tolist())), dataset="news")
    for f in ALL:
        assert (one["scores"][f] is None) == (rows[0]["scores"][f] is None)
        if one["scores"][f] is not None:
            assert abs(one["scores"][f] - rows[0]["scores"][f]) < 1e-5
            assert abs(sum(one["contribution"][f].values()) - one["scores"][f]) < 1e-6
    assert one["pred_frames"] == rows[0]["pred_frames"] and one["model_version"] == rows[0]["model_version"]
    with pytest.raises(KeyError):
        predict({"nope": 1.0}, dataset="news")


def test_load_predictions_and_the_valid_report(predicted):
    import pandas as pd

    from steps.s6_frame_model import load_predictions
    c, splits, rows = predicted
    got = load_predictions(dataset="news")
    assert got == rows and load_predictions(model_version="other", dataset="news") == []
    rep = pd.read_csv(c.step_dir("frames") / "predict" / "valid_report.csv")
    assert rep.iloc[-1]["frame"] == "ALL" and 0 < rep.iloc[-1]["articles"] <= len(splits["valid"])
    eco = rep[rep.frame == "Economic"].iloc[0]
    assert eco["auc"] > 0.8                                                   # the planted lean, on unseen articles


def test_train_articles_get_out_of_fold_scores(cfg):
    c, W = cfg
    _with_splits(c)
    c["news"]["frames"].update(random_sets=0, permutations=5, predict={"splits": ["train"]})
    frames_run(c["news"], W)
    rows = _predict(c["news"])
    m = np.load(c["news"].step_dir("frames") / "models" / "ours.npz")
    oof = {a: m["train_scores"][i] for i, a in enumerate(m["article_ids"])}
    learned = [r for r in rows if r["score_source"] == "out_of_fold"]
    assert learned and len(learned) == len(oof)
    for r in learned:
        k = ALL.index("Economic")
        assert abs(r["scores"]["Economic"] - oof[r["article_id"]][k]) < 1e-5
    # train articles without a label were not learned from: scored by the model
    assert all(r["article_id"] not in oof for r in rows if r["score_source"] == "held_out")


def test_a_model_from_before_plan_f_is_refused(predicted):
    from steps.s6_frame_model.predict import load_model
    c, splits, rows = predicted
    meta_path = c.step_dir("frames") / "models" / "ours.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("fit_splits")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="rerun"):
        load_model(dataset="news")
