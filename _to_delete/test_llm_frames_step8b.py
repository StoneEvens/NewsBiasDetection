"""Step 8b with a fake language model and made-up scores (python -m pytest tests)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from newsbias.common import load_config, write_jsonl_gz  # noqa: E402
import newsbias.topics as topics_mod  # noqa: E402
from newsbias.llm_frames import (FakeModel, benchmark, invert, joint_fit, load_definitions, parse,  # noqa: E402
                                 prompt, run_llm_frames, sample_ours)

DEFS = PROJECT / "resources" / "frames" / "frame_definitions.tsv"
rng = np.random.default_rng(1)


def test_definitions_match_the_cook_labels_and_table_1():
    d = load_definitions(DEFS)
    assert len(d) == 14 and d["frame"].iloc[0] == "Economic"
    assert d.set_index("frame").at["Economic", "definition_en"] == \
        "This type identifies parts of the articles referring to costs, benefits, or other financial implications."
    assert all(x.startswith("This type identifies parts of the articles referring to ") for x in d["definition_en"])
    assert (d["definition_zh"] != "").all()
    p = prompt(d, "標題", "內文" * 2000, 1500)
    assert "Security_and_defense（Security and Defence／安全與國防）" in p
    assert len(p.split("內文開頭：")[1]) == 1500


def test_parse_reads_all_strengths():
    codes = ["Economic", "Public_opinion"]
    assert parse('<think>x</think>{"economic": 2, "Public opinion": "3"}', codes) == {"Economic": 2,
                                                                                     "Public_opinion": 3}
    assert parse('{"Economic": 7, "Public_opinion": -1}', codes) == {"Economic": 3, "Public_opinion": 0}
    with pytest.raises(ValueError):
        parse('{"Economic": 1}', codes)


def test_sample_is_equal_per_outlet():
    docs = pd.DataFrame({"doc_id": range(100), "outlet": ["a"] * 50 + ["b"] * 30 + ["c"] * 20})
    s = sample_ours(docs, 31, 0)
    assert len(s) == 31 and sorted(s["outlet"].value_counts().tolist()) == [10, 10, 11]


def test_benchmark_counts():
    Y = np.array([[1, 0], [1, 1], [0, 0], [0, 1]])
    S = np.array([[3, 0], [1, 2], [0, 3], [0, 1]], dtype=float)
    b, sm = benchmark(Y, S, ["A", "B"], 2)
    a = b.set_index("frame")
    assert a.at["A", "tp"] == 1 and a.at["A", "fn"] == 1 and a.at["A", "precision"] == 1 and a.at["A", "auc"] == 1
    assert a.at["B", "tp"] == 1 and a.at["B", "fp"] == 1
    assert np.isclose(sm["micro_f1"], 2 * 2 / (2 * 2 + 1 + 2), atol=1e-3)


def test_joint_fit_recovers_frame_and_topic_effects_and_inversion():
    n, K, A = 400, 3, 20
    Y = (rng.random((n, K)) < 0.3).astype(int)
    g = rng.integers(0, 3, n)
    E = rng.standard_normal((K, A))
    Tg = rng.standard_normal((3, A))
    Z = 0.5 + Y @ E + Tg[g] + 0.01 * rng.standard_normal((n, A))
    G = (g[:, None] == np.array([1, 2])[None, :]).astype(float)
    b0, Ehat, That, _ = joint_fit(Z, Y, G)
    assert np.allclose(Ehat, E, atol=0.01) and np.allclose(That, Tg[1:] - Tg[0], atol=0.01)
    base = b0 + G @ That
    amounts = invert(Z, base, Ehat, False)
    assert np.allclose(amounts, Y, atol=0.05)
    assert (invert(Z, base, Ehat, True) >= 0).all()


FRAMES = ["Economic", "Political", "Morality"]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(topics_mod, "RETRY_WAIT", (0, 0))
    monkeypatch.setattr(topics_mod, "STAGGER", 0)
    defs = load_definitions(DEFS)
    defs[defs["frame"].isin(FRAMES)].to_csv(tmp_path / "defs.tsv", sep="\t", index=False)
    conf = {"output_dir": str(tmp_path / "output"),
            "frames": {"folds": 3, "repeats": 2, "inner_folds": 3, "C_grid": [0.1, 1.0], "seed": 0},
            "llm_frames": {"backend": "fake", "definitions_file": str(tmp_path / "defs.tsv"), "sample_size": 60,
                           "bootstrap": 20, "min_frame_articles": 3, "concurrency": 2, "check_per_frame": 2,
                           "topic_levels": ["group", "topic"]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    n_ax = 8
    # Cook: 60 articles; Economic articles lean right on axis 0, the model sees the frame in the title
    nc = 60
    Yc = np.zeros((nc, 3), dtype=int)
    Yc[:20, 0] = 1
    Yc[15:35, 1] = 1
    Yc[::5, 2] = 1
    titles = [" ".join(f for f, y in zip(FRAMES, row) if y) or "nothing" for row in Yc]
    titles[0] = "FAIL Economic"
    Bc = rng.standard_normal((nc, n_ax)) * 0.01
    Bc[:, 0] += Yc[:, 0] * 0.02
    Bc[:, 1] += Yc[:, 1] * 0.02
    cook = c.step_dir("cook")
    ids = [f"c{i}" for i in range(nc)]
    pd.DataFrame({"doc_id": ids}).to_csv(cook / "docs.csv", index=False)
    pd.DataFrame(Yc, columns=FRAMES).assign(doc_id=ids)[["doc_id"] + FRAMES].to_csv(cook / "labels.csv", index=False)
    np.save(cook / "bias.npy", Bc.astype(np.float32))
    np.save(cook / "intensity.npy", np.abs(Bc).astype(np.float32))
    pd.DataFrame({"axis_id": [f"l{j}|r{j}" for j in range(n_ax)], "left": [f"l{j}" for j in range(n_ax)],
                  "right": [f"r{j}" for j in range(n_ax)]}).to_csv(cook / "axes.csv", index=False)
    write_jsonl_gz(cook / "articles.jsonl.gz", [{"doc_id": d, "outlet": "x", "title": t, "text": "內文"}
                                                for d, t in zip(ids, titles)])
    # ours: 120 scored articles in 3 outlets
    no = 120
    oid = [f"o{i}" for i in range(no)]
    outlets = ["a", "b", "c"] * 40
    Yo = (rng.random((no, 3)) < 0.35).astype(int)
    Bo = rng.standard_normal((no, n_ax)) * 0.01
    Bo[:, 0] += Yo[:, 0] * 0.02
    score = c.step_dir("score")
    pd.DataFrame({"doc_id": oid, "outlet": outlets}).to_csv(score / "docs.csv", index=False)
    np.save(score / "bias.npy", Bo.astype(np.float32))
    np.save(score / "intensity.npy", np.abs(Bo).astype(np.float32))
    write_jsonl_gz(c.step_dir("clean") / "articles.jsonl.gz",
                   [{"doc_id": d, "outlet": o, "title": " ".join(f for f, y in zip(FRAMES, row) if y) or "none",
                     "text": "內文"} for d, o, row in zip(oid, outlets, Yo)])
    groups = ["economy", "politics", "society_law"]
    pd.DataFrame({"set": ["cook"] * nc + ["ours"] * no, "doc_id": ids + oid,
                  "topic": [f"t{i % 4}" for i in range(nc + no)],
                  "group": [groups[i % 3] for i in range(nc + no)]}).to_csv(
        c.step_dir("topics") / "topics.csv", index=False)
    return c


def test_step_end_to_end(cfg):
    m = FakeModel()
    info = run_llm_frames(cfg, model=m)
    out = cfg.step_dir("llm_frames")
    assert info["failed"] == 1                                  # the FAIL title
    lab = pd.read_csv(out / "labels_cook.csv")
    assert sorted(lab.columns[2:]) == sorted(FRAMES) and len(lab) == 60 and lab["Economic"].isna().sum() == 1
    b = pd.read_csv(out / "benchmark.csv")
    eco = b[(b.frame == "Economic") & (b.run == "think_off")].iloc[0]
    assert eco["auc"] == 1 and eco["precision"] == 1 and eco["articles"] == 59
    ours = pd.read_csv(out / "labels_ours.csv")
    assert len(ours) == 60 and ours["outlet"].value_counts().tolist() == [20, 20, 20]
    chk = pd.read_csv(out / "check_sample.csv")
    assert set(chk["frame"]) <= set(FRAMES) and chk.groupby("frame").size().max() == 2
    ess = pd.read_csv(out / "essences.csv")
    assert set(ess["label_set"]) == {"cook_coders", "cook_model", "ours_model"}
    for col in ("d", "joint", "joint_topics_group", "joint_topics_topic", "joint_low", "within_topic_d"):
        assert col in ess.columns
    top = ess[(ess.label_set == "cook_coders") & (ess.frame == "Economic") & (ess.score == "bias")]
    assert top.loc[top["joint"].abs().idxmax(), "axis_id"] == "l0|r0"
    summ = pd.read_csv(out / "essence_summary.csv")
    assert {"corr_d_joint", "kept_topics_group", "top_joint_topics_group"} <= set(summ.columns)
    sc = pd.read_csv(out / "scoring.csv")
    row = sc[(sc.label_set == "cook_coders") & (sc.frame == "Economic")].iloc[0]
    assert row["auc_logistic"] > 0.8 and row["auc_joint"] > 0.8 and row["auc_joint_topics_group_nonneg"] > 0.8
    assert "auc_llm_strength" in sc.columns and (sc.frame == "MEAN").sum() == 3
    # a second run with thinking on keeps the first run's labels and reuses nothing from it
    cfg["llm_frames"]["think"] = True
    calls = m.calls
    run_llm_frames(cfg, model=m)
    assert m.calls > calls
    lab = pd.read_csv(out / "labels_cook.csv")
    assert set(lab["run"]) == {"think_off", "think_on"} and len(lab) == 120
    assert set(pd.read_csv(out / "benchmark.csv")["run"]) == {"think_off", "think_on"}
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert info["run"] == "think_on"
