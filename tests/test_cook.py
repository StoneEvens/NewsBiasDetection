"""S4 (cook) on tiny made-up data: S5 (embed, score) on a small corpus, then the Cook articles
(python -m pytest tests). Words are separated by spaces (whitespace segmenter, no GPU)."""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, write_jsonl_gz  # noqa: E402
from steps.s4_frames.cook import FRAMES, parse_frames, run_cook, tidy_title_and_lead  # noqa: E402
from steps.s5_microframe.embed import run_embed  # noqa: E402
from steps.s5_microframe.score import run_score  # noqa: E402

OURS = [("cna", "政府 非法 好 壞 合法"), ("ltn", "政府 合法 好 壞 非法"), ("udn", "政府 好 合法 非法 壞")]

# url, status, title, text, frames, split
COOK = [
    ("https://www.ntdtv.com/a1", "ok", "標題一",
     "【新唐人北京時間2023年06月17日訊】 政府 合法 好 視頻 新唐人", "Economic,Political", "train"),
    ("https://www.voachinese.com/a2", "ok", "政府 好 新聞", "政府 好 新聞\n非法 壞 合法 信息", "Morality", "dev"),
    ("https://www.ntdtv.com/a3", "ok", "標題一",
     "【新唐人北京時間2023年06月17日訊】 政府 合法 好 視頻 新唐人", "Economic,Political", "dev"),
    ("https://www.dw.com/a4", "short", "短", "短", "Political", "test"),
    ("https://cn.reuters.com/a5", None, None, None, "Economic", "train"),
    ("https://www.rfi.fr/a6", "ok", "新聞", "視頻 信息", "Public_opinion", "train"),
    ("https://www.news.cn/a7", "ok", "政府 好-新華網", "非法 合法 壞", "", "test"),
]


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "axes.csv").write_text("axis_id,left,right\nillegal|legal,非法,合法\nbad|good,壞,好\n",
                                       encoding="utf-8")
    (tmp_path / "stop.txt").write_text("的\n", encoding="utf-8")
    (tmp_path / "names.txt").write_text("中央社\n", encoding="utf-8")
    (tmp_path / "names_cook.txt").write_text("新唐人\n", encoding="utf-8")
    (tmp_path / "bylines.tsv").write_text("cna\t\\(中央社[^()]{0,30}?電\\)\n", encoding="utf-8")
    (tmp_path / "bylines_cook.tsv").write_text("ntd\t【新唐人[^【】]{0,30}?訊】\n", encoding="utf-8")
    (tmp_path / "notices.tsv").write_text("other\tx{99}\n", encoding="utf-8")
    (tmp_path / "outlets.tsv").write_text("ntdtv\tntd\nvoachinese\tvoa\nnews.cn\txinhua\n", encoding="utf-8")
    pd.DataFrame([{"web_link": u, "dataset_splits": sp, "frames": f} for u, _, _, _, f, sp in COOK]) \
        .to_csv(tmp_path / "dataset.csv", index=False)
    con = sqlite3.connect(tmp_path / "cook.sqlite")
    con.execute("CREATE TABLE framing_articles (url TEXT PRIMARY KEY, status TEXT, source TEXT, title TEXT, "
                "text TEXT, converted INTEGER, published_at TEXT, error TEXT)")
    con.executemany("INSERT INTO framing_articles VALUES (?, ?, 'live', ?, ?, 0, '2023-06-17', NULL)",
                    [(u, st, t, x) for u, st, t, x, _, _ in COOK if st])
    con.commit()
    con.close()
    conf = {"output_dir": str(tmp_path / "output"), "axes": {"file": str(tmp_path / "axes.csv")},
            "cleaning": {"media_names_file": str(tmp_path / "names.txt"),
                         "byline_patterns_file": str(tmp_path / "bylines.tsv"),
                         "notice_types_file": str(tmp_path / "notices.tsv")},
            "segmentation": {"backend": "whitespace"},
            "vocabulary": {"stopword_files": [str(tmp_path / "stop.txt")], "keep_words_file": None,
                           "min_articles": 2, "max_article_share": 1.0, "min_words_per_article": 3},
            "embedding": {"backend": "fake"},
            "cook": {"dataset_file": str(tmp_path / "dataset.csv"), "database": str(tmp_path / "cook.sqlite"),
                     "outlets_file": str(tmp_path / "outlets.tsv"),
                     "media_names_file": str(tmp_path / "names_cook.txt"),
                     "byline_patterns_file": str(tmp_path / "bylines_cook.tsv")}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf, allow_unicode=True), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    write_jsonl_gz(c.step_dir("segment") / "articles.jsonl.gz",
                   [{"doc_id": f"d{i}", "outlet": o, "month": "2026-01", "tokens": t.split()}
                    for i, (o, t) in enumerate(OURS)])
    run_embed(c)
    run_score(c)
    return c


def test_frames_parsed_and_checked():
    assert parse_frames("Economic, Political") == ["Economic", "Political"] and parse_frames("") == []
    with pytest.raises(ValueError):
        parse_frames("Economy")


def test_title_suffix_and_repeated_first_line():
    a = tidy_title_and_lead({"title": "政府 好-新華網", "text": "政府 好\n非法"})
    assert a["title"] == "政府 好" and a["text"] == "非法"
    a = tidy_title_and_lead({"title": "標題", "text": "題:標題\n內容"})
    assert a["text"] == "內容"
    a = tidy_title_and_lead({"title": "標題", "text": "別的\n內容"})
    assert a["text"] == "別的\n內容"


def test_cook_articles_scored_and_skipped_with_reasons(cfg):
    B, I, docs = run_cook(cfg)
    out = cfg.step_dir("cook")
    assert list(docs["doc_id"]) == ["https://www.ntdtv.com/a1", "https://www.voachinese.com/a2",
                                    "https://www.news.cn/a7"]
    assert list(docs["outlet"]) == ["ntd", "voa", "xinhua"]
    sk = pd.read_csv(out / "skipped_articles.csv").set_index("doc_id")["reason"]
    assert sk["https://www.ntdtv.com/a3"] == "duplicate of https://www.ntdtv.com/a1"
    assert sk["https://www.dw.com/a4"] == "page too short"
    assert sk["https://cn.reuters.com/a5"] == "not fetched"
    assert sk["https://www.rfi.fr/a6"].startswith("fewer than 3 vocabulary words")
    lab = pd.read_csv(out / "labels.csv")
    assert list(lab.columns) == ["doc_id"] + FRAMES
    assert lab.loc[0, "Economic"] == 1 and lab.loc[0, "Political"] == 1 and lab.loc[0, "Morality"] == 0
    assert lab.loc[2, FRAMES].sum() == 0                  # an article without frames stays, all 0
    assert B.shape == (3, 2) and I.shape == (3, 2) and (I >= 0).all()


def test_cook_lists_used_and_our_vocabulary(cfg):
    run_cook(cfg)
    out = cfg.step_dir("cook")
    words = {r["doc_id"]: r["tokens"] for r in pd.read_json(out / "articles.jsonl.gz", lines=True)
             .to_dict("records")}
    a1 = words["https://www.ntdtv.com/a1"]
    assert "新唐人" not in "".join(a1) and not any("訊" in w for w in a1)   # name and byline gone
    assert a1.count("政府") == 1
    a2 = words["https://www.voachinese.com/a2"]
    assert a2.count("政府") == 1                                           # repeated title line dropped
    miss = pd.read_csv(out / "missing_words.csv")
    assert {"視頻", "信息"} <= set(miss["word"])                           # not in our vocabulary
    docs = pd.read_csv(out / "docs.csv")
    assert list(docs["words"]) == [3, 5, 5]


def test_scores_use_step5_word_scores_and_mean(cfg):
    B, I, docs = run_cook(cfg)
    sdir = cfg.step_dir("score")
    S, mu = np.load(sdir / "word_scores.npy"), np.load(sdir / "corpus_mean.npy")
    vocab = (cfg.step_dir("embed") / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    words = ["政府", "合法", "好"]                                            # article a1
    s = S[[vocab.index(w) for w in words]]
    assert np.allclose(B[0], s.mean(0), atol=1e-6)
    assert np.allclose(I[0], ((s - mu) ** 2).mean(0), atol=1e-6)            # step 5's mu, not the Cook mean
    assert not np.allclose(mu, B.mean(0))
    shift = pd.read_csv(cfg.step_dir("cook") / "axis_shift.csv")
    assert len(shift) == 2
