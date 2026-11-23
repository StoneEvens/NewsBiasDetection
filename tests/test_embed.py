"""S5 (embed) with fixed random vectors, no GPU needed (python -m pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common.config import load_config, write_jsonl_gz  # noqa: E402
from steps.s5_microframe.embed import FakeEmbedder, VectorStore, axis_vectors, run_embed  # noqa: E402
from steps.s5_microframe.vocab import build_vocabulary, load_vocabulary, word_filter  # noqa: E402

STOP = {"的", "是"}
KEEP = {"f-16", "covid-19"}
WHY = word_filter(STOP, KEEP)


# ------------------------------------------------------------------------ vocabulary ----
@pytest.mark.parametrize("word,reason", [
    ("的", "stopword"), ("2026年", "digit"), ("15日", "digit"), ("第2", "digit"),
    ("trump", "latin_only"), ("ai", "latin_only"), ("f-16", None), ("covid-19", None),
    ("cp值", None), ("po文", None), ("政府", None), ("好", None)])
def test_word_rules(word, reason):
    assert WHY(word) == reason


def test_rules_can_be_switched_off():
    why = word_filter(STOP, set(), drop_digit=False, drop_latin=False)
    assert why("2026年") is None and why("trump") is None and why("的") == "stopword"


def arts(rows):
    return [{"doc_id": f"d{i}", "outlet": o, "month": "2026-01", "tokens": t}
            for i, (o, t) in enumerate(rows)]


def test_frequency_limits_and_short_articles():
    common = ["政府"] * 40
    a = arts([("cna", common + ["颱風"]), ("cna", common + ["颱風"]), ("ltn", common + ["颱風"]),
              ("ltn", common + ["地震"]), ("udn", common), ("udn", ["政府"] * 5)])
    vocab, F, docs, skipped, vdf, rep = build_vocabulary(a, WHY, min_articles=3, max_share=0.9,
                                                         min_words=30)
    assert "颱風" in vocab and "地震" not in vocab          # 3 articles vs 1
    assert "政府" not in vocab                              # in all 6 articles > 90%
    vocab, F, docs, skipped, vdf, rep = build_vocabulary(a, WHY, min_articles=3, max_share=1.0,
                                                         min_words=30)
    assert list(skipped["doc_id"]) == ["d5"] and len(docs) == 5   # 5 words < 30
    assert F.shape == (5, len(vocab)) and F[0, vocab.index("政府")] == 40


# ----------------------------------------------------------------------- vectors ----
@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "axes.csv").write_text(
        "axis_id,left,right\nillegal|legal,非法/違法,合法\nbad|good,壞,好\n", encoding="utf-8")
    (tmp_path / "stop.txt").write_text("的\n是\n", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("f-16\n", encoding="utf-8")
    conf = {"output_dir": str(tmp_path / "output"), "axes": {"file": str(tmp_path / "axes.csv")},
            "vocabulary": {"stopword_files": [str(tmp_path / "stop.txt")],
                           "keep_words_file": str(tmp_path / "keep.txt"),
                           "min_articles": 2, "max_article_share": 1.0, "min_words_per_article": 3},
            "embedding": {"backend": "fake"}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    c = load_config(tmp_path / "config.yaml")
    write_jsonl_gz(c.step_dir("segment") / "articles.jsonl.gz", arts([
        ("cna", ["政府", "的", "非法", "f-16", "2026年", "trump"]),
        ("ltn", ["政府", "是", "合法", "f-16", "2026年", "trump"]),
        ("udn", ["政府", "好", "壞", "合法", "非法"])]))
    return c


class Counting(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.seen = []

    def encode(self, texts):
        self.seen.extend(texts)
        return super().encode(texts)


def test_embed_builds_everything(cfg):
    emb = Counting()
    res = run_embed(cfg, emb)
    vocab, F, docs = load_vocabulary(cfg)
    assert vocab == sorted(["政府", "非法", "合法", "f-16"])     # 2026年, trump, stopwords gone
    assert set(emb.seen) >= {"非法", "違法", "合法", "壞", "好"}  # pole words embedded too
    out = cfg.step_dir("embed")
    for f in ("axes.csv", "axis_vectors.npy", "axis_words.csv", "vocabulary.csv", "docs.csv",
              "skipped_articles.csv", "outlet_words.csv"):
        assert (out / f).exists(), f
    A = np.load(out / "axis_vectors.npy")
    assert A.shape == (2, 64) and np.allclose(np.linalg.norm(A, axis=1), 1)
    assert res["axes"] == 2


def test_cache_embeds_only_new_words(cfg):
    run_embed(cfg, Counting())
    emb = Counting()
    assert run_embed(cfg, emb)["words_embedded"] == 0 and emb.seen == []


def test_axis_vector_is_right_minus_left_with_synonyms_averaged(cfg):
    run_embed(cfg, Counting())
    store = VectorStore(cfg)
    axes = pd.DataFrame([{"axis_id": "illegal|legal", "left": "非法/違法", "right": "合法"}])
    A, sims = axis_vectors(store, axes)
    left = store.get(["非法", "違法"]).mean(axis=0)
    expected = store.get(["合法"])[0] - left
    assert np.allclose(A[0], expected / np.linalg.norm(expected), atol=1e-6)
    # a word on the right pole scores higher than a word on the left
    assert store.get(["合法"])[0] @ A[0] > store.get(["非法"])[0] @ A[0]
