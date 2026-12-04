"""S5 (embed), part A: the vocabulary (which words count) and the article x word counts.

Applied to S2 (segment)'s words, in this order:
  1. stopwords      words in the stopword files are dropped (function words, pronouns,
                    reporting verbs, time words; evaluative words are deliberately not there)
  2. digits         words containing a digit are dropped (dates, counts: 2026年, 15日, 第2)
  3. Latin only     words without any Chinese character are dropped (ai, google, trump);
                    mixed words stay (cp值, po文). Words in the keep-list are exempt from 2 and 3
  4. frequency      a word must appear in at least min_articles articles and at most
                    max_article_share of all articles
  5. short articles articles with fewer than min_words_per_article vocabulary words are left out

Settings (config.yaml, section vocabulary): stopword_files, keep_words_file, drop_digit_words,
drop_latin_only, min_articles, max_article_share, min_words_per_article.
"""
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import log, read_jsonl_gz

_DIGIT = re.compile(r"\d")
_CHINESE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def read_word_list(path):
    words = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip().lower()
        if w and not w.startswith("#"):
            words.add(w)
    return words


def word_filter(stop, keep, drop_digit=True, drop_latin=True):
    """Return a function word -> reason it is dropped (None = keep), before frequency limits."""
    def why(w):
        if w in stop:
            return "stopword"
        if w in keep:
            return None
        if drop_digit and _DIGIT.search(w):
            return "digit"
        if drop_latin and not _CHINESE.search(w):
            return "latin_only"
        return None
    return why


def build_vocabulary(articles, why, min_articles=3, max_share=0.5, min_words=30):
    """articles: [{doc_id, outlet, month, tokens}] -> (vocab, F, docs, skipped, report).
    F is the article x word count matrix (rows follow docs, columns follow vocab)."""
    n = len(articles)
    df, reasons, use = Counter(), Counter(), Counter()
    cache = {}
    for a in articles:
        for w in a["tokens"]:
            r = cache.get(w, 0)
            if r == 0:
                r = cache[w] = why(w)
            reasons[r or "kept"] += 1
        df.update({w for w in a["tokens"] if cache[w] is None})
    hi = max_share * n
    vocab = sorted(w for w, c in df.items() if min_articles <= c <= hi)
    too_rare = sum(1 for c in df.values() if c < min_articles)
    too_common = sorted((w for w, c in df.items() if c > hi), key=lambda w: -df[w])
    index = {w: i for i, w in enumerate(vocab)}

    rows, cols, vals, docs, skipped = [], [], [], [], []
    for a in articles:
        c = Counter(index[w] for w in a["tokens"] if w in index)
        n_words = sum(c.values())
        if n_words < min_words:
            skipped.append({"doc_id": a["doc_id"], "outlet": a["outlet"], "month": a.get("month"),
                            "vocabulary_words": n_words, "all_words": len(a["tokens"])})
            continue
        r = len(docs)
        docs.append({"doc_id": a["doc_id"], "outlet": a["outlet"], "month": a.get("month"),
                     "words": n_words})
        rows.extend([r] * len(c))
        cols.extend(c.keys())
        vals.extend(c.values())
    F = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(docs), len(vocab)))
    use = np.asarray(F.sum(axis=0)).ravel()
    report = {"word_uses": dict(reasons), "too_rare_words": too_rare,
              "too_common_words": too_common, "vocabulary": len(vocab)}
    vocab_df = pd.DataFrame({"word": vocab, "articles": [df[w] for w in vocab],
                             "count": use.astype(int)}).sort_values("count", ascending=False)
    return vocab, F, pd.DataFrame(docs), pd.DataFrame(skipped, columns=[
        "doc_id", "outlet", "month", "vocabulary_words", "all_words"]), vocab_df, report


def outlet_words(articles, stop, own_share=0.10, other_share=0.01):
    """Words one outlet uses in at least own_share of its articles and other outlets in at most
    other_share of theirs: usually missed bylines, names or page text."""
    n = Counter(a["outlet"] for a in articles)
    by = defaultdict(Counter)
    for a in articles:
        by[a["outlet"]].update({w for w in a["tokens"] if w not in stop})
    total = Counter()
    for c in by.values():
        total.update(c)
    rows = []
    for o, c in by.items():
        n_other = sum(n.values()) - n[o]
        for w, k in c.items():
            s_own = k / n[o]
            if s_own < own_share:
                continue
            s_other = (total[w] - k) / n_other if n_other else 0.0
            if s_other <= other_share:
                rows.append({"outlet": o, "word": w, "share_in_outlet": round(s_own, 3),
                             "share_in_other_outlets": round(s_other, 4)})
    return pd.DataFrame(rows, columns=["outlet", "word", "share_in_outlet", "share_in_other_outlets"]) \
        .sort_values(["outlet", "share_in_outlet"], ascending=[True, False])


def run_vocabulary(cfg):
    """Build and save the vocabulary; returns (vocab, docs)."""
    src = cfg.step_dir("segment") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No segmented articles yet. Run 'python run.py segment' first.")
    v = cfg.get("vocabulary") or {}
    stop = set()
    for f in v.get("stopword_files", ["steps/s5_microframe/resources/stopwords/zh_tw_stopwords.txt",
                                      "steps/s5_microframe/resources/stopwords/custom_stopwords.txt"]):
        stop |= read_word_list(cfg.path(f))
    kf = v.get("keep_words_file", "steps/s5_microframe/resources/stopwords/keep_words.txt")
    keep = read_word_list(cfg.path(kf)) if kf else set()
    why = word_filter(stop, keep, bool(v.get("drop_digit_words", True)),
                      bool(v.get("drop_latin_only", True)))
    articles = list(read_jsonl_gz(src))
    vocab, F, docs, skipped, vocab_df, rep = build_vocabulary(
        articles, why, int(v.get("min_articles", 3)), float(v.get("max_article_share", 0.5)),
        int(v.get("min_words_per_article", 30)))

    out = cfg.step_dir("embed")
    sp.save_npz(out / "doc_term.npz", F)
    docs.to_csv(out / "docs.csv", index=False, encoding="utf-8-sig")
    skipped.to_csv(out / "skipped_articles.csv", index=False, encoding="utf-8-sig")
    vocab_df.to_csv(out / "vocabulary.csv", index=False, encoding="utf-8-sig")
    outlet_words(articles, stop).to_csv(out / "outlet_words.csv", index=False, encoding="utf-8-sig")
    (out / "vocabulary.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")

    uses = rep["word_uses"]
    total = sum(uses.values())
    log.info("Word uses dropped: stopwords %.1f%%, digit words %.1f%%, Latin-only %.1f%%",
             *(100 * uses.get(k, 0) / total for k in ("stopword", "digit", "latin_only")))
    log.info("Vocabulary: %d words (%d too rare, %d in more than %.0f%% of articles: %s)",
             rep["vocabulary"], rep["too_rare_words"], len(rep["too_common_words"]),
             100 * float(v.get("max_article_share", 0.5)), ", ".join(rep["too_common_words"][:10]))
    log.info("Articles: %d kept, %d left out with fewer than %d vocabulary words",
             len(docs), len(skipped), int(v.get("min_words_per_article", 30)))
    return vocab, docs


def count_with_vocabulary(cfg, vocab):
    """Count the dataset's segmented words with a given vocabulary (the base dataset's; Plan D) and
    save doc_term.npz, docs.csv and skipped_articles.csv as run_vocabulary does."""
    src = cfg.step_dir("segment") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No segmented articles yet. Run 'python run.py segment' first.")
    v = cfg.get("vocabulary") or {}
    min_words = int(v.get("min_words_per_article", 30))
    index = {w: i for i, w in enumerate(vocab)}
    articles = list(read_jsonl_gz(src))
    rows, cols, vals, keep, skipped = [], [], [], [], []
    for a in articles:
        c = Counter(index[w] for w in a["tokens"] if w in index)
        n = sum(c.values())
        if n < min_words:
            skipped.append({"doc_id": a["doc_id"], "outlet": a["outlet"], "vocabulary_words": n,
                            "words": len(a["tokens"])})
            continue
        r = len(keep)
        keep.append({"doc_id": a["doc_id"], "outlet": a["outlet"], "month": a.get("month"), "words": n})
        rows += [r] * len(c)
        cols += list(c)
        vals += list(c.values())
    F = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(keep), len(vocab)))
    out = cfg.step_dir("embed")
    sp.save_npz(out / "doc_term.npz", F)
    docs = pd.DataFrame(keep)
    docs.to_csv(out / "docs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(skipped, columns=["doc_id", "outlet", "vocabulary_words", "words"]).to_csv(
        out / "skipped_articles.csv", index=False, encoding="utf-8-sig")
    log.info("Articles: %d kept, %d left out with fewer than %d vocabulary words", len(keep), len(skipped), min_words)
    return docs


def load_vocabulary(cfg):
    out = cfg.step_dir("embed")
    if not (out / "doc_term.npz").exists():
        raise RuntimeError("No vocabulary yet. Run 'python run.py embed' first.")
    vocab = (out / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    return vocab, sp.load_npz(out / "doc_term.npz").tocsr(), \
        pd.read_csv(out / "docs.csv", dtype={"doc_id": str}, encoding="utf-8-sig")
