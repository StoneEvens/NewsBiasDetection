"""S4 (cook) (python run.py cook): score the Cook et al. (2025) labelled articles on our scale.

The Chinese news framing dataset (Cook et al. 2025, steps/s4_frames/resources/framing/) labels 353 articles from
Chinese-language outlets with 14 media frames. S6 (frames) learns frame signatures from them and
step 9 applies those to our articles, so the two sets must be scored identically: anything
that scores them differently would be learned as "frame". This step therefore runs steps 2-5
on the Cook articles, reusing our results wherever the scale is set:

  1. load      fetched articles (data/cook_collection/, from tools/cook_collection/fetch_framing_dataset.py) with status
               ok, joined with their labels; a link whose text equals an earlier link's is
               removed (the same article listed twice)
  2. clean     S2 (clean)'s rules and lists, plus the Cook outlets' names and bylines
               (media_names_cook.txt, byline_patterns_cook.tsv; used here only). The site name
               is removed from titles, and a first text line repeating the title is dropped
               (some pages print the title twice, which would count its words twice)
  3. segment   S2 (segment)'s CKIP model and cache
  4. count     with OUR vocabulary (output/s5/embed/vocabulary.txt): words only the Cook
               articles use (often mainland usage such as 視頻, 信息) are left out. Articles with
               fewer than vocabulary.min_words_per_article vocabulary words are left out
  5. score     S5 (score)'s word scores and OUR corpus mean mu, so intensity is on the same scale

Settings (config.yaml, section cook): dataset_file, database, outlets_file, media_names_file,
byline_patterns_file, examples_per_outlet; cleaning thresholds and the short-article rule come
from the cleaning and vocabulary sections.

Output (output/s4/cook/):
    bias.npy, intensity.npy  article x axis scores (rows docs.csv, columns axes.csv). Input for S6 (frames)
    docs.csv                 one row per scored article: link, outlet, split, year, converted
                             from Simplified, frames, word counts
    labels.csv               the 14 frames as 0/1 columns, rows as docs.csv
    axes.csv                 the axes (copied from S5 (score))
    skipped_articles.csv     every dataset link not scored, and why
    articles.jsonl.gz        cleaned title and text, and the words
    cleaning_report.csv      per outlet: characters removed as bylines and templates, names
    byline_matches.csv, template_passages.csv, examples.csv   as in S2 (clean)
    coverage.csv             per outlet (Cook and ours): share of words, and of content words
                             (not stopwords, digits or Latin-only), that are vocabulary words
    missing_words.csv        the Cook content words most often left out, with their use in ours
    axis_shift.csv           per axis: Cook mean minus our mean, in our standard deviations
    info.json                what produced the scores
"""
import json
import re
import shutil
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

from steps.s2_preprocess import ckip_input, clean_articles, name_regex, normalize, read_patterns, segment_cached, tidy_tokens
from common.config import log, read_jsonl_gz, write_jsonl_gz
from steps.s5_microframe import bias_intensity, read_word_list, word_filter

FRAMES = ["Capacity_and_resources", "Crime_and_punishment", "Cultural_identity", "Economic",
          "External_regulation_and_reputation", "Fairness_and_equality", "Health_and_safety",
          "Legality_Constitutionality_and_jurisprudence", "Morality",
          "Policy_prescription_and_evaluation", "Political", "Public_opinion", "Quality_of_life",
          "Security_and_defense"]

# Site names at the end of titles: "-新華網", "_輿論場_澎湃新聞-The Paper"
_TITLE_SUFFIX = re.compile(r"(?:(?:_[^_\n]{1,12})*_澎湃新聞-The Paper|-新華網)\s*$")
_HEADLINE_PREFIX = re.compile(r"^(?:原標題|題)\s*:\s*")


# ------------------------------------------------------------------------------ input ----
def read_outlets(path):
    """host fragment <TAB> outlet lines -> [(fragment, outlet)], checked in file order."""
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.strip() and not line.startswith("#"):
            frag, name = line.split("\t")
            out.append((frag.strip(), name.strip()))
    return out


def outlet_of(url, outlets):
    host = url.split("/")[2] if "//" in url else url
    for frag, name in outlets:
        if frag in host:
            return name
    return host


def parse_frames(s):
    found = [f.strip() for f in str(s or "").split(",") if f.strip()]
    unknown = set(found) - set(FRAMES)
    if unknown:
        raise ValueError(f"unknown frame labels: {sorted(unknown)}")
    return found


def load_cook(dataset_file, database, outlets):
    """-> (articles, skipped rows). Articles: doc_id, outlet, title, text, split, year,
    converted, source, frames (list)."""
    ds = pd.read_csv(dataset_file, dtype=str, keep_default_na=False)
    ds = ds.drop_duplicates("web_link")
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    db = pd.read_sql("SELECT url, status, source, title, text, converted, published_at, error "
                     "FROM framing_articles", con).set_index("url")
    con.close()
    articles, skipped, seen = [], [], {}
    for r in ds.itertuples():
        url = r.web_link
        o = outlet_of(url, outlets)
        frames = parse_frames(r.frames)
        if url not in db.index or db.at[url, "status"] != "ok":
            st = db.at[url, "status"] if url in db.index else "not fetched"
            skipped.append({"doc_id": url, "outlet": o, "split": r.dataset_splits,
                            "reason": "page too short" if st == "short" else "not fetched"})
            continue
        row = db.loc[url]
        key = normalize(row["text"])
        if key in seen:
            skipped.append({"doc_id": url, "outlet": o, "split": r.dataset_splits,
                            "reason": f"duplicate of {seen[key]}"})
            continue
        seen[key] = url
        articles.append({"doc_id": url, "outlet": o, "title": row["title"] or "", "text": row["text"] or "",
                         "split": r.dataset_splits, "year": str(row["published_at"] or "")[:4],
                         "converted": int(row["converted"] or 0), "source": row["source"],
                         "frames": frames})
    return articles, skipped


def tidy_title_and_lead(a):
    """Remove the site name from the title, and a first text line that repeats the title."""
    title = _TITLE_SUFFIX.sub("", normalize(a["title"])).strip()
    lines = normalize(a["text"]).split("\n")
    if lines:
        first = _HEADLINE_PREFIX.sub("", lines[0]).strip()
        if first and (first == title or (len(first) >= 10 and title.startswith(first))):
            lines = lines[1:]
    b = dict(a)
    b.update(title=title, text="\n".join(lines))
    return b


# ------------------------------------------------------------------------------- step ----
def count_matrix(token_lists, index):
    rows, cols, vals = [], [], []
    for r, toks in enumerate(token_lists):
        c = Counter(index[w] for w in toks if w in index)
        rows.extend([r] * len(c))
        cols.extend(c.keys())
        vals.extend(c.values())
    return sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)),
                         shape=(len(token_lists), len(index)))


def coverage(groups, vocab_set, why):
    """groups: {(set, outlet): [token lists]} -> per group, share of words and of content words
    in the vocabulary."""
    rows = []
    for (which, o), lists in groups.items():
        words = [w for t in lists for w in t]
        content = [w for w in words if why(w) is None]
        rows.append({"set": which, "outlet": o, "articles": len(lists), "words": len(words),
                     "share_in_vocabulary": round(sum(w in vocab_set for w in words) / max(len(words), 1), 3),
                     "content_words": len(content),
                     "content_share_in_vocabulary":
                         round(sum(w in vocab_set for w in content) / max(len(content), 1), 3)})
    return pd.DataFrame(rows).sort_values(["set", "outlet"])


def run_cook(cfg, segmenter=None):
    """Returns (bias, intensity, docs). `segmenter` is for tests."""
    c = cfg.get("cook") or {}
    cl = cfg.get("cleaning") or {}
    v = cfg.get("vocabulary") or {}
    s = cfg.get("segmentation") or {}
    score_dir, embed_dir = cfg.step_dir("score"), cfg.step_dir("embed")
    for f in (score_dir / "word_scores.npy", score_dir / "corpus_mean.npy", embed_dir / "vocabulary.txt"):
        if not f.exists():
            raise RuntimeError(f"{f.name} is missing. Run steps 4 and 5 ('python run.py embed', "
                               f"'python run.py score') first.")
    out = cfg.step_dir("cook")

    # 1. load
    outlets = read_outlets(cfg.path(c.get("outlets_file", "steps/s4_frames/resources/framing/outlets.tsv")))
    articles, skipped = load_cook(cfg.path(c.get("dataset_file", "steps/s4_frames/resources/framing/chinese_news_framing_dataset.csv")),
                                  cfg.path(c.get("database", "data/cook_collection/framing_articles.sqlite")), outlets)
    log.info("Cook et al. articles: %d usable, %d not (%s)", len(articles), len(skipped),
             ", ".join(f"{k} {n}" for k, n in Counter(r["reason"].split(" of ")[0] for r in skipped).items()))
    if not articles:
        raise RuntimeError("No usable Cook et al. articles. Fetch them with tools/cook_collection/fetch_framing_dataset.py.")

    # 2. clean
    raw = [tidy_title_and_lead(a) for a in articles]
    patterns = read_patterns(cfg.path(cl.get("byline_patterns_file", "steps/s2_preprocess/resources/cleaning/byline_patterns.tsv")))
    patterns += read_patterns(cfg.path(c.get("byline_patterns_file", "steps/s4_frames/resources/cleaning/byline_patterns_cook.tsv")))
    names = name_regex(cfg.path(cl.get("media_names_file", "steps/s2_preprocess/resources/cleaning/media_names.txt")),
                       cfg.path(c.get("media_names_file", "steps/s4_frames/resources/cleaning/media_names_cook.txt")))
    cleaned, rep = clean_articles(
        raw, patterns, names,
        read_patterns(cfg.path(cl.get("notice_types_file", "steps/s2_preprocess/resources/cleaning/notice_types.tsv")),
                      flags=re.IGNORECASE),
        k=int(cl.get("template_min_chinese_chars", 12)), min_articles=int(cl.get("template_min_articles", 5)))

    # 3. segment (S2 (segment)'s model and cache)
    texts = [ckip_input(a, bool(s.get("include_title", True))) for a in cleaned]
    keys, cache, _, _ = segment_cached(texts, s, cfg.step_dir("segment") / "cache", segmenter)
    tokens = [tidy_tokens(cache[k])[0] for k in keys]

    # 4. count with our vocabulary
    vocab = (embed_dir / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    index = {w: i for i, w in enumerate(vocab)}
    F = count_matrix(tokens, index)
    n_vocab = np.asarray(F.sum(axis=1)).ravel().astype(int)
    min_words = int(v.get("min_words_per_article", 30))
    keep = n_vocab >= min_words
    for a, n, t in zip(cleaned, n_vocab, tokens):
        if n < min_words:
            skipped.append({"doc_id": a["doc_id"], "outlet": a["outlet"], "split": a["split"],
                            "reason": f"fewer than {min_words} vocabulary words ({n} of {len(t)})"})

    # 5. score with S5 (score)'s word scores and mu
    S = np.load(score_dir / "word_scores.npy")
    mu = np.load(score_dir / "corpus_mean.npy")
    if S.shape[0] != len(vocab):
        raise RuntimeError("S5 (score)'s word scores don't match S5 (embed)'s vocabulary; rerun 'python run.py score'.")
    B, I, _ = bias_intensity(F[keep], S, mu=mu)
    if not (np.isfinite(B).all() and np.isfinite(I).all()):
        raise RuntimeError("missing or infinite scores")

    # ---- save
    kept = [a for a, k in zip(cleaned, keep) if k]
    np.save(out / "bias.npy", B)
    np.save(out / "intensity.npy", I)
    shutil.copyfile(score_dir / "axes.csv", out / "axes.csv")
    docs = pd.DataFrame([{"doc_id": a["doc_id"], "outlet": a["outlet"], "split": a["split"],
                          "year": a["year"], "converted": a["converted"], "source": a["source"],
                          "frames": ",".join(a["frames"]), "n_frames": len(a["frames"]),
                          "words": int(n), "all_words": len(t)}
                         for a, n, t, k in zip(cleaned, n_vocab, tokens, keep) if k])
    docs.to_csv(out / "docs.csv", index=False, encoding="utf-8-sig")
    labels = pd.DataFrame([[a["doc_id"]] + [int(f in a["frames"]) for f in FRAMES] for a in kept],
                          columns=["doc_id"] + FRAMES)
    labels.to_csv(out / "labels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(skipped, columns=["doc_id", "outlet", "split", "reason"]).to_csv(
        out / "skipped_articles.csv", index=False, encoding="utf-8-sig")
    write_jsonl_gz(out / "articles.jsonl.gz",
                   ({k: a[k] for k in ("doc_id", "outlet", "split", "title", "text")} | {"tokens": t}
                    for a, t in zip(cleaned, tokens)))
    rep["summary"].to_csv(out / "cleaning_report.csv", index=False, encoding="utf-8-sig")
    for name in ("byline_matches", "template_passages"):
        rep[name].to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    n_ex = int(c.get("examples_per_outlet", 3))
    ex = pd.DataFrame([{"doc_id": a["doc_id"], "outlet": a["outlet"], "title_before": a["title"],
                        "text_before": a["text"], "title_after": b["title"], "text_after": b["text"],
                        "words": " / ".join(t)} for a, b, t in zip(articles, cleaned, tokens)])
    ex.sample(frac=1, random_state=42).groupby("outlet").head(n_ex).sort_values("outlet") \
        .to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")

    # ---- checks: vocabulary coverage, missing words, scale
    stop = set()
    for f in v.get("stopword_files", []):
        stop |= read_word_list(cfg.path(f))
    kf = v.get("keep_words_file")
    why = word_filter(stop, read_word_list(cfg.path(kf)) if kf else set(),
                      bool(v.get("drop_digit_words", True)), bool(v.get("drop_latin_only", True)))
    ours = list(read_jsonl_gz(cfg.step_dir("segment") / "articles.jsonl.gz"))
    groups = {}
    for a, t in zip(cleaned, tokens):
        groups.setdefault(("cook", a["outlet"]), []).append(t)
    for a in ours:
        groups.setdefault(("ours", a["outlet"]), []).append(a["tokens"])
    groups[("cook", "ALL")] = tokens
    groups[("ours", "ALL")] = [a["tokens"] for a in ours]
    cov = coverage(groups, set(vocab), why)
    cov.to_csv(out / "coverage.csv", index=False, encoding="utf-8-sig")

    ours_df = Counter(w for a in ours for w in set(a["tokens"]))
    miss = Counter(w for t in tokens for w in t if w not in index and why(w) is None)
    miss_df = Counter(w for t in tokens for w in set(t) if w in miss)
    pd.DataFrame([{"word": w, "count": n, "cook_articles": miss_df[w], "our_articles": ours_df.get(w, 0)}
                  for w, n in miss.most_common(300)]).to_csv(out / "missing_words.csv", index=False,
                                                             encoding="utf-8-sig")

    ob, oi = np.load(score_dir / "bias.npy"), np.load(score_dir / "intensity.npy")
    axes = pd.read_csv(score_dir / "axes.csv", dtype=str, encoding="utf-8-sig")
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = pd.DataFrame({
            "axis_id": axes["axis_id"], "left": axes["left"], "right": axes["right"],
            "bias_shift_sd": (B.mean(0) - ob.mean(0)) / ob.std(0, ddof=1),
            "intensity_shift_sd": (I.mean(0) - oi.mean(0)) / oi.std(0, ddof=1),
            "bias_sd_ratio": B.std(0, ddof=1) / ob.std(0, ddof=1),
            "intensity_sd_ratio": I.std(0, ddof=1) / oi.std(0, ddof=1)}).round(3)
    shift.to_csv(out / "axis_shift.csv", index=False, encoding="utf-8-sig")

    info = json.loads((score_dir / "info.json").read_text(encoding="utf-8"))
    info.update({"step": "cook", "scored_articles": int(keep.sum()), "skipped": len(skipped),
                 "baseline": "S5 (score) corpus mean (output/s5/score/corpus_mean.npy)",
                 "vocabulary": "S5 (embed) (output/s5/embed/vocabulary.txt)",
                 "frames_per_article": round(float(docs["n_frames"].mean()), 2),
                 "articles_per_frame": {f: int(labels[f].sum()) for f in FRAMES}})
    info.pop("articles", None)
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")

    allc = cov.set_index(["set", "outlet"])
    log.info("Content words in our vocabulary: Cook %.1f%%, ours %.1f%%",
             100 * allc.loc[("cook", "ALL"), "content_share_in_vocabulary"],
             100 * allc.loc[("ours", "ALL"), "content_share_in_vocabulary"])
    log.info("Axis shift (Cook mean minus ours, in our SDs): bias median |%.2f|, intensity median |%.2f|",
             float(np.median(np.abs(shift["bias_shift_sd"]))), float(np.median(np.abs(shift["intensity_shift_sd"]))))
    log.info("Scored %d Cook et al. articles (%d frames per article on average); saved to %s",
             len(docs), docs["n_frames"].mean(), out)
    return B, I, docs
