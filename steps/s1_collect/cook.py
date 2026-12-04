"""S1 for the cook dataset (Plan D): Cook et al.'s (2025) coded articles as fetched by
tools/cook_collection/fetch_framing_dataset.py (data/cook_collection/), joined with the dataset
file's links and official split (train, dev, test).

A link whose page was not fetched, or is too short, is left out; a link whose text equals an
earlier link's is left out too (the same article listed twice). skipped_articles.csv lists them.
The coders' labels are not carried here: S4 reads them from the dataset file (s4_gold).

Output (output/cook/s1/): articles.jsonl.gz (doc_id = link, outlet, month, pub_day, section,
title, text, n_chars, split, year, converted, source), articles_meta.csv, skipped_articles.csv.
Settings: config.yaml section cook (dataset_file, database, outlets_file).
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter

import pandas as pd

from common.config import log, write_jsonl_gz
from common.frames import FRAME_NAMES
from steps.s2_preprocess import normalize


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
    unknown = set(found) - set(FRAME_NAMES)
    if unknown:
        raise ValueError(f"unknown frame labels: {sorted(unknown)}")
    return found


def load_cook(dataset_file, database, outlets):
    """-> (articles, skipped rows)."""
    ds = pd.read_csv(dataset_file, dtype=str, keep_default_na=False).drop_duplicates("web_link")
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    db = pd.read_sql("SELECT url, status, source, title, text, converted, published_at FROM framing_articles",
                     con).set_index("url")
    con.close()
    articles, skipped, seen = [], [], {}
    for r in ds.itertuples():
        url, o = r.web_link, outlet_of(r.web_link, outlets)
        parse_frames(r.frames)                    # fails early on an unknown frame name
        if url not in db.index or db.at[url, "status"] != "ok":
            st = db.at[url, "status"] if url in db.index else "not fetched"
            skipped.append({"doc_id": url, "outlet": o, "split": r.dataset_splits,
                            "reason": "page too short" if st == "short" else "not fetched"})
            continue
        row = db.loc[url]
        key = normalize(row["text"])          # S2's normalization, as the prototype
        if key in seen:
            skipped.append({"doc_id": url, "outlet": o, "split": r.dataset_splits,
                            "reason": f"duplicate of {seen[key]}"})
            continue
        seen[key] = url
        pub = str(row["published_at"] or "")
        text = row["text"] or ""
        articles.append({"doc_id": url, "outlet": o, "month": pub[:7], "pub_day": pub[:10], "section": None,
                         "title": row["title"] or "", "text": text, "n_chars": len(re.sub(r"\s", "", text)),
                         "split": r.dataset_splits, "year": pub[:4], "converted": int(row["converted"] or 0),
                         "source": row["source"]})
    return articles, skipped


def run_load_cook(cfg):
    c = cfg.get("cook") or {}
    outlets = read_outlets(cfg.path(c.get("outlets_file", "steps/s4_frames/resources/framing/outlets.tsv")))
    articles, skipped = load_cook(
        cfg.path(c.get("dataset_file", "steps/s4_frames/resources/framing/chinese_news_framing_dataset.csv")),
        cfg.path(c.get("database", "data/cook_collection/framing_articles.sqlite")), outlets)
    log.info("Cook et al. articles: %d usable, %d not (%s)", len(articles), len(skipped),
             ", ".join(f"{k} {n}" for k, n in Counter(r["reason"].split(" of ")[0] for r in skipped).items()))
    if not articles:
        raise RuntimeError("No usable Cook et al. articles. Fetch them with tools/cook_collection/fetch_framing_dataset.py.")
    out = cfg.step_dir("load")
    n = write_jsonl_gz(out / "articles.jsonl.gz", articles)
    df = pd.DataFrame(articles)
    df.drop(columns=["text"]).to_csv(out / "articles_meta.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(skipped, columns=["doc_id", "outlet", "split", "reason"]).to_csv(
        out / "skipped_articles.csv", index=False, encoding="utf-8-sig")
    log.info("Saved %d Cook articles to %s (split: %s)", n, out,
             ", ".join(f"{k} {v}" for k, v in sorted(Counter(df["split"]).items())))
    return df
