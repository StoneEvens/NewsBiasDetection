"""S2 (segment) (python run.py segment): split every cleaned article into words with CKIP.

CKIP (ckiplab/bert-base-chinese-ws, CKIP Lab, Academia Sinica) segments the title and text
together, title first on its own line. The words are then tidied:
  - the placeholder "outletname" (media names, S2 (clean)) is dropped; when CKIP glues it to a
    symbol or number ("/outletname", "outletname2026") or splits it ("outlet" + "name"), it is
    repaired first, and what remains is kept only if it is a word
  - spaces inside words removed, Latin letters lowercased
  - only words with a Chinese character or a Latin letter are kept (punctuation and bare
    numbers go); single-character words stay
Which words count for the analysis (stopwords, rare words) is decided in S5 (embed).

Rerunning: each article's raw CKIP output is stored in cache/ under a fingerprint of the exact
text given to CKIP and the model. A rerun segments only articles whose fingerprint is not in
the cache: new articles, articles whose cleaned text changed, or everything after a model
change. The cache is saved every chunk_size articles, so an interrupted run continues where
it stopped. The tidy-up is applied after the cache, so changing it never needs CKIP.

Settings (config.yaml, section segmentation): backend (ckip | whitespace, the latter for
tests), model (bert-base | albert-base | albert-tiny), device (GPU index, -1 = CPU),
batch_size, include_title, chunk_size, examples_per_outlet.

Output (output/<dataset>/s2/segment/):
    articles.jsonl.gz   doc_id, outlet, month, tokens (the word list). Input for S5 (embed)
    cache/              stored CKIP output with fingerprints
    summary.csv         per outlet: articles, words, distinct words, words per article,
                        placeholders dropped and repaired
    examples.csv        a few articles per outlet: text and its words separated by " / "
"""
import hashlib
import re
import time
from collections import Counter, defaultdict

import pandas as pd

from common.text import PLACEHOLDER
from common.config import log, read_jsonl_gz, write_jsonl_gz

_KEEP = re.compile(r"[㐀-䶿一-鿿豈-﫿A-Za-z]")
_SPACE = re.compile(r"\s+")
CACHE_FILE = "segments.jsonl.gz"


# ------------------------------------------------------------------------- segmenters ----
class Segmenter:
    def __init__(self, scfg):
        self.backend = scfg.get("backend", "ckip")
        self.batch_size = int(scfg.get("batch_size", 32))
        if self.backend == "ckip":
            from ckip_transformers.nlp import CkipWordSegmenter
            name = scfg.get("model", "bert-base")
            log.info("Loading CKIP word segmenter (%s) ...", name)
            kw = ({"model": name} if name in ("bert-base", "albert-base", "albert-tiny")
                  else {"model_name": name})          # a local folder or Hugging Face model id
            self.ws = CkipWordSegmenter(device=int(scfg.get("device", 0)), **kw)
        elif self.backend != "whitespace":
            raise ValueError(f"segmentation.backend must be ckip or whitespace, not {self.backend!r}")

    def __call__(self, texts):
        if self.backend == "ckip":
            # max_length must stay below the model limit; longer sentences are split by CKIP
            safe = min(int(self.ws.tokenizer.model_max_length) - 3, 509)
            return self.ws(texts, batch_size=self.batch_size, max_length=safe,
                           use_delim=True, show_progress=False)
        return [t.split() for t in texts]


def model_id(scfg):
    backend = scfg.get("backend", "ckip")
    return backend if backend != "ckip" else f"ckip:{scfg.get('model', 'bert-base')}"


def ckip_input(article, include_title):
    title, text = article.get("title") or "", article.get("text") or ""
    return f"{title}\n{text}" if include_title and title else text


def fingerprint(model, text):
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- tidying ----
def _rejoin_placeholder(tokens):
    """Glue back a placeholder CKIP split into pieces ("outlet", "name")."""
    out, i, repaired = [], 0, 0
    while i < len(tokens):
        t, j = tokens[i], i + 1
        if t and t != PLACEHOLDER and PLACEHOLDER.startswith(t):
            joined = t
            while j < len(tokens) and PLACEHOLDER.startswith(joined + tokens[j]):
                joined += tokens[j]
                j += 1
            if joined == PLACEHOLDER:
                out.append(joined)
                repaired += 1
                i = j
                continue
        out.append(t)
        i += 1
    return out, repaired


def tidy_tokens(tokens):
    """CKIP words -> analysis words, plus counts of placeholders dropped and repaired."""
    norm = [_SPACE.sub("", t).lower() for t in tokens]
    norm, repaired = _rejoin_placeholder([t for t in norm if t])
    words, dropped = [], 0
    for t in norm:
        if PLACEHOLDER in t:
            dropped += 1
            if t != PLACEHOLDER:              # glued to a symbol or number
                repaired += 1
                t = t.replace(PLACEHOLDER, "")
            else:
                continue
        if _KEEP.search(t):
            words.append(t)
    return words, dropped, repaired


# ------------------------------------------------------------------------------ cache ----
def read_cache(cache_dir):
    """fingerprint -> raw CKIP tokens, from the main file and any chunks of an unfinished run."""
    cache = {}
    files = ([cache_dir / CACHE_FILE] if (cache_dir / CACHE_FILE).exists() else []) + \
        sorted(cache_dir.glob("chunk_*.jsonl.gz"))
    for f in files:
        for r in read_jsonl_gz(f):
            cache[r["key"]] = r["tokens"]
    return cache


def compact_cache(cache_dir, cache):
    """Merge everything into one file; old entries are kept, so switching a setting back
    costs no CKIP time."""
    write_jsonl_gz(cache_dir / CACHE_FILE, ({"key": k, "tokens": v} for k, v in cache.items()))
    for f in cache_dir.glob("chunk_*.jsonl.gz"):
        f.unlink()


# ------------------------------------------------------------------------------- step ----
def segment_cached(texts, scfg, cache_dir, segmenter=None):
    """Segment texts with CKIP, using and extending the cache in cache_dir.
    Returns (fingerprints, cache, number reused, number segmented now). Also used for the cook dataset (Plan D)."""
    chunk = int(scfg.get("chunk_size", 500))
    model = model_id(scfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [fingerprint(model, t) for t in texts]
    cache = read_cache(cache_dir)
    for k, t in zip(keys, texts):             # CKIP fails on an empty text; it has no words
        if not t.strip():
            cache[k] = []
    missing = {k for k in keys if k not in cache}
    todo = sorted({k: t for k, t in zip(keys, texts) if k in missing}.items())
    reused = sum(k not in missing for k in keys)
    log.info("%d articles: %d reused from the cache, %d to segment with %s",
             len(texts), reused, len(todo), model)
    if todo:
        seg = segmenter or Segmenter(scfg)
        t0, n_chunk = time.time(), len(list(cache_dir.glob("chunk_*.jsonl.gz")))
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            results = seg([t for _, t in part])
            write_jsonl_gz(cache_dir / f"chunk_{n_chunk:05d}.jsonl.gz",
                           ({"key": k, "tokens": list(r)} for (k, _), r in zip(part, results)))
            n_chunk += 1
            cache.update((k, list(r)) for (k, _), r in zip(part, results))
            done = min(start + chunk, len(todo))
            log.info("Segmented %d/%d (%.1f min)", done, len(todo), (time.time() - t0) / 60)
        compact_cache(cache_dir, cache)
    return keys, cache, reused, len(todo)


def run_segment(cfg, segmenter=None):
    """Returns {"reused": n, "segmented": n}. `segmenter` is for tests."""
    src = cfg.step_dir("clean") / "articles.jsonl.gz"
    if not src.exists():
        raise RuntimeError("No cleaned articles yet. Run 'python run.py clean' first.")
    s = cfg.get("segmentation") or {}
    # D-019: S2's own setting wins (preprocess.include_title); segmentation.include_title stays S4's.
    include_title = bool((cfg.get("preprocess") or {}).get("include_title", s.get("include_title", True)))

    out = cfg.step_dir("segment")
    articles = list(read_jsonl_gz(src))
    texts = [ckip_input(a, include_title) for a in articles]
    keys, cache, reused, n_new = segment_cached(texts, s, out / "cache", segmenter)

    stats = defaultdict(Counter)
    vocab = defaultdict(set)
    records, examples = [], []
    for a, k, text in zip(articles, keys, texts):
        words, dropped, repaired = tidy_tokens(cache[k])
        o = a["outlet"]
        st = stats[o]
        st["articles"] += 1
        st["words"] += len(words)
        st["placeholders_dropped"] += dropped
        st["placeholders_repaired"] += repaired
        vocab[o].update(words)
        records.append({"doc_id": a["doc_id"], "outlet": o, "month": a.get("month"), "tokens": words})
        examples.append({"doc_id": a["doc_id"], "outlet": o, "text": text, "words": " / ".join(words)})
    write_jsonl_gz(out / "articles.jsonl.gz", records)

    summary = pd.DataFrame([
        {"outlet": o, "articles": st["articles"], "words": st["words"],
         "distinct_words": len(vocab[o]), "words_per_article": round(st["words"] / st["articles"], 1),
         "placeholders_dropped": st["placeholders_dropped"],
         "placeholders_repaired": st["placeholders_repaired"]}
        for o, st in sorted(stats.items())])
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    n_ex = int(s.get("examples_per_outlet", 5))
    ex = pd.DataFrame(examples).sample(frac=1, random_state=42).groupby("outlet").head(n_ex)
    ex.sort_values("outlet").to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")

    left = sum(PLACEHOLDER in w for r in records for w in r["tokens"])
    if left:
        raise RuntimeError(f"{left} words still contain '{PLACEHOLDER}'; check tidy_tokens()")
    for r in summary.itertuples():
        log.info("%-8s %6d words, %5d distinct, %5.1f per article", r.outlet, r.words,
                 r.distinct_words, r.words_per_article)
    log.info("Saved %d segmented articles to %s", len(records), out)
    return {"reused": reused, "segmented": n_new}
