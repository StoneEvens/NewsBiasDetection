"""S2: duplicate and wire-copy groups (dup_group in s2_articles, D-018).

Two articles are duplicates when the Jaccard similarity of their character n-gram sets
(cleaned text, whitespace removed) is at least `threshold` and they were published at most
`max_days` apart. The day limit keeps recurring templated reports (CNA's daily market opening,
lottery results) from being chained across weeks into one group. Groups are the connected
components of the duplicate pairs, named dup_0001, dup_0002 ... in order of their earliest
article; an article without a duplicate gets None.

Candidate pairs come from MinHash LSH (datasketch) and are then checked with the exact Jaccard,
so the threshold is exact; LSH may miss a few true pairs near the threshold.
Settings (config.yaml, section preprocess.dedup): threshold (0.8), max_days (3), shingle (5),
min_chars (50; shorter bodies are never grouped).
"""
from __future__ import annotations

import re
from datetime import date


def shingles(text: str, k: int) -> set[str]:
    s = re.sub(r"\s", "", text or "")
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def dup_groups(articles, threshold: float = 0.8, max_days: int = 3, shingle: int = 5,
               min_chars: int = 50, num_perm: int = 128) -> dict[str, str | None]:
    """articles: iterable of dicts with doc_id, pub_day, text. Returns doc_id -> dup_group."""
    from datasketch import MinHash, MinHashLSH

    arts = list(articles)
    sh, day, mh = {}, {}, {}
    lsh = MinHashLSH(threshold=max(0.0, threshold - 0.1), num_perm=num_perm)   # recall first
    for a in arts:
        s = shingles(a["text"], shingle)
        if len(re.sub(r"\s", "", a["text"] or "")) < min_chars or not s:
            continue
        m = MinHash(num_perm=num_perm, seed=42)
        for x in s:
            m.update(x.encode("utf-8"))
        d = a["doc_id"]
        sh[d], day[d], mh[d] = s, date.fromisoformat(a["pub_day"]), m
        lsh.insert(d, m)

    parent: dict[str, str] = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for d in sh:
        for e in lsh.query(mh[d]):
            if e <= d or abs((day[d] - day[e]).days) > max_days:
                continue
            inter = len(sh[d] & sh[e])
            if inter / (len(sh[d]) + len(sh[e]) - inter) >= threshold:
                parent[find(d)] = find(e)

    members: dict[str, list[str]] = {}
    for d in sh:                                  # every article, roots included
        members.setdefault(find(d), []).append(d)
    order = {a["doc_id"]: (a["pub_day"], a["doc_id"]) for a in arts}
    groups = sorted((g for g in members.values() if len(g) > 1), key=lambda g: min(order[x] for x in g))
    out = {a["doc_id"]: None for a in arts}
    for i, g in enumerate(groups, 1):
        for d in g:
            out[d] = f"dup_{i:04d}"
    return out
