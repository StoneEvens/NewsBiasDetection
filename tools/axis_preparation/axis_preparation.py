"""Axis preparation (a tool, not a pipeline step): select an axis set from a large antonym list
(tools/prepare_axes.py). Runs after S5 (embed), whose word vectors, vocabulary and word counts it uses.

The pool is a candidate list (steps/s5_microframe/resources/axes/candidates/) plus the current axis file; every axis
goes through the same stages, and nothing in the pipeline changes: the result is a normal axis
file that config.yaml's axes.file can point to.

    1 prepare  pole vectors from S5 (embed)'s cache; drop axes whose poles are too alike
    2 clean    flag negation pairs (one pole = 不/非/無/未... + the other); drop repeats
    3 merge    group axes whose bias scores correlate above a threshold across our articles;
               keep one per group, in this order: non-negated, one of the current axes,
               both poles in our vocabulary, the more common pair (agreed 21 Nov)
    4 spread   how much our articles vary on each kept axis (the size runs take the
               axes with the largest spread first)
    5 sizes    S6 (frames)'s evaluation (designs A-C) on the top-N axes for several N

Hand decisions (steps/s5_microframe/resources/axes/axis_decisions.csv: frame | description | drop per axis) survive
every rerun: confirmed axes (frame or description) join the pool even when the list lacks them, are
never dropped in stages 1-2, come first in stage 3's keeping order and are always kept; dropped ones
leave the pool in stage 2. `confirm` merges a reviewed file's decision column into the decisions file;
to_review.csv lists the undecided axes in the top review_depth by spread.

No frame labels are used in stages 1-4. Bias of an article on an axis is the same as S5 (score):
the frequency-weighted mean of its words' cosine to the axis, i.e. m . a.
"""
import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from steps.s5_microframe.axes import load_axes, pole_words
from common.config import log

AXIS_CHUNK = 500


def settings(cfg):
    a = cfg.get("axis_preparation") or {}
    return {"candidates": str(a.get("candidates", "steps/s5_microframe/resources/axes/candidates/candidates_zh_tw.xlsx")),
            "sheet": a.get("sheet", "moe_axes_deduplicated"),
            "base_axes": str(a.get("base_axes", "steps/s5_microframe/resources/axes/axes_zh.csv")),
            "pole_similarity_max": float(a.get("pole_similarity_max", 0.95)),
            "negation_prefixes": list(a.get("negation_prefixes", ["未經", "沒有", "不", "非", "無", "未", "沒"])),
            "redundancy_r": float(a.get("redundancy_r", 0.8)),
            "sizes": [int(n) for n in a.get("sizes", [100, 168, 300, 500, 1000])],
            "output_file": str(a.get("output_file", "steps/s5_microframe/resources/axes/axes_zh_v2.csv")),
            "decisions_file": str(a.get("decisions_file", "steps/s5_microframe/resources/axes/axis_decisions.csv")),
            "review_depth": int(a.get("review_depth", 300)),
            "frame_file": str(a.get("frame_file", "steps/s5_microframe/resources/axes/axes_zh_frame.csv")),
            "description_file": str(a.get("description_file", "steps/s5_microframe/resources/axes/axes_zh_description.csv"))}


# ----------------------------------------------------------------------------- the pool ----
def read_candidates(path, sheet=None):
    """Candidate pairs as (left, right): an Excel sheet or a CSV/TSV with two word columns."""
    path = str(path)
    if path.endswith((".xlsx", ".xls")):
        d = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, dtype=str)
    else:
        d = pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",", dtype=str, encoding="utf-8-sig")
    d = d.iloc[:, :2].fillna("")
    d.columns = ["left", "right"]
    d["left"], d["right"] = d["left"].str.strip(), d["right"].str.strip()
    d = d[(d["left"] != "") & (d["right"] != "") & (d["left"] != d["right"])]
    return d.reset_index(drop=True)


def _pair_keys(left, right):
    """Every unordered (word, word) combination of two poles' synonyms."""
    return {tuple(sorted((a, b))) for a in pole_words(left) for b in pole_words(right)}


def build_pool(cand, base):
    """The base axes (all kept as they are) plus every candidate pair that is not one of them in
    either order. Returns axis_id, left, right, label_left, label_right, source."""
    base = base.copy()
    for c in ("label_left", "label_right"):
        if c not in base:
            base[c] = ""
    base["source"] = "current"
    seen = set().union(*(_pair_keys(l, r) for l, r in zip(base["left"], base["right"]))) if len(base) else set()
    rows, ids = [], set(base["axis_id"])
    for l, r in zip(cand["left"], cand["right"]):
        k = tuple(sorted((l, r)))
        if k in seen:
            continue
        seen.add(k)
        aid = f"{l}|{r}"
        if aid in ids:
            continue
        ids.add(aid)
        rows.append({"axis_id": aid, "left": l, "right": r, "label_left": "", "label_right": "", "source": "list"})
    pool = pd.concat([base[["axis_id", "left", "right", "label_left", "label_right", "source"]],
                      pd.DataFrame(rows, columns=["axis_id", "left", "right", "label_left", "label_right", "source"])],
                     ignore_index=True)
    return pool


def is_negation(left, right, prefixes):
    """True when one pole is a negation prefix + the other pole (any synonyms): 民主 / 不民主."""
    for a in pole_words(left):
        for b in pole_words(right):
            for x, y in ((a, b), (b, a)):
                if any(y == p + x for p in prefixes):
                    return True
    return False


# ------------------------------------------------------------------------- hand decisions ----
DECISIONS = ("frame", "description", "drop")
DECISION_COLS = ["axis_id", "left", "right", "decision", "note"]


def read_decisions(path, require_all=False):
    """Hand decisions: axis_id, left, right, decision (frame | description | drop), note.
    Rows with an empty decision are skipped (not decided yet); any other value is an error.
    A missing file means no decisions."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=DECISION_COLS)
    d = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    missing = [c for c in ("axis_id", "left", "right", "decision") if c not in d.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    if "note" not in d.columns:
        d["note"] = ""
    for c in DECISION_COLS:
        d[c] = d[c].astype(str).str.strip()
    d["decision"] = d["decision"].str.lower()
    d = d[d["decision"] != ""]
    bad = d[~d["decision"].isin(DECISIONS)]
    if len(bad):
        raise ValueError(f"{path}: decision must be frame, description or drop (or empty); "
                         f"found {sorted(set(bad['decision']))[:5]} on {', '.join(bad['axis_id'].head(5))}")
    empty = d[(d["left"] == "") | (d["right"] == "") | (d["axis_id"] == "")]
    if len(empty):
        raise ValueError(f"{path}: axis_id, left and right are needed for every decided axis "
                         f"(rows: {', '.join(map(str, empty.index[:5]))})")
    return d[DECISION_COLS].drop_duplicates("axis_id", keep="last").reset_index(drop=True)


def merge_decisions(old, new):
    """New decisions replace old ones on the same axis; the rest of the old ones stay."""
    both = pd.concat([old[DECISION_COLS], new[DECISION_COLS]], ignore_index=True)
    return both.drop_duplicates("axis_id", keep="last").reset_index(drop=True)


def add_decided(pool, dec):
    """Mark the pool's decisions (column `decision`) and add confirmed axes the pool lacks
    (source "hand"). An axis is matched by axis_id, else by its two poles in either order."""
    pool = pool.copy()
    pool["decision"] = ""
    by_id = {a: i for i, a in enumerate(pool["axis_id"])}
    by_pair = {}
    for i, (l, r) in enumerate(zip(pool["left"], pool["right"])):
        by_pair.setdefault(frozenset([frozenset(pole_words(l)), frozenset(pole_words(r))]), i)
    extra = []
    for _, d in dec.iterrows():
        i = by_id.get(d["axis_id"])
        if i is None:
            i = by_pair.get(frozenset([frozenset(pole_words(d["left"])), frozenset(pole_words(d["right"]))]))
        if i is not None:
            pool.iloc[i, pool.columns.get_loc("decision")] = d["decision"]
        elif d["decision"] != "drop":
            extra.append({"axis_id": d["axis_id"], "left": d["left"], "right": d["right"], "label_left": "",
                          "label_right": "", "source": "hand", "decision": d["decision"]})
    if extra:
        pool = pd.concat([pool, pd.DataFrame(extra)], ignore_index=True)
    return pool


def confirm(cfg, source):
    """Merge the decision column of a reviewed file (review_sets.csv, to_review.csv or any file
    with axis_id, left, right, decision) into the decisions file."""
    s = settings(cfg)
    new = read_decisions(cfg.path(source))
    path = cfg.path(s["decisions_file"])
    old = read_decisions(path)
    merged = merge_decisions(old, new)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    changed = new["axis_id"].isin(old["axis_id"]).sum()
    log.info("Confirmed %d decisions from %s (%d replace earlier ones): %d decided axes in %s "
             "(frame %d, description only %d, drop %d)", len(new), source, changed, len(merged), path,
             *(int((merged["decision"] == k).sum()) for k in DECISIONS))
    return merged


# --------------------------------------------------------------------------- the stages ----
def greedy_groups(R, order, threshold, protected=None):
    """Near-duplicate groups. R: |correlation| matrix (axes x axes); order: axis indexes in
    keeping order. Each axis joins the kept axis it correlates with most if that is above the
    threshold, else it is kept itself; so no two kept axes exceed the threshold, except
    `protected` ones (bool per axis: confirmed by hand), which are always kept.
    Returns (kept indexes in keeping order, group = the kept index each axis belongs to)."""
    kept, group = [], np.full(R.shape[0], -1)
    for i in order:
        if protected is not None and protected[i]:
            kept.append(i)
            group[i] = i
            continue
        if kept:
            r = R[i, kept]
            j = int(np.argmax(r))
            if r[j] > threshold:
                group[i] = kept[j]
                continue
        kept.append(i)
        group[i] = i
    return kept, group


def commonness(pool, articles):
    """How common a pair is in our articles: the article count of its rarer pole (a pole counts
    as its most common synonym; 0 when no synonym is in the vocabulary)."""
    def pole(v):
        return max([articles.get(w, 0) for w in pole_words(v)] or [0])
    return [min(pole(l), pole(r)) for l, r in zip(pool["left"], pool["right"])]


def pole_vectors(store, pool):
    """Unit axis vectors (right minus left, synonyms averaged) and pole similarities."""
    A = np.zeros((len(pool), store.vectors.shape[1]), dtype=np.float32)
    sims = np.zeros(len(pool))
    for j, (l, r) in enumerate(zip(pool["left"], pool["right"])):
        lv = store.get(pole_words(l)).mean(axis=0)
        rv = store.get(pole_words(r)).mean(axis=0)
        v = rv - lv
        n = np.linalg.norm(v)
        A[j] = v / n if n > 0 else v
        sims[j] = float(lv @ rv / max(np.linalg.norm(lv) * np.linalg.norm(rv), 1e-12))
    return A, sims


def bias_scores(F, W, A):
    """S5 (score)'s bias: (counts @ word scores) / words per article, in axis chunks."""
    n = np.maximum(np.asarray(F.sum(axis=1)).ravel(), 1e-12)
    out = np.empty((F.shape[0], A.shape[0]), dtype=np.float32)
    for j in range(0, A.shape[0], AXIS_CHUNK):
        out[:, j:j + AXIS_CHUNK] = np.asarray(F @ (W @ A[j:j + AXIS_CHUNK].T)) / n[:, None]
    return out


def correlation(B):
    """|Pearson correlation| between the columns of B (float32)."""
    Z = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
    return np.abs((Z.T @ Z) / len(B)).astype(np.float32)


# ------------------------------------------------------------------------------- running ----
def _pool(cfg, s):
    cand = read_candidates(cfg.path(s["candidates"]), s["sheet"])
    base = load_axes(cfg.path(s["base_axes"]))
    pool = add_decided(build_pool(cand, base), read_decisions(cfg.path(s["decisions_file"])))
    return pool, len(cand), len(base)


def run_embed(cfg):
    """Embed the pool's pole words not yet in S5 (embed)'s cache (needs the GPU)."""
    from steps.s5_microframe.embed import VectorStore
    s = settings(cfg)
    pool, nc, nb = _pool(cfg, s)
    words = sorted({w for c in ("left", "right") for v in pool[c] for w in pole_words(v)})
    log.info("Pool: %d axes (%d candidates, %d current); %d pole words", len(pool), nc, nb, len(words))
    store = VectorStore(cfg)
    new = store.ensure(words, "Pole words")
    return {"axes": len(pool), "pole_words": len(words), "embedded": new}


def run_select(cfg):
    """Stages 1-5. Writes data/axis_preparation/."""
    from steps.s5_microframe.embed import VectorStore
    from steps.s6_frame_model import frames as FR
    t0 = time.time()
    s, fs = settings(cfg), FR.settings(cfg)
    out = cfg.tool_dir("axis_preparation")
    pool, nc, nb = _pool(cfg, s)
    store = VectorStore(cfg)
    words = sorted({w for c in ("left", "right") for v in pool[c] for w in pole_words(v)})
    missing = [w for w in words if w not in store.index]
    if missing:
        raise RuntimeError(f"{len(missing)} pole words have no vector yet; run "
                           "'python tools/prepare_axes.py embed' first (needs the GPU).")
    vocab = (cfg.step_dir("embed") / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    vset = set(vocab)
    log.info("Pool: %d axes (%d candidates, %d current; %d candidate pairs were current axes)",
             len(pool), nc, nb, nc - (len(pool) - nb))

    # 1 prepare
    A, sims = pole_vectors(store, pool)
    pool["pole_similarity"] = sims.round(4)
    pool["both_in_vocabulary"] = [all(any(w in vset for w in pole_words(v)) for v in (l, r))
                                  for l, r in zip(pool["left"], pool["right"])]
    vf = pd.read_csv(cfg.step_dir("embed") / "vocabulary.csv", encoding="utf-8-sig")
    pool["commonness"] = commonness(pool, dict(zip(vf["word"], vf["articles"])))
    pool["stage"], pool["reason"] = "", ""
    confirmed = pool["decision"].isin(["frame", "description"]).values
    if confirmed.any():
        log.info("Hand decisions: %d confirmed axes (%d added by hand), %d dropped", int(confirmed.sum()),
                 int((pool["source"] == "hand").sum()), int((pool["decision"] == "drop").sum()))
    too_alike = (pool["pole_similarity"] > s["pole_similarity_max"]) & ~confirmed
    pool.loc[too_alike, ["stage", "reason"]] = ["1 prepare", f"pole similarity > {s['pole_similarity_max']}"]

    # 2 clean
    pool["negation"] = [is_negation(l, r, s["negation_prefixes"]) for l, r in zip(pool["left"], pool["right"])]
    sets = pool.apply(lambda r: frozenset([frozenset(pole_words(r["left"])), frozenset(pole_words(r["right"]))]), axis=1)
    rep = sets.duplicated() & (pool["stage"] == "") & ~confirmed
    pool.loc[rep, ["stage", "reason"]] = ["2 clean", "repeat of another axis"]
    dropped = (pool["decision"] == "drop") & (pool["stage"] == "")
    pool.loc[dropped, ["stage", "reason"]] = ["2 clean", "dropped in review"]

    # 3 merge: bias on all our articles (cached by pool fingerprint)
    live = np.flatnonzero(pool["stage"].values == "")
    # the cache depends on the axes, the vector model, the vocabulary and the articles (S5 (embed))
    edir = cfg.step_dir("embed")
    h = hashlib.md5("\n".join(pool["axis_id"].iloc[live]).encode() + store.dir.name.encode())
    for f in ("vocabulary.txt", "docs.csv"):
        h.update((edir / f).read_bytes())
    key = h.hexdigest()[:12]
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    W = store.get(vocab)
    if (cache / f"bias_ours_{key}.npy").exists():
        B = np.load(cache / f"bias_ours_{key}.npy")
        log.info("Bias of our articles from the cache (%s)", key)
    else:
        import scipy.sparse as sp
        F = sp.load_npz(cfg.step_dir("embed") / "doc_term.npz").tocsr().astype(np.float64)
        log.info("Bias of %d articles on %d axes ...", F.shape[0], len(live))
        B = bias_scores(F, W, A[live])
        np.save(cache / f"bias_ours_{key}.npy", B)
    log.info("Correlations between %d axes ...", len(live))
    R = correlation(B)
    order_df = pool.iloc[live].assign(_i=np.arange(len(live)))
    order_df = order_df.assign(_current=order_df["source"].eq("current"),
                               _confirmed=order_df["decision"].isin(["frame", "description"]))
    order_df = order_df.sort_values(["_confirmed", "negation", "_current", "both_in_vocabulary", "commonness"],
                                    ascending=[False, True, False, False, False], kind="stable")
    prot = pool["decision"].iloc[live].isin(["frame", "description"]).values
    kept, group = greedy_groups(R, order_df["_i"].values, s["redundancy_r"], prot)
    # confirmed axes that now correlate above the cut-off: listed for a decision, not merged
    pi = np.flatnonzero(prot)
    conf = [{"axis_a": pool["axis_id"].iloc[live[a]], "axis_b": pool["axis_id"].iloc[live[b]],
             "decision_a": pool["decision"].iloc[live[a]], "decision_b": pool["decision"].iloc[live[b]],
             "r": round(float(R[a, b]), 3)}
            for x, a in enumerate(pi) for b in pi[x + 1:] if R[a, b] > s["redundancy_r"]]
    pd.DataFrame(conf, columns=["axis_a", "axis_b", "decision_a", "decision_b", "r"]).to_csv(
        out / "confirmed_conflicts.csv", index=False, encoding="utf-8-sig")
    if conf:
        log.warning("%d pairs of confirmed axes correlate above %.2f: see confirmed_conflicts.csv",
                    len(conf), s["redundancy_r"])
    gid = pool["axis_id"].iloc[live].values[group]
    pool["group"] = ""
    pool.loc[pool.index[live], "group"] = gid
    merged = live[[i for i in range(len(live)) if group[i] != i]]
    pool.loc[pool.index[merged], ["stage", "reason"]] = ["3 merge", "near-duplicate of the group's kept axis"]
    pool["max_r_to_kept"] = np.nan
    pool.loc[pool.index[live], "max_r_to_kept"] = np.array(
        [np.sort(R[i, kept])[-2] if group[i] == i and len(kept) > 1 else R[i, group[i]] for i in range(len(live))]).round(3)

    # 4 spread
    pool["spread"] = np.nan
    pool.loc[pool.index[live], "spread"] = B.std(0).round(6)
    keep_idx = live[kept]
    kept_df = pool.loc[pool.index[keep_idx]].copy()
    kept_df["_col"] = kept
    kept_df = kept_df.sort_values("spread", ascending=False)
    kept_df["spread_rank"] = np.arange(1, len(kept_df) + 1)
    pool["spread_rank"] = np.nan
    pool.loc[kept_df.index, "spread_rank"] = kept_df["spread_rank"].values
    pool.loc[kept_df.index, "stage"] = "kept"
    pool.loc[pool.index[live[group != np.arange(len(live))]], "stage"] = "3 merge"
    # negation pairs that remain: words furthest toward the negated pole
    neg_kept = kept_df[kept_df["negation"]]
    pool["negated_pole_words"] = ""
    for i, r in neg_kept.iterrows():
        a = A[i]
        proj = W @ a
        neg_left = any(any(w2 == p + w1 for p in s["negation_prefixes"]) for w1 in pole_words(r["right"]) for w2 in pole_words(r["left"]))
        idx = np.argsort(proj)[:10] if neg_left else np.argsort(proj)[::-1][:10]
        tops = [vocab[k] for k in idx]
        share = np.mean([bool(re.match("^(" + "|".join(s["negation_prefixes"]) + ")", w)) for w in tops])
        pool.loc[i, "negated_pole_words"] = " ".join(tops) + f"  ({share:.0%} negated)"

    sizes_of = pool.loc[pool.index[live]].groupby("group").size()
    pool["group_members"] = pool["axis_id"].map(sizes_of).fillna(0).astype(int)
    cols = ["axis_id", "left", "right", "source", "decision", "stage", "reason", "group", "group_members", "negation",
            "both_in_vocabulary", "commonness", "pole_similarity", "max_r_to_kept", "spread", "spread_rank",
            "negated_pole_words"]
    pool[cols].to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    g = pool.loc[pool.index[live]].groupby("group")
    groups = pd.DataFrame({"kept_axis": g.size().index, "members": g.size().values,
                           "member_axes": g["axis_id"].apply(lambda x: " ; ".join(x)).values})
    groups = groups.sort_values("members", ascending=False)
    groups.to_csv(out / "groups.csv", index=False, encoding="utf-8-sig")
    # undecided axes to review: the top review_depth kept axes by spread without a decision
    ex = {k: " ; ".join([x for x in m.split(" ; ") if x != k][:6])
          for k, m in zip(groups["kept_axis"], groups["member_axes"])}
    tr = pool[(pool["stage"] == "kept") & (pool["decision"] == "") & (pool["spread_rank"] <= s["review_depth"])]
    tr = tr.sort_values("spread_rank").assign(group_examples=lambda d: d["axis_id"].map(ex).fillna(""),
                                              decision="", note="")
    tr[["spread_rank", "axis_id", "left", "right", "source", "negation", "commonness", "group_members",
        "group_examples", "decision", "note"]].to_csv(out / "to_review.csv", index=False, encoding="utf-8-sig")
    log.info("%d undecided axes in the top %d by spread: to_review.csv (fill its decision column, then "
             "'python tools/prepare_axes.py confirm --from %s')", len(tr), s["review_depth"],
             (out / "to_review.csv").as_posix())
    log.info("Kept %d of %d axes (%d too-alike poles, %d repeats, %d merged at |r| > %.2f); "
             "%d kept axes are current ones, %d negation pairs remain",
             len(kept_df), len(pool), int(too_alike.sum()), int(rep.sum()), len(merged), s["redundancy_r"],
             int((kept_df["source"] == "current").sum()), int(kept_df["negation"].sum()))
    np.save(cache / f"kept_cols_{key}.npy", kept_df["_col"].values)

    # 5 sizes
    C = FR.load_cook(cfg, fs)
    O = FR.load_ours(cfg, fs, C["frames"])
    Fc = FR.cook_counts(cfg, C["docs"], vocab)
    Bc = bias_scores(Fc, W, A[live])
    Bo = B[O["rows"]]
    rows = []

    def evaluate(name, n_axes, Xc, Xo):
        for d in ("A", "B", "C"):
            Y, S, P = FR.run_design(d, Xc, Xo, C, O, fs, fs["seed"])
            rows.append({"axis_set": name, "axes": n_axes, "design": d,
                         "mean_auc": round(FR.mean_auc(Y, S), 4), "micro_f1": round(FR.f1_score(P, Y), 4)})
        log.info("%-28s A %.3f / %.3f   B %.3f / %.3f   C %.3f / %.3f", name,
                 *[v for r in rows[-3:] for v in (r["mean_auc"], r["micro_f1"])])

    evaluate("current 168 (S5 (score))", C["B"].shape[1], C["B"], O["B"])
    order_cols = kept_df["_col"].values
    for n in s["sizes"]:
        if n > len(order_cols):
            continue
        cols_n = order_cols[:n]
        evaluate(f"top {n} by spread", n, Bc[:, cols_n].astype(np.float64), Bo[:, cols_n].astype(np.float64))
    pd.DataFrame(rows).to_csv(out / "sizes.csv", index=False, encoding="utf-8-sig")
    log.info("Done in %.1f min. Results in %s", (time.time() - t0) / 60, out)
    return {"pool": len(pool), "kept": len(kept_df), "sizes": rows}


def write_axes(cfg, size, out=None, include=()):
    """Write the top-`size` kept axes (by spread) as an axis file, leaving out axes decided 'drop'.
    `include`: axis files whose axes are added after them (those already in are not repeated), so
    one file can hold every axis the pipeline scores. `out` defaults to output_file."""
    s = settings(cfg)
    c = pd.read_csv(cfg.tool_dir("axis_preparation") / "candidates.csv", encoding="utf-8-sig",
                    dtype={"label_left": str})
    dropped = set(read_decisions(cfg.path(s["decisions_file"])).query("decision == 'drop'")["axis_id"])
    k = c[(c["stage"] == "kept") & ~c["axis_id"].isin(dropped)].sort_values("spread_rank").head(size)
    base = load_axes(cfg.path(s["base_axes"])).set_index("axis_id")
    rows = []
    for _, r in k.iterrows():
        lab = base.loc[r["axis_id"]] if r["axis_id"] in base.index else None
        rows.append({"axis_id": r["axis_id"], "left": r["left"], "right": r["right"],
                     "label_left": "" if lab is None else lab.get("label_left", ""),
                     "label_right": "" if lab is None else lab.get("label_right", "")})
    have = {r["axis_id"] for r in rows}
    added = 0
    for f in include:
        for _, r in load_axes(cfg.path(f)).iterrows():
            if r["axis_id"] not in have:
                rows.append({c_: r.get(c_, "") for c_ in ("axis_id", "left", "right", "label_left", "label_right")})
                have.add(r["axis_id"])
                added += 1
    path = cfg.path(out or s["output_file"])
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    load_axes(path)
    log.info("Wrote %d axes to %s (top %d by spread, %d dropped in review left out, %d added from %s)",
             len(rows), path, len(k), len(dropped), added, ", ".join(map(str, include)) or "none")
    return path


def write_sets(cfg):
    """Write the frame and description axis files from the hand decisions (frame axes are in both)."""
    s = settings(cfg)
    dec = read_decisions(cfg.path(s["decisions_file"]))
    if dec.empty:
        raise RuntimeError(f"No decisions in {s['decisions_file']} yet; run 'confirm' first")
    base = load_axes(cfg.path(s["base_axes"])).set_index("axis_id")
    paths = {}
    for name, keep in (("frame_file", ["frame"]), ("description_file", ["frame", "description"])):
        rows = []
        for _, r in dec[dec["decision"].isin(keep)].iterrows():
            lab = base.loc[r["axis_id"]] if r["axis_id"] in base.index else None
            rows.append({"axis_id": r["axis_id"], "left": r["left"], "right": r["right"],
                         "label_left": "" if lab is None else lab.get("label_left", ""),
                         "label_right": "" if lab is None else lab.get("label_right", "")})
        path = cfg.path(s[name])
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        load_axes(path)
        paths[name] = path
        log.info("Wrote %d axes to %s", len(rows), path)
    return paths
