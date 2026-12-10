"""Plan E, stage 1: read an article sentence by sentence instead of as one average.

    python -m steps.s6_frame_model.experiments.attention --config config.prototype.yaml

The model is unchanged: each frame's essence and weights W = E . inverse(Sigma) are fitted on
whole articles (S6, closed form). What changes is how an article is read. The article is cut into
units (sentences, merged until each has at least N vocabulary words, or fixed windows of
sentences); each unit gets bias scores like an article (the average word score on every axis),
standardized with the article model's mean and spread, and a frame score s_i = w . z_i. The
article's frame score pools its units:

    unit_mean   mean of s_i (every unit counts once)
    max         max of s_i
    top2, top3  mean of the k highest s_i
    soft        sum softmax(tau * s_i) * s_i, tau per frame = c / spread of the training units'
                scores, c chosen inside the training folds (highest AUC on out-of-fold scores);
                c -> 0 is unit_mean, c -> infinity is max
    article     today's model (the article's own bias), for comparison

Cut-offs as S6 (share), fitted on the out-of-fold pooled scores of the training articles.
Designs as S6: B on news (k-fold, the models' vote), A on cook (train + valid -> test, coders).
With one unit per article, unit_mean equals article (a check, tests/test_attention.py).

Sentence boundaries come from S2's cleaned text and tokens, without a new segmentation: every
token is found in the text with whitespace removed (CKIP joins across spaces: "800 萬" -> 800萬);
sentences end at 。！？!? (a closing quote or bracket stays with them) and at line breaks.

Output (output/<dataset>/s6/experiments/attention/): results.csv (unit, pooling, design, frame,
AUC, F1 ...), summary.csv (ALL rows), units.csv (units per article per unit setting),
explain.csv (N = 15, soft: the units with the most attention in the first fold's top articles).
"""
from __future__ import annotations

import argparse
import re
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import load_config, log, setup_logging

_END = re.compile(r"[。！？!?]+[」』）)\"”’]*|\n+")
UNITS = [("min10", 10), ("min15", 15), ("min20", 20), ("win2", 2), ("win3", 3)]
POOLINGS = ["article", "unit_mean", "max", "top2", "top3", "soft"]
SOFT_C = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


# ------------------------------------------------------------------------------ units ----
def sentence_ends(text: str, tokens: list[str]) -> list[int]:
    """Token index where each sentence ends (exclusive), from the cleaned text; the last is
    len(tokens). Sentences without tokens are dropped."""
    keep = [i for i, ch in enumerate(text) if not ch.isspace()]
    flat = "".join(text[i] for i in keep).lower()
    bounds = [m.end() for m in _END.finditer(text)]
    ends, pos, sent, b = [], 0, 0, 0
    for t_i, t in enumerate(tokens):
        tt = re.sub(r"\s", "", t.lower())
        j = flat.find(tt, pos)
        if j < 0:                                  # not found: stays in the current sentence
            continue
        start = keep[j]
        pos = j + len(tt)
        s = sent
        while b < len(bounds) and start >= bounds[b]:
            b += 1
            s += 1
        if s != sent and t_i > 0 and (not ends or ends[-1] != t_i):
            ends.append(t_i)
        sent = s
    if not ends or ends[-1] != len(tokens):
        ends.append(len(tokens))
    return [e for e in ends if e > 0]


def make_units(ends, counts, n_min=None, window=None):
    """Token ranges [(start, end)] of the units. counts: vocabulary words per token (0/1).
    n_min: merge a sentence with fewer than n_min vocabulary words into the next until it has
    n_min; a short end joins the previous unit. window: every run of `window` consecutive
    sentences (step 1); an article with fewer sentences is one unit."""
    sents = list(zip([0] + ends[:-1], ends))
    if window:
        if len(sents) <= window:
            return [(0, ends[-1])]
        return [(sents[i][0], sents[i + window - 1][1]) for i in range(len(sents) - window + 1)]
    csum = np.concatenate([[0], np.cumsum(counts)])
    units, start = [], 0
    for _, e in sents:
        if csum[e] - csum[start] >= n_min:
            units.append((start, e))
            start = e
    if start < ends[-1]:
        if units:
            units[-1] = (units[-1][0], ends[-1])
        else:
            units.append((0, ends[-1]))
    return units


def unit_counts(tokens_list, ends_list, index, n_min=None, window=None):
    """Sparse unit x vocabulary counts, the article of every unit, words per unit and each unit's
    token range. Units without vocabulary words are dropped."""
    rows, cols, vals, art, n, rng_ = [], [], [], [], [], []
    r = 0
    for a, (toks, ends) in enumerate(zip(tokens_list, ends_list)):
        ids = np.array([index.get(t, -1) for t in toks], dtype=np.int64)
        for s, e in make_units(ends, (ids >= 0).astype(int), n_min, window):
            w = ids[s:e]
            w = w[w >= 0]
            if not len(w):
                continue
            u, c = np.unique(w, return_counts=True)
            rows += [r] * len(u)
            cols += u.tolist()
            vals += c.tolist()
            art.append(a)
            n.append(int(c.sum()))
            rng_.append((s, e))
            r += 1
    C = sp.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(r, len(index)))
    return C, np.array(art, dtype=np.int64), np.array(n), rng_


def unit_bias(C, S, n, cols, chunk=20000):
    """Average word score of every unit on the design's axes (units x axes, float32), as S5
    scores an article (bias = counts @ word scores / words)."""
    Sc = np.asarray(S[:, cols], dtype=np.float64)
    out = np.empty((C.shape[0], len(cols)), dtype=np.float32)
    for i in range(0, C.shape[0], chunk):
        out[i:i + chunk] = (C[i:i + chunk] @ Sc) / n[i:i + chunk, None]
    return out


# ---------------------------------------------------------------------------- pooling ----
def padded(art, n_articles):
    """articles x max units matrix of unit indices (-1 = none), units in reading order."""
    order = np.argsort(art, kind="stable")
    counts = np.bincount(art, minlength=n_articles)
    width = max(int(counts.max()) if len(counts) else 1, 1)
    P = np.full((n_articles, width), -1, dtype=np.int64)
    pos = np.concatenate([np.arange(c) for c in counts]) if len(art) else np.array([], dtype=np.int64)
    P[art[order], pos] = order
    return P


def pool(Su, P, method, c=None, spread=None):
    """Su: units x frames scores; P: padded unit indices of the articles wanted. Returns
    articles x frames (NaN where a frame has no score or an article no unit).
    soft: tau = c / spread per frame."""
    mask = P >= 0
    V = np.where(mask[:, :, None], Su[np.clip(P, 0, None)], np.nan)        # articles x units x frames
    empty = np.isnan(V).all(axis=1)
    Vf = np.where(np.isnan(V), -np.inf, V)
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "unit_mean":
            out = np.nansum(np.nan_to_num(V), axis=1) / np.maximum((~np.isnan(V)).sum(axis=1), 1)
        elif method == "max":
            out = Vf.max(axis=1)
        elif method in ("top2", "top3"):
            k = int(method[-1])
            srt = -np.sort(-Vf, axis=1)[:, :k]
            ok = np.isfinite(srt)
            out = np.where(ok, srt, 0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        elif method == "soft":
            tau = np.asarray(c, dtype=float) / np.asarray(spread, dtype=float)
            L = Vf * tau[None, None, :]
            L = L - np.where(empty, 0, L.max(axis=1))[:, None, :]
            A = np.exp(L)
            A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-300)
            out = (A * np.nan_to_num(V)).sum(axis=1)
        else:
            raise ValueError(method)
    out = np.asarray(out, dtype=np.float64)
    out[empty] = np.nan
    return out


def attention_weights(su, c, spread):
    """Soft-attention weights of one article's units for one frame."""
    x = np.asarray(su, dtype=float) * (c / spread)
    e = np.exp(x - x.max())
    return e / e.sum()


def score_rows(model, X, chunk=20000):
    """model.score in chunks (units x frames, float64)."""
    out = np.empty((len(X), model.W.shape[0]))
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = model.score(X[i:i + chunk])
    return out


# ------------------------------------------------------------------------- evaluation ----
def fold_models(D, s, train):
    """The article-level model on `train` and one per inner fold (the same inner split S6's
    fit_full uses, so the article row reproduces S6)."""
    from sklearn.model_selection import KFold
    from steps.s6_frame_model.frames import make_projection
    X, Y, G = D["Xa"], D["Y"], D["groups"]
    m = make_projection(s).fit(X[train], Y[train], s["min_articles"], G[train])
    inner = []
    for a, b in KFold(min(s["inner_folds"], len(train)), shuffle=True, random_state=s["seed"]).split(train):
        mi = make_projection(s).fit(X[train[a]], Y[train[a]], s["min_articles"], G[train[a]])
        inner.append((train[b], mi))
    return {"train": train, "model": m, "inner": inner}


def _best_c(oof, y_all, cands):
    """Per frame, the c with the highest AUC on the training articles' out-of-fold scores."""
    from sklearn.metrics import roc_auc_score
    K = y_all.shape[1]
    best = np.full(K, cands[0], dtype=float)
    for k in range(K):
        aucs = []
        for c in cands:
            v, y = oof[c][:, k], y_all[:, k]
            ok = ~np.isnan(v)
            aucs.append(roc_auc_score(y[ok], v[ok]) if ok.any() and 0 < y[ok].sum() < ok.sum() else -1.0)
        best[k] = cands[int(np.argmax(aucs))]
    return best


def _fill(S, model, X):
    """An article without a unit (no vocabulary word in any unit) keeps its article score."""
    miss = np.isnan(S).all(axis=1)
    if miss.any():
        S = S.copy()
        S[miss] = model.score(X[miss])
    return S


def evaluate_unit(D, s, folds, U, Pall, unit_art, methods):
    """{method: (Y, S, P, c)} over the test articles for one unit setting (U None: the article)."""
    from steps.s6_frame_model.frames import cutoffs, present
    Y = D["Y"]
    K = Y.shape[1]
    res = {m: ([], [], [], []) for m in methods}
    for f in folds:
        train, test, m = f["train"], f["test"], f["model"]
        pos = {a: i for i, a in enumerate(train)}
        if U is not None:
            Su = score_rows(m, U)
            Su_in = [score_rows(mi, U) for _, mi in f["inner"]]
            spread = np.nanstd(Su[np.isin(unit_art, train)], axis=0)
            spread[~(spread > 0)] = 1.0
        for method in methods:
            cands = SOFT_C if method == "soft" else [None]
            oof = {c: np.full((len(train), K), np.nan) for c in cands}
            for j, (held, mi) in enumerate(f["inner"]):
                rows = [pos[a] for a in held]
                for c in cands:
                    oof[c][rows] = (mi.score(D["Xa"][held]) if method == "article"
                                    else _fill(pool(Su_in[j], Pall[held], method, c, spread), mi, D["Xa"][held]))
            if method == "soft":
                c_used = _best_c(oof, Y[train], cands)
                S_tr = np.column_stack([oof[c_used[k]][:, k] for k in range(K)])
            else:
                c_used, S_tr = None, oof[None]
            cut = cutoffs(S_tr, Y[train], s["threshold"], s["precision_target"], s["false_alarm"])
            S_te = (m.score(D["Xa"][test]) if method == "article"
                    else _fill(pool(Su, Pall[test], method, c_used, spread), m, D["Xa"][test]))
            for lst, v in zip(res[method], (Y[test], S_te, present(S_te, cut), c_used)):
                lst.append(v)
    out = {}
    for method, (Ys, Ss, Ps, cs) in res.items():
        c = np.mean(cs, axis=0) if cs and cs[0] is not None else None
        out[method] = (np.vstack(Ys), np.vstack(Ss), np.vstack(Ps), c)
    return out


# ---------------------------------------------------------------------------------- run ----
def prepare(cfg, s, dataset, design=None):
    """S6's dataset (load_set) plus the texts, sentence ends, word scores and the design's axes
    (design B on news, A on cook unless given)."""
    from steps.s2_preprocess import load_articles
    from steps.s5_microframe import load_words
    from steps.s6_frame_model.frames import axis_columns, group_matrix, load_set
    D = load_set(cfg, s, dataset)
    gnames = sorted({n for w in D["groups"] for n in w})
    D["groups"] = group_matrix(D["groups"], gnames)
    D["group_names"] = gnames
    text = {a["article_id"]: a["text"] for a in load_articles(dataset=dataset)}
    D["ends"] = [sentence_ends(text[a], t) for a, t in zip(D["ids"], D["tokens"])]
    words = load_words(dataset=dataset)
    if words["axis_ids"] != list(D["axes"]["axis_id"]):
        raise RuntimeError(f"{dataset}: s5_word_scores' axes differ from s5_axes")
    D["vocab"] = {w: i for i, w in enumerate(words["vocabulary"])}
    D["S"] = words["word_scores"]
    D["design"] = design or ("B" if dataset == "news" else "A")
    D["cols"] = axis_columns(cfg, s, D["axes"], D["design"], D["B"].shape[1])
    D["Xa"] = D["B"][:, D["cols"]]
    return D


def make_folds(D, s):
    from sklearn.model_selection import KFold
    n = len(D["Y"])
    if D["design"] == "B":
        split = KFold(s["cv_folds"], shuffle=True, random_state=s["seed"]).split(np.arange(n))
    else:
        tr = np.flatnonzero(np.isin(D["split"], ["train", "valid", "dev"]))
        split = [(tr, np.flatnonzero(D["split"] == "test"))]
    folds = []
    for tr, te in split:
        f = fold_models(D, s, tr)
        f["test"] = te
        folds.append(f)
    return folds


def run(cfg, datasets=("news", "cook"), units=UNITS, n_boot=200, explain_n=3):
    from steps.s6_frame_model.frames import FRAMES, evaluate, settings
    s = settings(cfg)
    if s["features"] != "bias":
        raise RuntimeError("the attention experiment scores bias only (frames.features: bias)")
    out_all = []
    for dataset in datasets:
        t0 = time.time()
        D = prepare(cfg, s, dataset)
        n = len(D["Y"])
        folds = make_folds(D, s)
        log.info("%s (design %s): %d articles, %d axes, %d folds", dataset, D["design"], n, len(D["cols"]), len(folds))
        rows, unit_rows, explain = [], [], []
        for name, val in [("article", None)] + list(units):
            if name == "article":
                U = Pall = art = None
                methods = ["article"]
            else:
                kw = {"window": val} if name.startswith("win") else {"n_min": val}
                C, art, nw, ranges = unit_counts(D["tokens"], D["ends"], D["vocab"], **kw)
                U = unit_bias(C, D["S"], nw, D["cols"])
                del C
                Pall = padded(art, n)
                per = np.bincount(art, minlength=n)
                unit_rows.append({"unit": name, "units": int(len(art)), "articles_without_unit": int((per == 0).sum()),
                                  "per_article_median": float(np.median(per)), "per_article_max": int(per.max()),
                                  "one_unit_share": round(float((per == 1).mean()), 3),
                                  "words_per_unit_median": float(np.median(nw)),
                                  "units_under_min": None if name.startswith("win") else int((nw < val).sum())})
                methods = [m for m in POOLINGS if m != "article"]
            res = evaluate_unit(D, s, folds, U, Pall, art, methods)
            for method, (Y, S_, P_, c) in res.items():
                for k, r in enumerate(evaluate(Y, S_, P_, np.random.default_rng(s["seed"]), n_boot)):
                    rows.append({"dataset": dataset, "design": D["design"], "unit": name, "pooling": method,
                                 "frame": FRAMES[k] if k < len(FRAMES) else "ALL",
                                 "soft_c": float(c[k]) if c is not None and k < len(FRAMES) else None, **r})
                a = rows[-1]
                log.info("%s %-7s %-9s mean AUC %.3f, micro-F1 %.3f [%.3f, %.3f]", dataset, name, method,
                         a["auc"], a["f1"], a["f1_low"], a["f1_high"])
            if name == "min15" and explain_n and "soft" in res:
                explain += explain_rows(D, folds[0], U, Pall, art, ranges, res["soft"][3], explain_n)
            del U
        out_dir = cfg.step_dir("frames", dataset=dataset) / "experiments" / "attention"
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.round(4).to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
        df[df["frame"] == "ALL"].round(4).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(unit_rows).to_csv(out_dir / "units.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(explain).to_csv(out_dir / "explain.csv", index=False, encoding="utf-8-sig")
        log.info("%s done in %.1f min; results in %s", dataset, (time.time() - t0) / 60, out_dir)
        out_all.append(df)
    return pd.concat(out_all, ignore_index=True)


def explain_rows(D, fold, U, Pall, art, ranges, c, n_articles, top=3):
    """For each frame, the n_articles labelled articles of the first fold's test set that soft
    attention (N = 15) scores highest: their units with the most attention, with the words."""
    from steps.s6_frame_model.frames import FRAMES
    m, test = fold["model"], fold["test"]
    train = fold["train"]
    Su = score_rows(m, U)
    spread = np.nanstd(Su[np.isin(art, train)], axis=0)
    spread[~(spread > 0)] = 1.0
    S_te = pool(Su, Pall[test], "soft", c, spread)
    out = []
    for k, f in enumerate(FRAMES):
        if np.isnan(S_te[:, k]).all():
            continue
        order = np.argsort(-np.nan_to_num(S_te[:, k], nan=-np.inf))
        cand = [test[i] for i in order if D["Y"][test[i], k] == 1][:n_articles]
        for i in cand:
            idx = Pall[i][Pall[i] >= 0]
            w = attention_weights(Su[idx, k], c[k], spread[k])
            for rank, j in enumerate(np.argsort(-w)[:top], 1):
                st, en = ranges[idx[j]]
                out.append({"frame": f, "article_id": D["ids"][i], "rank": rank, "units_in_article": int(len(idx)),
                            "attention": round(float(w[j]), 3), "unit_score": round(float(Su[idx[j], k]), 4),
                            "words": " ".join(D["tokens"][i][st:en])[:300]})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dataset", choices=["news", "cook", "both"], default="both")
    p.add_argument("--bootstrap", type=int, default=200, help="evaluation resamples (default 200)")
    a = p.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    run(cfg, ("news", "cook") if a.dataset == "both" else (a.dataset,), n_boot=a.bootstrap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
