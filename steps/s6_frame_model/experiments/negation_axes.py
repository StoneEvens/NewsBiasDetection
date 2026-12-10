"""Stage 7, part B (Plan E): add the cleaned negation axes to design B's axes, in memory.

Reads tools/axis_preparation/negation_check.py's output (data/axis_preparation/negation/):
negation_axes.npz (every negation axis's word scores, versions raw / clean1 / clean3) and
negation_review.csv (the hand review: ok yes / no, version clean1 / clean3, default clean3).

Axis sets (--axis-set in residual_layers.py --stage7):
    ok       the axes marked ok, each in its reviewed version
    all      all negation axes, each in its reviewed version (default clean3)
    ok_raw   the axes marked ok, uncleaned (does the cleaning help?)

A negation axis already among the design's axes (平等|不平等, 不道德|道德 in the 1,000) is replaced by
the new version (ok, all) or left as it is (ok_raw: the raw version is the one already there).
Article scores on a new axis are computed as S5 does: the mean of the article's vocabulary words'
scores (bias = F @ s / n).
"""
import numpy as np
import pandas as pd

SETS = ("ok", "all", "ok_raw")


def load(cfg):
    out = cfg.tool_dir("axis_preparation") / "negation"
    z = np.load(out / "negation_axes.npz", allow_pickle=False)
    rev = pd.read_csv(out / "negation_review.csv", dtype=str, encoding="utf-8-sig").fillna("")
    return {k: z[k] for k in z.files}, rev


def choose(ex, rev, axis_set):
    """(axis_id, version index) of the axes in the set, in the export's order."""
    if axis_set not in SETS:
        raise ValueError(f"axis set must be one of {', '.join(SETS)}")
    versions = list(ex["versions"])
    ok = dict(zip(rev["axis_id"], rev["ok"].str.strip().str.lower()))
    ver = dict(zip(rev["axis_id"], rev["version"])) if "version" in rev else {}
    out = []
    for aid in ex["axis_id"]:
        if axis_set in ("ok", "ok_raw") and ok.get(aid) != "yes":
            continue
        v = "raw" if axis_set == "ok_raw" else (ver.get(aid) or "clean3")
        out.append((str(aid), versions.index(v)))
    return out


def article_scores(tokens_list, vocab, S_new):
    """Mean word score of each article's vocabulary words (articles x new axes), as S5's bias."""
    out = np.zeros((len(tokens_list), S_new.shape[1]))
    for i, toks in enumerate(tokens_list):
        ids = [vocab[t] for t in toks if t in vocab]
        if ids:
            out[i] = S_new[ids].mean(0)
    return out


def extend(D, ex, rev, axis_set, log=None):
    """D from attention.prepare, extended in place: word scores S, article scores B, axes, cols
    and Xa gain the set's axes; a raw negation axis among cols is dropped when its new version
    comes in (ok, all). Returns the axis ids added and the ones replaced."""
    if list(ex["vocabulary"][:50]) != sorted(D["vocab"], key=D["vocab"].get)[:50] or \
            len(ex["vocabulary"]) != len(D["vocab"]):
        raise RuntimeError("negation_axes.npz was exported with another vocabulary: rerun negation_check --export")
    check = list(D["cols"][:3])                          # S5's bias = the mean word score: same here?
    got = article_scores(D["tokens"], D["vocab"], np.asarray(D["S"][:, check], dtype=np.float64))
    gap = float(np.abs(got - D["B"][:, check]).max())
    if gap > 1e-3:
        raise RuntimeError(f"article scores rebuilt from word scores differ from S5's by {gap:.4f}")
    chosen = choose(ex, rev, axis_set)
    idx = {str(a): j for j, a in enumerate(ex["axis_id"])}
    have = {a: j for j, a in enumerate(D["axes"]["axis_id"])}
    cols = list(D["cols"])
    added, replaced, new_cols = [], [], []
    S_new = []
    for aid, v in chosen:
        if aid in have and have[aid] in cols:
            if axis_set == "ok_raw":
                continue                                  # the raw version is already there
            cols.remove(have[aid])
            replaced.append(aid)
        S_new.append(ex["word_scores"][:, idx[aid], v])
        added.append(aid)
    if not added:
        return added, replaced
    S_new = np.stack(S_new, axis=1).astype(np.float32)
    n_old = D["S"].shape[1]
    D["S"] = np.hstack([np.asarray(D["S"], dtype=np.float32), S_new])
    D["B"] = np.hstack([D["B"], article_scores(D["tokens"], D["vocab"], S_new)])
    j = idx
    rows = pd.DataFrame({"axis_id": [f"neg:{a}" for a in added],
                         "left": [str(ex["left"][j[a]]) for a in added],
                         "right": [str(ex["right"][j[a]]) for a in added]})
    D["axes"] = pd.concat([D["axes"], rows], ignore_index=True)
    new_cols = list(range(n_old, n_old + len(added)))
    D["cols"] = np.array(cols + new_cols)
    D["Xa"] = D["B"][:, D["cols"]]
    if log:
        log.info("axis set %s: %d negation axes added, %d replaced (%s); %d axes in all", axis_set, len(added),
                 len(replaced), ", ".join(replaced) or "none", len(D["cols"]))
    return added, replaced
