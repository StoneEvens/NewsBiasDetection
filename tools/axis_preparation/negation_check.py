"""Stage 7, part A (Plan E): do negation axes measure the concept or the word's form?

    python -m tools.axis_preparation.negation_check [--config config.prototype.yaml]

Axes whose poles are a negation pair (安全|不安全, 平等|不平等) lean on every negated word: in the
embedding space every 不X word shares a "negated form" component, so v(不安全) - v(安全) points
mostly along it. This check uses S5's cached word vectors only (no embedding model, no rescoring):

1 pairs      every vocabulary word X (2+ characters) whose negated form p+X (p a negation prefix
             from axis_preparation.negation_prefixes) is also a vocabulary word; split in half
             at random (seed 42): the first half estimates the direction, the second checks it
2 direction  n = the normalized mean of unit(v(p+X) - v(X)) over the first half (all prefixes
             pooled); also the top 3 principal directions of those differences
3 cleaning   each negation axis among axis preparation's candidates (as S5 builds axes: right
             pole minus left pole, synonyms averaged, unit length) minus its component along n
             ("clean1") or along the space of n and the top 3 directions ("clean3"), renormalized
4 measures   per axis and version (raw, clean1, clean3), the negated pole being the one whose
             words carry the prefix:
               neg_top10, neg_top50   share of the 10 / 50 vocabulary words furthest toward the
                                      negated pole that start with a negation prefix
               base_rate              the same share over the whole vocabulary
               cos_n                  cosine of the axis with n
               heldout_move           mean projection of the held-out pairs' v(p+X) - v(X) on the
                                      axis, oriented toward the negated pole (a generic negation's
                                      pull; after cleaning it should be near 0)
               own_move               the same for the axis's own pole pair
               r_negated              correlation of the words' axis scores with "starts with a
                                      negation prefix", oriented toward the negated pole
               antonym_axis, r_antonym  the candidate axis without negation that shares a pole
                                      word (安全|危險 for 安全|不安全) with the highest |r| of word
                                      scores, and that r (oriented so positive = same direction)
               words_negated, words_other  the top 10 words toward each pole
5 pass rule  clean1 passes when neg_top50 is within 10 points of the base rate; the hand review
             (negation_review.csv, column ok: yes / no) decides whether the words read as the
             concept

Output: data/axis_preparation/negation/ (pairs.csv, directions.npz, axes.csv, negation_review.csv,
info.json; with --export also negation_axes.npz, every negation axis's word scores per version, for
part B). Nothing in the pipeline reads it; part B (residual_layers.py) does, only if part A passes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREFIXES = ["未經", "沒有", "不", "非", "無", "未", "沒"]
VERSIONS = ("raw", "clean1", "clean3")
PASS_MARGIN = 0.10
N_PCS = 3


def pole_words(value):
    return [w.strip() for w in str(value).split("/") if w.strip()]


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def starts_negated(word, prefixes):
    return any(word.startswith(p) and len(word) > len(p) for p in prefixes)


# --------------------------------------------------------------------------------- pairs ----
def find_pairs(vocab, prefixes, min_len=2):
    """(word, negated form, prefix) for every vocabulary word whose negated form is a word too.
    Longer prefixes first, so 沒有X is not also counted as 沒 + 有X."""
    vs = set(vocab)
    out, seen = [], set()
    for p in sorted(prefixes, key=len, reverse=True):
        for x in vocab:
            if len(x) >= min_len and p + x in vs and p + x not in seen:
                out.append((x, p + x, p))
                seen.add(p + x)
    return out


def split_pairs(pairs, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    half = len(pairs) // 2
    return np.sort(idx[:half]), np.sort(idx[half:])


def negation_direction(D, n_pcs=N_PCS):
    """D: unit pair differences (pairs x dims). n (unit mean), the top principal directions
    (orthonormal, the first aligned with n) and the share of the differences' energy each takes."""
    n = unit(D.mean(0))
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    pcs = Vt[:n_pcs].copy()
    if pcs[0] @ n < 0:
        pcs[0] = -pcs[0]
    energy = (S ** 2) / (S ** 2).sum()
    return n, pcs, energy[:n_pcs]


def basis(n, pcs):
    """Orthonormal basis of span(n, pcs) (Gram-Schmidt, n first)."""
    out = [n]
    for v in pcs:
        w = v - sum((v @ b) * b for b in out)
        if np.linalg.norm(w) > 1e-8:
            out.append(unit(w))
    return np.vstack(out)


def clean(a, B):
    """Axis a without its components along the rows of B (orthonormal), renormalized."""
    return unit(a - (B @ a) @ B)


# ---------------------------------------------------------------------------------- axes ----
def negated_side(left, right, prefixes):
    """+1 when the right pole carries the negation (平等|不平等), -1 when the left does, 0 when
    neither pole is a prefix + the other."""
    for a in pole_words(left):
        for b in pole_words(right):
            if any(b == p + a for p in prefixes):
                return 1
            if any(a == p + b for p in prefixes):
                return -1
    return 0


def axis_vector(get, left, right):
    """As S5 builds axes: right pole minus left pole (synonyms averaged), unit length."""
    return unit(get(pole_words(right)).mean(0) - get(pole_words(left)).mean(0))


def measures(a, side, W, vocab, is_neg, held_D, own_d, k=(10, 50)):
    """The measures of one axis version (see the module doc). side: +1 negated pole on the right."""
    s = W @ a * side                                    # oriented: high = toward the negated pole
    order = np.argsort(-s)
    out = {f"neg_top{n}": float(is_neg[order[:n]].mean()) for n in k}
    out["cos_n"] = None                                 # filled by the caller
    out["heldout_move"] = float((held_D @ a * side).mean())
    out["own_move"] = float(own_d @ a * side)
    out["r_negated"] = float(np.corrcoef(s, is_neg.astype(float))[0, 1])
    out["words_negated"] = " ".join(vocab[i] for i in order[:10])
    out["words_other"] = " ".join(vocab[i] for i in order[::-1][:10])
    return out, s


def antonym_match(s, side_s, others, W):
    """Among (axis_id, vector) of candidate axes without negation, the one whose word scores
    correlate most (in absolute value) with s; returns (axis_id, signed r)."""
    best, best_r = "", 0.0
    for aid, v in others:
        r = float(np.corrcoef(s, W @ v)[0, 1])
        if abs(r) > abs(best_r):
            best, best_r = aid, r
    return best, best_r


def check(vocab, W, get, cand, prefixes, seed=42):
    """The whole check on arrays: vocab (list), W (unit vectors, rows as vocab), get(words) ->
    unit vectors, cand (axis preparation's candidates: axis_id, left, right, negation).
    Returns pairs (DataFrame), directions (dict), axes (DataFrame), info (dict)."""
    pairs = find_pairs(vocab, prefixes)
    if len(pairs) < 20:
        raise RuntimeError(f"only {len(pairs)} negation pairs in the vocabulary")
    pos = {w: i for i, w in enumerate(vocab)}
    D = unit(np.vstack([W[pos[b]] - W[pos[a]] for a, b, _ in pairs]))
    fit, held = split_pairs(pairs, seed)
    n, pcs, energy = negation_direction(D[fit])
    B1, B3 = n[None, :], basis(n, pcs)
    is_neg = np.array([starts_negated(w, prefixes) for w in vocab])
    base = float(is_neg.mean())
    held_cos = D[held] @ n

    neg = cand[cand["negation"].astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    plain = cand[~cand["negation"].astype(str).str.lower().isin(["true", "1"])]
    rows = []
    for _, r in neg.iterrows():
        side = negated_side(r["left"], r["right"], prefixes)
        if side == 0:
            continue
        try:
            a = axis_vector(get, r["left"], r["right"])
        except KeyError:
            continue
        neg_pole, other_pole = (r["right"], r["left"]) if side == 1 else (r["left"], r["right"])
        own_d = unit(get(pole_words(neg_pole)).mean(0) - get(pole_words(other_pole)).mean(0))
        others = []
        poles = set(pole_words(r["left"])) | set(pole_words(r["right"]))
        for _, o in plain.iterrows():
            if poles & (set(pole_words(o["left"])) | set(pole_words(o["right"]))):
                try:
                    others.append((o["axis_id"], axis_vector(get, o["left"], o["right"])))
                except KeyError:
                    pass
        for ver, v in (("raw", a), ("clean1", clean(a, B1)), ("clean3", clean(a, B3))):
            m, s = measures(v, side, W, vocab, is_neg, D[held], own_d)
            m["cos_n"] = float(v @ n)
            ant, r_ant = antonym_match(s, side, others, W) if others else ("", np.nan)
            rows.append({"axis_id": r["axis_id"], "left": r["left"], "right": r["right"],
                         "negated_pole": neg_pole, "stage": r.get("stage", ""), "version": ver,
                         "base_rate": base, **m, "antonym_axis": ant, "r_antonym": r_ant})
    axes = pd.DataFrame(rows)
    if len(axes):
        axes["passes"] = np.where(axes["version"] == "raw", False,
                                  axes["neg_top50"] <= axes["base_rate"] + PASS_MARGIN)
    pairs_df = pd.DataFrame(pairs, columns=["word", "negated", "prefix"])
    pairs_df["half"] = np.where(np.isin(np.arange(len(pairs)), fit), "fit", "check")
    pairs_df["cos_to_n"] = D @ n
    info = {"vocabulary": len(vocab), "pairs": len(pairs), "pairs_by_prefix": pairs_df["prefix"].value_counts().to_dict(),
            "base_rate": base, "energy_top_pcs": [float(e) for e in energy],
            "check_half_cos_to_n": {"mean": float(held_cos.mean()), "median": float(np.median(held_cos)),
                                    "share_above_0.5": float((held_cos > 0.5).mean())},
            "per_prefix_cos_to_pooled": {p: float(unit(D[fit][pairs_df["prefix"].values[fit] == p].mean(0)) @ n)
                                         for p in pairs_df["prefix"].unique()
                                         if (pairs_df["prefix"].values[fit] == p).sum() >= 5},
            "negation_axes": int(axes["axis_id"].nunique()) if len(axes) else 0,
            "pass_clean1": int(axes[(axes.version == "clean1")]["passes"].sum()) if len(axes) else 0,
            "pass_clean3": int(axes[(axes.version == "clean3")]["passes"].sum()) if len(axes) else 0}
    return pairs_df, {"n": n, "pcs": pcs, "energy": energy}, axes, info


def review_sheet(axes):
    """One row per axis: raw and clean1 words side by side, the measures, an empty ok column."""
    if not len(axes):
        return pd.DataFrame()
    w = axes.pivot(index="axis_id", columns="version",
                   values=["neg_top50", "words_negated", "words_other", "r_antonym"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    meta = axes[axes.version == "clean3"].set_index("axis_id")[["left", "right", "negated_pole", "stage",
                                                                 "antonym_axis", "passes", "base_rate"]]
    meta = meta.rename(columns={"passes": "passes_clean3"})
    meta["passes_clean1"] = axes[axes.version == "clean1"].set_index("axis_id")["passes"]
    out = meta.join(w).reset_index()
    out["ok"] = ""
    cols = ["axis_id", "left", "right", "negated_pole", "stage", "passes_clean3", "passes_clean1", "ok", "base_rate",
            "neg_top50_raw", "neg_top50_clean1", "neg_top50_clean3", "words_negated_raw", "words_negated_clean3",
            "words_negated_clean1", "words_other_raw", "words_other_clean3", "antonym_axis", "r_antonym_raw",
            "r_antonym_clean3"]
    return out[[c for c in cols if c in out.columns]].sort_values(["passes_clean3", "neg_top50_clean3"],
                                                                   ascending=[False, True])


# ----------------------------------------------------------------------------------- run ----
def export(cfg, W, vocab, get, cand, prefixes, out):
    """Part B's input: every negation axis's word scores (vocabulary x axes x versions raw,
    clean1, clean3), as S5 scores words (cosine of the unit word vector with the unit axis)."""
    d = np.load(out / "directions.npz")
    B1, B3 = d["n"][None, :], basis(d["n"], d["pcs"])
    neg = cand[cand["negation"].astype(str).str.lower().isin(["true", "1"])]
    ids, lefts, rights, S = [], [], [], []
    for _, r in neg.iterrows():
        if negated_side(r["left"], r["right"], prefixes) == 0:
            continue
        a = axis_vector(get, r["left"], r["right"])
        S.append(np.stack([W @ a, W @ clean(a, B1), W @ clean(a, B3)], axis=1))
        ids.append(r["axis_id"])
        lefts.append(r["left"])
        rights.append(r["right"])
    path = out / "negation_axes.npz"
    np.savez(path, axis_id=np.array(ids), left=np.array(lefts), right=np.array(rights),
             versions=np.array(VERSIONS), vocabulary=np.array(vocab),
             word_scores=np.stack(S, axis=1).astype(np.float32))        # vocabulary x axes x versions
    return path


def run(cfg, do_export=False):
    from common.config import log
    from steps.s5_microframe.embed import VectorStore
    a = cfg.get("axis_preparation") or {}
    prefixes = list(a.get("negation_prefixes", PREFIXES))
    embed = cfg.step_dir("embed", dataset="news")
    vocab = (embed / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    store = VectorStore(cfg, dataset="news")
    W = store.get(vocab).astype(np.float64)

    def get(words):
        missing = [w for w in words if w not in store.index]
        if missing:
            raise KeyError(missing)
        return store.get(words).astype(np.float64)

    out = cfg.tool_dir("axis_preparation") / "negation"
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(cfg.tool_dir("axis_preparation") / "candidates.csv", dtype=str, encoding="utf-8-sig").fillna("")
    pairs, dirs, axes, info = check(vocab, W, get, cand, prefixes)
    pairs.round(4).to_csv(out / "pairs.csv", index=False, encoding="utf-8-sig")
    np.savez(out / "directions.npz", **dirs)
    axes.round(4).to_csv(out / "axes.csv", index=False, encoding="utf-8-sig")
    rev = out / "negation_review.csv"
    sheet = review_sheet(axes).round(4)
    if rev.exists():                                    # keep hand marks (ok, version)
        old = pd.read_csv(rev, dtype=str, encoding="utf-8-sig").fillna("")
        for col in ("ok", "version"):
            if col in old:
                sheet[col] = sheet["axis_id"].map(dict(zip(old["axis_id"], old[col]))).fillna("")
    sheet.to_csv(rev, index=False, encoding="utf-8-sig")
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("Negation pairs: %d (%s); check half: mean cos to n %.3f, %.0f%% above 0.5; top 3 directions take "
             "%s of the differences", info["pairs"], info["pairs_by_prefix"], info["check_half_cos_to_n"]["mean"],
             100 * info["check_half_cos_to_n"]["share_above_0.5"], ", ".join(f"{e:.1%}" for e in info["energy_top_pcs"]))
    log.info("Base rate of negated words: %.1f%%; negation axes %d; pass with clean1 %d, clean3 %d",
             100 * info["base_rate"], info["negation_axes"], info["pass_clean1"], info["pass_clean3"])
    for _, r in sheet.head(60).iterrows():
        log.info("%-24s top-50 negated %4.0f%% -> %4.0f%% (clean3) %s | %s", r["axis_id"],
                 100 * float(r["neg_top50_raw"]), 100 * float(r["neg_top50_clean3"]),
                 "pass" if str(r["passes_clean3"]) == "True" else "    ", r["words_negated_clean3"])
    if do_export:
        log.info("Part B input: %s", export(cfg, W, vocab, get, cand, prefixes, out))
    log.info("Saved to %s", out)
    return info


def main(argv=None):
    from common.config import load_config, setup_logging
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(root / "config.yaml"))
    p.add_argument("--export", action="store_true", help="also write negation_axes.npz (part B's input)")
    a = p.parse_args(argv)
    setup_logging()
    run(load_config(a.config, dataset="news"), do_export=a.export)
    return 0


if __name__ == "__main__":
    sys.exit(main())
