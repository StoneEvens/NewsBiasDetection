"""Plan E, stage 4b: reading words in context, beside stage 3 (and stage 4a's heads).

    python -m steps.s6_frame_model.experiments.token_attention --config config.prototype.yaml
    (a quick check first: add --folds 1 --seeds 1 --no-transfer)

Two parts, each starting at "no effect" (so every arm starts at stage 3's start exactly):

  modifiers  the words of S5's stopword list (336: 不, 但, 雖然, 卻, 被, 表示, 指出 ...) stay in
             the sentence. Each has a learned strength m_w; a shared distance profile r_o (offsets
             -4..+4) and a shared axis profile u = sigmoid(v) (0..1 per axis: which axes modifiers
             act on). A content word's lean around the axis baseline mu is multiplied per axis:
                 x~_t = mu + (x_t - mu) * (1 + F_t * u),   F_t = sum_s m_{w_s} r_{t-s}
             A negative total flips the lean.
  mixing     each content word takes in part of its content-word neighbours (window 4 kept tokens
             each side, inside the unit): a_ts = softmax(q_t . k_s / sqrt(d) + pos_{t-s}),
             q = A_q z_t, k = A_k z_s (z: the word's standardized axis scores, d = 32);
                 x'_t = x~_t + gamma * (sum_s a_ts x~_s - x~_t)       (convex: stays a word score)
             In the unit mean this is a reweighting: word s counts 1 - gamma + gamma * (attention
             it receives), so mixing learns which words count more in their context.

The unit's bias is the mean of x' over its content words; from there stage 3's model (standardize,
frame weights, attention over units) or stage 4a's (several heads).

Arms (N = 20 units, stage 3's folds, seeds and held-out 20%). Revised 7 Dec: the base is frozen and
only the new parts learn, so each arm is "this base reading wording" against the same base:
  s3_mod, s3_mix, s3_modmix   on stage 3's trained model (same split): compared with "learned"
  s1_mod, s1_mix, s1_modmix   on stage 1's soft attention (the closed form): compared with "start"
  h2_modmix                   on stage 4a's trained 2-head model: compared with "heads2"
and from stage 3's script on the same split: today, stage 1, learned, start, heads2.

Training: Adam in mini-batches of articles (the token tensors do not fit at once), step 0.01 for
the modifier strengths, profiles, mixing strength and position biases, 0.001 for the mixing query
and key; early stopping on the held-out loss every epoch (patience 6, up to 30 epochs); decay
lam_new on |m|^2, gamma^2, |A_q|^2, |A_k|^2, chosen on the held-out 20% from a small grid.

Output (output/news/s6/experiments/token_attention/): results.csv, summary.csv, summary_seeds.csv,
paired.csv, training.csv, modifiers.csv (every modifier word's strength over runs, with its
frequency), profiles.csv (distance profile, mixing position bias, gamma, per run),
axis_profile.csv (u per axis, mean over runs), word_explain.csv (word by word, for the top units of
sample articles), transfer.csv, scores.npz.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from common.config import load_config, log, setup_logging
from steps.s6_frame_model.experiments import learned_attention as LA
from steps.s6_frame_model.experiments.attention import evaluate_unit, make_folds, prepare

WINDOW = 4
DK = 32
LAM_NEW = [0.01, 0.1]
LR_NEW = {"m": 0.01, "r": 0.01, "v": 0.01, "gamma": 0.01, "pos": 0.01, "Aq": 0.001, "Ak": 0.001}
BATCH_ARTICLES = 128
MAX_EPOCHS = 30
PATIENCE = 6
# Revised 7 Dec: the base model is frozen and only the new parts train (the first run trained
# everything together: stage 3's weights overfit after 3 epochs and stopped training before the
# new parts moved). base: s3 = stage 3's trained model on the same split, s1 = stage 1's soft
# attention (the closed form, rescaled), h2 = stage 4a's trained 2-head model.
ARMS = {"s3_mod": dict(base="s3", mod=True, mix=False, heads=1),
        "s3_mix": dict(base="s3", mod=False, mix=True, heads=1),
        "s3_modmix": dict(base="s3", mod=True, mix=True, heads=1),
        "s1_mod": dict(base="s1", mod=True, mix=False, heads=1),
        "s1_mix": dict(base="s1", mod=False, mix=True, heads=1),
        "s1_modmix": dict(base="s1", mod=True, mix=True, heads=1),
        "h2_modmix": dict(base="h2", mod=True, mix=True, heads=2)}
BASE_REF = {"s3": "learned", "s1": "start", "h2": "heads2"}


# ----------------------------------------------------------------------------- tokens ----
def read_modifiers(cfg, tokens_list=None, vocab=None):
    """The words of S5's stopword files (vocabulary.stopword_files), lower-cased, plus the Chinese
    words S5 dropped as too common (in at least vocabulary.max_article_share of the articles and
    not in the vocabulary: 不 and 有 on the prototype). Sorted."""
    import re
    from collections import Counter
    from pathlib import Path
    v = cfg.get("vocabulary") or {}
    words = set()
    for f in v.get("stopword_files", []):
        for line in Path(cfg.path(f)).read_text(encoding="utf-8").splitlines():
            w = line.strip().lower()
            if w and not w.startswith("#"):
                words.add(w)
    if tokens_list is not None and vocab is not None:
        share = float(v.get("max_article_share", 0.5))
        df = Counter()
        for toks in tokens_list:
            df.update(set(toks))
        han = re.compile(r"[\u4e00-\u9fff]")
        words |= {w.lower() for w, c in df.items()
                  if c >= share * len(tokens_list) and w not in vocab and han.search(w)}
    return sorted(words)


def build_tokens(tokens_list, unit_art, ranges, vocab, modifiers):
    """Flat token arrays over every unit (units in order, tokens in reading order): kind (0
    content word with axis scores, 1 modifier), id (vocabulary or modifier index) and unit. Other
    tokens (numbers, Latin words, rare words) are left out. Returns a dict of numpy arrays plus
    unit_start (first token of every unit) and unit_end."""
    mod_index = {w: i for i, w in enumerate(modifiers)}
    kind, ids, unit = [], [], []
    starts, ends = np.zeros(len(unit_art), dtype=np.int64), np.zeros(len(unit_art), dtype=np.int64)
    n = 0
    for u, (a, (st, en)) in enumerate(zip(unit_art, ranges)):
        starts[u] = n
        for t in tokens_list[a][st:en]:
            if t in vocab:
                kind.append(0)
                ids.append(vocab[t])
            else:
                j = mod_index.get(t.lower())
                if j is None:
                    continue
                kind.append(1)
                ids.append(j)
            unit.append(u)
            n += 1
        ends[u] = n
    return {"kind": np.array(kind, dtype=np.int8), "id": np.array(ids, dtype=np.int64),
            "unit": np.array(unit, dtype=np.int64), "unit_start": starts, "unit_end": ends}


class TokenBatch:
    """The tokens of a set of articles on the device; units renumbered 0..n_units-1 and articles
    0..n-1 (in the order given)."""

    def __init__(self, T, unit_art, articles, Y, dev):
        torch = LA._torch()
        articles = np.asarray(articles)
        units = np.flatnonzero(np.isin(unit_art, articles))
        pos = {a: i for i, a in enumerate(articles)}
        self.unit_global = units
        self.unit_art_np = np.array([pos[a] for a in unit_art[units]], dtype=np.int64)
        tok = np.concatenate([np.arange(T["unit_start"][u], T["unit_end"][u]) for u in units]) if len(units) else \
            np.array([], dtype=np.int64)
        remap = np.full(len(unit_art), -1, dtype=np.int64)
        remap[units] = np.arange(len(units))
        self.tok_global = tok
        self.kind = torch.from_numpy(T["kind"][tok].astype(np.int64)).to(dev)
        self.id = torch.from_numpy(T["id"][tok]).to(dev)
        self.unit = torch.from_numpy(remap[T["unit"][tok]]).to(dev)
        self.unit_art = torch.from_numpy(self.unit_art_np).to(dev)
        self.n_units, self.n = len(units), len(articles)
        self.Y = torch.from_numpy(np.asarray(Y, dtype=np.float32)).to(dev)


def batches(T, unit_art, articles, Y_all, dev, size, rng=None):
    articles = np.asarray(articles)
    if rng is not None:
        articles = rng.permutation(articles)
    for i in range(0, len(articles), size):
        a = np.sort(articles[i:i + size])
        yield TokenBatch(T, unit_art, a, Y_all[a], dev)


# ------------------------------------------------------------------------------ model ----
def _shift(x, o, fill=0):
    """x shifted so that row t holds row t+o (fill outside)."""
    torch = LA._torch()
    out = torch.full_like(x, fill)
    if o > 0:
        out[:-o] = x[o:]
    elif o < 0:
        out[-o:] = x[:o]
    else:
        out = x.clone()
    return out


def unit_bias(P, b, Sx, mu, sd, cfg, details=False):
    """Unit bias (units x axes) after modifiers and mixing; cfg: dict(mod, mix).

    Mixing is computed through its effect on the unit mean: with x'_t = x~_t + gamma (sum_s a_ts
    x~_s - x~_t), the mean of x' over the unit is the mean of x~_s weighted by
    w_s = 1 - gamma [s mixes] + gamma c_s, c_s = sum_t a_ts the attention word s receives. Same
    result, without building the mixed vectors (memory)."""
    torch = LA._torch()
    content = b.kind == 0
    X = torch.zeros((len(b.kind), Sx.shape[1]), dtype=Sx.dtype, device=Sx.device)
    X[content] = Sx[b.id[content]]
    offs = _offs()
    F = None
    if cfg["mod"]:
        mval = torch.where(b.kind == 1, P["m"][b.id.clamp(max=P["m"].shape[0] - 1)], torch.zeros_like(P["m"][:1]))
        F = torch.zeros(len(b.kind), dtype=X.dtype, device=X.device)
        for i, o in enumerate(offs):
            same = _shift(b.unit, o, -1) == b.unit
            F = F + torch.where(same, _shift(mval, o), torch.zeros_like(F)) * P["r"][i]
        u = torch.sigmoid(P["v"])
        X = torch.where(content[:, None], mu + (X - mu) * (1 + F[:, None] * u[None, :]), X)
    w = content.to(X.dtype)
    A = valid = None
    if cfg["mix"]:
        Z = (X - mu) / sd
        q, k = Z @ P["Aq"].T, Z @ P["Ak"].T
        scores, valid = [], []
        for i, o in enumerate(offs):
            ok = (_shift(b.unit, o, -1) == b.unit) & content & (_shift(b.kind, o, 1) == 0)
            sc = (q * _shift(k, o)).sum(1) / DK ** 0.5 + P["pos"][i]
            scores.append(torch.where(ok, sc, torch.full_like(sc, -1e9)))
            valid.append(ok)
        valid = torch.stack(valid, 1)
        anyv = valid.any(1)
        A = torch.softmax(torch.stack(scores, 1), 1) * valid           # tokens x offsets
        c = torch.zeros_like(w)
        for i, o in enumerate(offs):
            c = c + _shift(A[:, i], -o)                                  # attention token t+o receives from t
        w = w * (1 - P["gamma"] * anyv.to(X.dtype) + P["gamma"] * c)
    cnt = torch.zeros(b.n_units, dtype=X.dtype, device=X.device).index_add(0, b.unit, content.to(X.dtype))
    tot = torch.zeros((b.n_units, X.shape[1]), dtype=X.dtype, device=X.device).index_add(0, b.unit, w[:, None] * X)
    out = tot / cnt.clamp(min=1)[:, None]
    if details:
        return out, {"F": F, "w": w, "A": A, "valid": valid}
    return out


def logits(P, b, Sx, mu, sd, mu_a, sd_a, cfg):
    """Article logits (articles x frames) and the unit attention."""
    Zu = (unit_bias(P, b, Sx, mu, sd, cfg) - mu_a) / sd_a
    if cfg["heads"] == 1:
        return LA.article_logits(Zu, b.unit_art, b.n, P["W"], P["b"], P["Q"])
    return LA.article_logits_mh(Zu, b.unit_art, b.n, P["W"], P["b"], P["Q"], P["beta"])


def init_params(base, n_mod, p, cfg, seed, dev):
    """The frozen base (W, b, Q and, with several heads, beta) and the new parts at "no effect"."""
    torch = LA._torch()
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)   # noqa: E731
    P = {k: t(v) for k, v in base.items() if k in ("W", "b", "Q", "beta")}
    n_off = 2 * WINDOW
    if cfg["mod"]:
        P["m"] = torch.zeros(n_mod, device=dev)
        P["r"] = t([0.5 ** (abs(o) - 1) for o in range(-WINDOW, WINDOW + 1) if o != 0])
        P["v"] = torch.zeros(p, device=dev)
    if cfg["mix"]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        P["Aq"] = (0.01 * torch.randn(DK, p, generator=g)).to(dev)
        P["Ak"] = (0.01 * torch.randn(DK, p, generator=g)).to(dev)
        P["pos"] = torch.zeros(n_off, device=dev)
        P["gamma"] = torch.zeros((), device=dev)
    return P


def train(T, unit_art, fit, hold, Y, Sx, stats, base, ok, cfg, lam_new, n_mod, seed, dev):
    """Only the new parts learn; the base stays as given."""
    torch = LA._torch()
    from steps.s6_frame_model.frames import mean_auc
    mu, sd, mu_a, sd_a = stats
    P = init_params(base, n_mod, Sx.shape[1], cfg, seed, dev)
    new = [k for k in P if k in LR_NEW]
    for k in new:
        P[k].requires_grad_(True)
    opt = torch.optim.Adam([{"params": [P[k]], "lr": LR_NEW[k]} for k in new])
    okm = torch.from_numpy(ok.astype(np.float32)).to(dev)

    def bce(b, lg):
        l = torch.nn.functional.binary_cross_entropy_with_logits(lg, b.Y, reduction="none")
        return (l * okm).sum() / (b.n * okm.sum())

    def held(params):
        tot, n, S = 0.0, 0, []
        with torch.no_grad():
            for b in batches(T, unit_art, hold, Y, dev, BATCH_ARTICLES):
                lg = logits(params, b, Sx, mu, sd, mu_a, sd_a, cfg)[0]
                tot += float(bce(b, lg)) * b.n
                n += b.n
                S.append(lg.cpu().numpy())
        return tot / n, np.vstack(S)

    def reg():
        out = 0.0
        if cfg["mod"]:
            out = out + (P["m"] ** 2).sum()
        if cfg["mix"]:
            out = out + P["gamma"] ** 2 + (P["Aq"] ** 2).sum() + (P["Ak"] ** 2).sum()
        return lam_new * out

    snap = lambda: {k: v.detach().clone() for k, v in P.items()}   # noqa: E731
    best_loss, S_hold = held(P)
    start_loss, best, best_epoch, since, epoch = best_loss, snap(), 0, 0, 0
    rng = np.random.default_rng(seed)
    for epoch in range(1, MAX_EPOCHS + 1):
        for b in batches(T, unit_art, fit, Y, dev, BATCH_ARTICLES, rng):
            opt.zero_grad()
            loss = bce(b, logits(P, b, Sx, mu, sd, mu_a, sd_a, cfg)[0]) + reg()
            loss.backward()
            opt.step()
        hl, Sh = held(P)
        if hl < best_loss - 1e-5:
            best_loss, best, best_epoch, since, S_hold = hl, snap(), epoch, 0, Sh
        else:
            since += 1
            if since >= PATIENCE:
                break
    S_hold = S_hold.astype(np.float64)
    S_hold[:, ~ok] = np.nan
    rec = {"lam_new": lam_new, "epochs_run": epoch, "best_epoch": best_epoch, "hold_loss_start": start_loss,
           "hold_loss_best": best_loss, "hold_auc": mean_auc(Y[hold].astype(int), S_hold)}
    if "gamma" in best:
        rec["gamma"] = float(best["gamma"])
    return best, S_hold, rec


def predict(P, T, unit_art, arts, Y, Sx, stats, ok, cfg, dev, keep_attention=False):
    torch = LA._torch()
    mu, sd, mu_a, sd_a = stats
    S, A, units = [], [], []
    with torch.no_grad():
        for b in batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            lg, a = logits(P, b, Sx, mu, sd, mu_a, sd_a, cfg)
            S.append(lg.cpu().numpy())
            if keep_attention:
                A.append(a.cpu().numpy())
                units.append(b.unit_global)
    S = np.vstack(S).astype(np.float64)
    S[:, ~ok] = np.nan
    return S, (np.concatenate(A) if keep_attention else None), (np.concatenate(units) if keep_attention else None)


# -------------------------------------------------------------------------------- run ----
def setup_fold(D, s, train_idx, seed, unit_data):
    """The same 80/20 split, closed-form model and stage 1 start as learned_attention.run_learned."""
    from steps.s6_frame_model.frames import make_projection
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_idx)
    n_hold = max(1, int(round(0.2 * len(perm))))
    hold, fit = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])
    Y, Xa = D["Y"], D["Xa"]
    m = make_projection(s).fit(Xa[fit], Y[fit], s["min_articles"], D["groups"][fit])
    Zu_raw, unit_art, P = unit_data
    Su = LA.score_rows(m, Zu_raw)
    W0, b0, Q0, c, spread = LA.init_params(Su, P[fit], Y[fit], m.W, m.ok.copy(), True)
    return fit, hold, m, W0, b0, Q0


def run_token_arms(D, s, T, unit_art, train_idx, test_idx, seed, unit_data, Sx, n_mod, arms, ref, keep=False):
    """ref: learned_attention.run_learned's result on the same split (stage 3's and 4a's trained
    models are the frozen bases s3 and h2)."""
    from steps.s6_frame_model.frames import cutoffs, present
    torch = LA._torch()
    dev = LA.DEVICE
    fit, hold, m, W0, b0, Q0 = setup_fold(D, s, train_idx, seed, unit_data)
    ok = m.ok.copy()
    # word scores are raw (unit bias = their mean); mu, sd: the article model's, on the design's axes
    stats = tuple(torch.tensor(x, dtype=torch.float32, device=dev) for x in (m.mu, m.sd, m.mu, m.sd))
    Y = D["Y"]
    bases = {"s1": {"W": W0, "b": b0, "Q": Q0},
             "s3": ref["learned_min20"][2]["params"],
             "h2": ref["heads2_min20"][2]["params"] if "heads2_min20" in ref else None}
    out = {}
    for arm in arms:
        cfg = ARMS[arm]
        best = None
        recs = []
        for lam in LAM_NEW:
            P, S_hold, rec = train(T, unit_art, fit, hold, Y, Sx, stats, bases[cfg["base"]], ok, cfg, lam, n_mod,
                                   seed, dev)
            recs.append(rec)
            if best is None or rec["hold_auc"] > best[2]["hold_auc"]:
                best = (P, S_hold, rec)
        P, S_hold, rec = best
        cut = cutoffs(S_hold, Y[hold], s["threshold"], s["precision_target"], s["false_alarm"])
        S_te, A, units = predict(P, T, unit_art, test_idx, Y, Sx, stats, ok, cfg, dev, keep_attention=keep)
        out[arm] = (S_te, present(S_te, cut), {"params": {k: v.cpu().numpy() for k, v in P.items()},
                                               "lam": rec["lam_new"], "records": recs, "A": A, "units": units,
                                               "S_test": S_te, "stats": (m.mu, m.sd)})
    return out


def run(cfg, n_folds=None, seeds=(1, 2, 3), arms=tuple(ARMS), transfer=True, n_boot=200, explain_n=2):
    from steps.s6_frame_model.frames import FRAMES, evaluate, settings
    LA._torch()
    s = settings(cfg)
    t0 = time.time()
    D = prepare(cfg, s, "news")
    folds = make_folds(D, s)
    if n_folds:
        folds = folds[:n_folds]
    U = LA.build_units(D, [("min20", 20)])
    unit_data = U["min20"]
    unit_art = unit_data[1]
    modifiers = read_modifiers(cfg, D["tokens"], D["vocab"])
    T = build_tokens(D["tokens"], unit_art, D["ranges"]["min20"], D["vocab"], modifiers)
    n_content, n_mod_tok = int((T["kind"] == 0).sum()), int((T["kind"] == 1).sum())
    log.info("tokens: %d content words, %d modifiers (%d modifier words), %d units", n_content, n_mod_tok,
             len(modifiers), len(unit_art))
    torch = LA._torch()
    Sx = torch.tensor(np.asarray(D["S"][:, D["cols"]], dtype=np.float32), device=LA.DEVICE)
    out_dir = cfg.step_dir("frames", dataset="news") / "experiments" / "token_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    axis_names = np.array(D["axes"]["axis_id"])[D["cols"]]
    test_all = np.concatenate([f["test"] for f in folds])
    Y = D["Y"][test_all]
    K = Y.shape[1]

    res_arms = {}
    r = evaluate_unit(D, s, folds, None, None, None, ["article"])
    res_arms[("today", "article", 0)] = r["article"][1:3]
    r = evaluate_unit(D, s, folds, unit_data[0], unit_data[2], unit_art, ["soft"])
    res_arms[("stage1", "min20", 0)] = r["soft"][1:3]

    train_rows, mods, profs, axp, explain = [], [], [], [], []
    for seed in seeds:
        acc = {}
        for fi, f in enumerate(folds):
            t1 = time.time()
            keep = seed == seeds[0] and fi == 0
            heads = (2,) if any(ARMS[a]["base"] == "h2" for a in arms) else ()
            ref = LA.run_learned(D, s, f["train"], f["test"], s["seed"] + seed, U, heads=heads)
            res = {"learned": ref["learned_min20"], "start": ref["start_min20"]}
            if heads:
                res["heads2"] = ref["heads2_min20"]
            res.update(run_token_arms(D, s, T, unit_art, f["train"], f["test"], s["seed"] + seed, unit_data, Sx,
                                      len(modifiers), arms, ref, keep=keep))
            for arm, (S_te, P_te, info) in res.items():
                acc.setdefault(arm, ([], []))
                acc[arm][0].append(S_te)
                acc[arm][1].append(P_te)
                if arm in ARMS:
                    for rec in info["records"]:
                        train_rows.append({"seed": seed, "fold": fi + 1, "arm": arm,
                                           "chosen": rec["lam_new"] == info["lam"], **rec})
                    pr = info["params"]
                    if "m" in pr:
                        mods.append({"arm": arm, "m": pr["m"]})
                        profs.append({"arm": arm, "seed": seed, "fold": fi + 1, "kind": "modifier_distance",
                                      **{f"o{o:+d}": float(x) for o, x in zip(_offs(), pr["r"])}})
                        axp.append({"arm": arm, "u": 1 / (1 + np.exp(-pr["v"]))})
                    if "pos" in pr:
                        profs.append({"arm": arm, "seed": seed, "fold": fi + 1, "kind": "mixing_position",
                                      "gamma": float(pr["gamma"]), **{f"o{o:+d}": float(x) for o, x in zip(_offs(), pr["pos"])}})
                    if keep and ARMS[arm]["heads"] == 1:
                        explain += word_explain(D, T, unit_art, f["test"], info, arm, Sx, modifiers, explain_n)
            log.info("seed %d fold %d/%d (%.1f min): %s", seed, fi + 1, len(folds), (time.time() - t1) / 60,
                     ", ".join(f"{a} lam_new {i['lam']}" for a, (_, _, i) in res.items() if a in ARMS))
        for arm, (Ss, Ps) in acc.items():
            res_arms[(arm, "min20", seed)] = (np.vstack(Ss), np.vstack(Ps))

    rows, prs = [], []
    for (arm, unit, seed), (S_, P_) in res_arms.items():
        for k, rr in enumerate(evaluate(Y, S_, P_, np.random.default_rng(s["seed"]), n_boot)):
            rows.append({"arm": arm, "unit": unit, "seed": seed, "frame": FRAMES[k] if k < K else "ALL", **rr})
        a = rows[-1]
        log.info("%-10s seed %d: mean AUC %.4f [%.4f, %.4f], micro-F1 %.4f", arm, seed, a["auc"], a["auc_low"],
                 a["auc_high"], a["f1"])
        if arm in ARMS:
            b0_ = BASE_REF[ARMS[arm]["base"]]
            bases = ["today", b0_] + ([f"{arm[:2]}_mod", f"{arm[:2]}_mix"] if arm.endswith("modmix") and arm[:2] != "h2"
                                      else []) + (["s3_modmix"] if arm == "h2_modmix" and "s3_modmix" in ARMS else [])
            bases = [b_ for b_ in bases if b_ == "today" or any(k[0] == b_ for k in res_arms)]
        else:
            bases = {"heads2": ["learned"], "learned": ["start"]}.get(arm, [])
        for base in bases:
            key = (base, "article", 0) if base == "today" else (base, "min20", seed)
            Sb, Pb = res_arms[key]
            prs.append({"arm": arm, "seed": seed, "against": base,
                        **LA.paired(Y, S_, P_, Sb, Pb, np.random.default_rng(s["seed"]), n_boot)})
    res_df = pd.DataFrame(rows)
    res_df.round(4).to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
    allr = res_df[res_df["frame"] == "ALL"]
    allr.round(4).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    mean = allr.groupby("arm", as_index=False)[["auc", "f1", "precision", "recall"]].agg(["mean", "min", "max"])
    mean.columns = ["_".join(c).strip("_") for c in mean.columns.to_flat_index()]
    mean.round(4).to_csv(out_dir / "summary_seeds.csv", index=False, encoding="utf-8-sig")
    pr = pd.DataFrame(prs)
    pr.round(4).to_csv(out_dir / "paired.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(train_rows).round(5).to_csv(out_dir / "training.csv", index=False, encoding="utf-8-sig")
    modifier_reports(mods, axp, profs, modifiers, T, axis_names, out_dir)
    pd.DataFrame(explain).to_csv(out_dir / "word_explain.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out_dir / "scores.npz", Y=Y, **{f"{a}__{u}__{sd}__S": v[0] for (a, u, sd), v in res_arms.items()},
                        **{f"{a}__{u}__{sd}__P": v[1] for (a, u, sd), v in res_arms.items()})
    for _, p in pr.iterrows():
        log.info("paired %-10s seed %d vs %-8s AUC %+.4f [%+.4f, %+.4f], F1 %+.4f [%+.4f, %+.4f]", p["arm"], p["seed"],
                 p["against"], p["d_auc"], p["d_auc_low"], p["d_auc_high"], p["d_f1"], p["d_f1_low"], p["d_f1_high"])
    if transfer:
        transfer_to_cook(cfg, s, D, U, T, unit_art, modifiers, Sx, seeds[0], arms, out_dir)
    log.info("all done in %.1f min; results in %s", (time.time() - t0) / 60, out_dir)
    return res_df


def _offs():
    return [o for o in range(-WINDOW, WINDOW + 1) if o != 0]


def modifier_reports(mods, axp, profs, modifiers, T, axis_names, out_dir):
    freq = np.bincount(T["id"][T["kind"] == 1], minlength=len(modifiers))
    rows = []
    for arm in sorted({r["arm"] for r in mods}):
        M = np.array([r["m"] for r in mods if r["arm"] == arm])
        for j, w in enumerate(modifiers):
            rows.append({"arm": arm, "word": w, "tokens": int(freq[j]), "m_mean": M[:, j].mean(), "m_sd": M[:, j].std(),
                         "m_min": M[:, j].min(), "m_max": M[:, j].max(), "runs": len(M)})
    md = pd.DataFrame(rows)
    if len(md):
        md = md.sort_values(["arm", "m_mean"])
        md.round(4).to_csv(out_dir / "modifiers.csv", index=False, encoding="utf-8-sig")
        for arm, g in md.groupby("arm"):
            g = g[g["tokens"] >= 1000]
            log.info("%s: strongest negative modifiers %s; strongest positive %s", arm,
                     ", ".join(f"{w} {v:+.2f}" for w, v in zip(g["word"][:6], g["m_mean"][:6])),
                     ", ".join(f"{w} {v:+.2f}" for w, v in zip(g["word"][::-1][:6], g["m_mean"][::-1][:6])))
    pd.DataFrame(profs).round(4).to_csv(out_dir / "profiles.csv", index=False, encoding="utf-8-sig")
    ax = []
    for arm in sorted({r["arm"] for r in axp}):
        Uu = np.array([r["u"] for r in axp if r["arm"] == arm])
        for j, a in enumerate(axis_names):
            ax.append({"arm": arm, "axis": a, "u_mean": Uu[:, j].mean(), "u_sd": Uu[:, j].std()})
    if ax:
        pd.DataFrame(ax).sort_values(["arm", "u_mean"], ascending=[True, False]).round(4).to_csv(
            out_dir / "axis_profile.csv", index=False, encoding="utf-8-sig")


def word_explain(D, T, unit_art, test, info, arm, Sx, modifiers, n_articles, max_words=60):
    """For each frame, the top unit (most attention) of the n_articles test articles the arm
    scores highest among those labelled with the frame, word by word: the modifier factor F
    (modifiers; the lean is multiplied by 1 + F on the axes modifiers act on), the word's weight in
    the unit mean after mixing (1 = unchanged) and the neighbour it draws most from."""
    from steps.s6_frame_model.frames import FRAMES
    torch = LA._torch()
    A_u, units, S_te = info["A"], info["units"], info["S_test"]
    if A_u is None:
        return []
    dev = Sx.device
    P = {k: torch.as_tensor(v, device=dev) for k, v in info["params"].items()}
    mu, sd = (torch.tensor(x, dtype=torch.float32, device=dev) for x in info["stats"])
    cfg = ARMS[arm]
    test = np.asarray(test)
    vocab_inv = {i: w for w, i in D["vocab"].items()}
    out = []
    for k, f in enumerate(FRAMES):
        order = np.argsort(-np.nan_to_num(S_te[:, k], nan=-np.inf))
        for j in [j for j in order if D["Y"][test[j], k] == 1][:n_articles]:
            a = test[j]
            sel = np.flatnonzero(unit_art[units] == a)
            if not len(sel):
                continue
            u = units[sel[int(np.argmax(A_u[sel, k]))]]
            b = TokenBatch(T, unit_art, np.array([a]), D["Y"][[a]], dev)
            with torch.no_grad():
                _, det = unit_bias(P, b, Sx, mu, sd, cfg, details=True)
            loc = np.flatnonzero(b.unit_global == u)[0]
            tok_mask = (b.unit.cpu().numpy() == loc)
            idx = np.flatnonzero(tok_mask)[:max_words]
            kind, ids = b.kind.cpu().numpy()[idx], b.id.cpu().numpy()[idx]
            words = [vocab_inv[i] if kd == 0 else modifiers[i] for kd, i in zip(kind, ids)]
            F = det["F"].cpu().numpy()[idx] if det["F"] is not None else np.zeros(len(idx))
            W = det["w"].cpu().numpy()[idx]
            A = det["A"].cpu().numpy()[idx] if det["A"] is not None else None
            parts = []
            for t, wd in enumerate(words):
                if kind[t] == 1:
                    parts.append(f"<{wd}>")
                    continue
                tag = []
                if abs(F[t]) > 0.05:
                    tag.append(f"F{F[t]:+.2f}")
                if A is not None and abs(W[t] - 1) > 0.05:
                    tag.append(f"w{W[t]:.2f}")
                if A is not None and A[t].max() > 0:
                    o = _offs()[int(np.argmax(A[t]))]
                    if 0 <= t + o < len(words) and A[t].max() > 0.4:
                        tag.append(f"<-{words[t + o]}")
                parts.append(wd + (f"[{' '.join(tag)}]" if tag else ""))
            out.append({"arm": arm, "frame": f, "article_id": D["ids"][a], "attention": round(float(A_u[sel, k].max()), 3),
                        "words": " ".join(parts)})
    return out


def transfer_to_cook(cfg, s, D, U, T, unit_art, modifiers, Sx, seed, arms, out_dir):
    """Trained on all news, tested on Cook's 274 articles (as stage 3's transfer)."""
    from steps.s6_frame_model.frames import FRAMES, coder_comparison, evaluate
    C = prepare(cfg, s, "cook", design="B")
    Uc = LA.build_units(C, [("min20", 20)])
    n_news = len(D["Y"])
    Zn, an, _ = U["min20"]
    Zc, ac, _ = Uc["min20"]
    art = np.concatenate([an, ac + n_news])
    J = {"Xa": np.vstack([D["Xa"], C["Xa"]]), "Y": np.vstack([D["Y"], C["Y"]]),
         "groups": np.vstack([D["groups"], np.zeros((len(C["Y"]), D["groups"].shape[1]))])}
    Jd = (np.vstack([Zn, Zc]), art, LA.padded(art, n_news + len(C["Y"])))
    Tc = build_tokens(C["tokens"], ac, C["ranges"]["min20"], D["vocab"], modifiers)
    TJ = {"kind": np.concatenate([T["kind"], Tc["kind"]]), "id": np.concatenate([T["id"], Tc["id"]]),
          "unit": np.concatenate([T["unit"], Tc["unit"] + len(an)]),
          "unit_start": np.concatenate([T["unit_start"], Tc["unit_start"] + len(T["kind"])]),
          "unit_end": np.concatenate([T["unit_end"], Tc["unit_end"] + len(T["kind"])])}
    test = np.arange(n_news, n_news + len(C["Y"]))
    heads = (2,) if any(ARMS[a]["base"] == "h2" for a in arms) else ()
    ref = LA.run_learned(J, s, np.arange(n_news), test, s["seed"] + seed, {"min20": Jd}, heads=heads)
    res = run_token_arms(J, s, TJ, art, np.arange(n_news), test, s["seed"] + seed, Jd, Sx, len(modifiers), arms, ref)
    res["learned"], res["start"] = ref["learned_min20"], ref["start_min20"]
    rows = []
    for arm, (S_, P_, _) in res.items():
        r = evaluate(C["Y"], S_, P_, np.random.default_rng(s["seed"]), 0)[-1]
        cc = coder_comparison(C["Y"], P_, C["c1"], C["c2"], FRAMES)[-1]
        rows.append({"arm": arm, "auc": r["auc"], "f1_final": r["f1"], "f1_coder1": cc["f1_coder1"],
                     "f1_coder2": cc["f1_coder2"], "coder1_vs_coder2": cc["coder1_vs_coder2"]})
        log.info("transfer %-10s AUC %.3f, F1 final %.3f, coders %.3f / %.3f", arm, r["auc"], r["f1"],
                 cc["f1_coder1"], cc["f1_coder2"])
    pd.DataFrame(rows).round(4).to_csv(out_dir / "transfer.csv", index=False, encoding="utf-8-sig")


def main(argv=None):
    global LAM_NEW, BATCH_ARTICLES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--no-transfer", action="store_true")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--lam-new", type=float, nargs="+", default=None, help=f"decay grid for the new parts ({LAM_NEW})")
    p.add_argument("--batch-articles", type=int, default=None, help=f"articles per batch ({BATCH_ARTICLES}); lower "
                   "it if the GPU runs out of memory")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    setup_logging()
    LA.set_device(a.device)
    LAM_NEW = a.lam_new or LAM_NEW
    BATCH_ARTICLES = a.batch_articles or BATCH_ARTICLES
    run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(a.arms),
        transfer=not a.no_transfer, n_boot=a.bootstrap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
