"""Plan E, stage 3: learn the frame weights and the attention together (attention-based MIL).

    python -m steps.s6_frame_model.experiments.learned_attention --config config.prototype.yaml
    (a quick check first: add --folds 1 --seeds 1 --no-curve --no-transfer)

Needs PyTorch; an experiment dependency, not in the pipeline's requirements. --device cuda trains
on the GPU (needs a CUDA build of torch); --device auto (default) uses the GPU when torch sees one.

Model, for frame f, article a and its units i (stage 1's units; axes standardized with the
closed-form model's mean and spread):

    unit score     s_if = w_f . z_i + b_f
    attention      a_if = softmax over the article's units of (q_f . z_i)
    article logit  sum_i a_if s_if;   loss: binary cross-entropy, mean over articles and frames
                   + lam * (|W - W0|^2 + |Q - Q0|^2) / frames

Start (step 0 is stage 1's soft attention): w0_f = alpha_f * today's weights and b_f from a
one-variable logistic fit of the stage 1 soft score; q0_f = (c_f / spread_f) * today's weights,
c_f the stage 1 sharpness (best AUC on the fit articles). The no-attention arm is the same
with each article as its only unit (logistic regression on the article's bias, from today's
weights).

Design B on news, S6's outer folds. Inside each training fold, a random 20% (the seed) is held
out: early stopping (held-out loss), lam (held-out mean AUC) and the share cut-offs come from it;
the model is trained on the other 80%. Seeds change the held-out 20%.

Arms: today (closed form, article), stage1 (soft, N), noatt (learned, article), learned (N).

Output (output/news/s6/experiments/learned_attention/): results.csv (arm, unit, seed, frame,
AUC, F1 ...), summary.csv (ALL rows and the seed means), paired.csv (paired bootstrap of every
arm against today and against stage 1), training.csv (lam, epochs, losses per fold), curve.csv,
transfer.csv (news -> cook, final labels and each coder), explain.csv, query_axes.csv,
scores.npz (test scores of every arm).
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from common.config import load_config, log, setup_logging
from steps.s6_frame_model.experiments.attention import (SOFT_C, _best_c, evaluate_unit,
                                                        make_folds, padded, pool, prepare, score_rows,
                                                        unit_bias, unit_counts)

LAMBDAS = [0.001, 0.01, 0.1, 0.3, 1.0]     # extended 6 Dec: 0.1 won at the edge of {0.001, 0.01, 0.1}
DEVICE = "cpu"          # set by --device (cpu, cuda or auto)
UNITS = [("min15", 15), ("min20", 20)]


# ------------------------------------------------------------------------------ model ----
def _torch():
    try:
        import torch
    except ImportError as e:            # pragma: no cover
        raise RuntimeError("stage 3 needs PyTorch: pip install torch") from e
    return torch


def set_device(name="auto"):
    """cpu, cuda (cuda:0 ...) or auto (cuda when PyTorch sees a GPU). Returns the device used."""
    global DEVICE
    torch = _torch()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda, but PyTorch sees no GPU (a CPU-only build of torch, or no CUDA driver)")
    DEVICE = name
    if name.startswith("cuda"):
        log.info("training on %s (%s)", name, torch.cuda.get_device_name(torch.device(name)))
    else:
        log.info("training on the CPU")
    return name


def article_logits(Z, art, n_art, W, b, Q=None):
    """Z: units x axes; art: article (0..n_art-1) of every unit. Q None: no attention (one unit
    per article: the logit is the unit's score). Returns (logits articles x frames, attention)."""
    torch = _torch()
    S = Z @ W.T + b                                         # units x frames
    if Q is None:
        out = torch.zeros(n_art, W.shape[0], dtype=S.dtype, device=S.device).index_add(0, art, S)
        return out, None
    L = Z @ Q.T
    idx = art[:, None].expand_as(L)
    mx = torch.full((n_art, L.shape[1]), -torch.inf, dtype=L.dtype, device=L.device).scatter_reduce(0, idx, L, "amax")
    e = torch.exp(L - mx[art])
    den = torch.zeros(n_art, L.shape[1], dtype=L.dtype, device=L.device).index_add(0, art, e)
    A = e / den[art]
    return torch.zeros(n_art, W.shape[0], dtype=S.dtype, device=S.device).index_add(0, art, A * S), A


class Batch:
    """Units of a set of articles as tensors (articles renumbered 0..n-1 in the order given)."""

    def __init__(self, Zu, unit_art, articles, Y=None):
        torch = _torch()
        articles = np.asarray(articles)
        pos = np.full(max(int(unit_art.max()) if len(unit_art) else 0, int(articles.max())) + 1, -1)
        pos[articles] = np.arange(len(articles))
        sel = np.flatnonzero(pos[unit_art] >= 0)
        self.units = sel
        self.Z = torch.from_numpy(np.ascontiguousarray(Zu[sel], dtype=np.float32)).to(DEVICE)
        self.art = torch.from_numpy(pos[unit_art[sel]].astype(np.int64)).to(DEVICE)
        self.art_np = pos[unit_art[sel]].astype(np.int64)
        self.n = len(articles)
        self.Y = None if Y is None else torch.from_numpy(np.asarray(Y, dtype=np.float32)).to(DEVICE)


def init_params(Su_fit, P_fit, Y_fit, W_today, ok, use_attention, S_art_fit=None):
    """Stage 1 start. Su_fit: today's unit scores of the fit articles (units x frames, as
    w.z), P_fit: their padded unit indices. Returns W0 (frames x axes), b0, Q0 (or None), c, spread."""
    from sklearn.linear_model import LogisticRegression
    K = W_today.shape[0]
    if use_attention:
        spread = np.nanstd(Su_fit, axis=0)
        spread[~(spread > 0)] = 1.0
        oof = {c: pool(Su_fit, P_fit, "soft", np.full(K, c), spread) for c in SOFT_C}
        c = _best_c(oof, Y_fit, SOFT_C)
        S0 = pool(Su_fit, P_fit, "soft", c, spread)
    else:
        c, spread, S0 = None, None, S_art_fit
    alpha, b0 = np.ones(K), np.zeros(K)
    for k in range(K):
        if not ok[k] or np.isnan(S0[:, k]).any() or not 0 < Y_fit[:, k].sum() < len(Y_fit):
            continue
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(S0[:, [k]], Y_fit[:, k])
        alpha[k], b0[k] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    W = np.where(ok[:, None], W_today, 0.0)
    W0 = alpha[:, None] * W
    Q0 = (c / spread)[:, None] * W if use_attention else None
    return W0, b0, Q0, c, spread


def train(fit, hold, W0, b0, Q0, ok, lam, lr=0.003, max_epochs=300, patience=40, check_every=5):
    """Adam, full batch, early stopping on the held-out loss. Returns the best parameters and a
    record of the run."""
    torch = _torch()
    from steps.s6_frame_model.frames import mean_auc
    dev = fit.Z.device
    okm = torch.from_numpy(ok.astype(np.float32)).to(dev)
    W0t = torch.tensor(W0, dtype=torch.float32, device=dev)
    b0t = torch.tensor(b0, dtype=torch.float32, device=dev)
    Q0t = None if Q0 is None else torch.tensor(Q0, dtype=torch.float32, device=dev)
    W, b = W0t.clone().requires_grad_(True), b0t.clone().requires_grad_(True)
    Q = None if Q0t is None else Q0t.clone().requires_grad_(True)
    opt = torch.optim.Adam([p for p in (W, b, Q) if p is not None], lr=lr)
    K = W0.shape[0]

    def bce(batch, logit):
        l = torch.nn.functional.binary_cross_entropy_with_logits(logit, batch.Y, reduction="none")
        return (l * okm).sum() / (batch.n * okm.sum())

    def held():
        with torch.no_grad():
            lg, _ = article_logits(hold.Z, hold.art, hold.n, W, b, Q)
            return float(bce(hold, lg)), lg.cpu().numpy()

    best_loss, start_loss = held()[0], None
    start_loss = best_loss
    best = (W.detach().clone(), b.detach().clone(), None if Q is None else Q.detach().clone(), 0)
    since, epoch, fit_loss = 0, 0, np.nan
    for epoch in range(1, max_epochs + 1):
        opt.zero_grad()
        lg, _ = article_logits(fit.Z, fit.art, fit.n, W, b, Q)
        reg = ((W - W0t) ** 2).sum() + (0 if Q is None else ((Q - Q0t) ** 2).sum())
        loss = bce(fit, lg) + lam * reg / K
        loss.backward()
        opt.step()
        fit_loss = float(loss.detach())
        if epoch % check_every == 0:
            hl = held()[0]
            if hl < best_loss - 1e-5:
                best_loss, since = hl, 0
                best = (W.detach().clone(), b.detach().clone(), None if Q is None else Q.detach().clone(), epoch)
            else:
                since += check_every
                if since >= patience:
                    break
    W, b, Q, best_epoch = best
    with torch.no_grad():
        lg, _ = article_logits(hold.Z, hold.art, hold.n, W, b, Q)
    S_hold = lg.cpu().numpy().astype(np.float64)
    S_hold[:, ~ok] = np.nan
    rec = {"lam": lam, "epochs_run": epoch, "best_epoch": best_epoch, "hold_loss_start": start_loss,
           "hold_loss_best": best_loss, "fit_loss_last": fit_loss,
           "hold_auc": mean_auc(hold.Y.cpu().numpy().astype(int), S_hold)}
    return {"W": W.cpu().numpy(), "b": b.cpu().numpy(), "Q": None if Q is None else Q.cpu().numpy(),
            "S_hold": S_hold}, rec


def predict(params, batch, ok):
    torch = _torch()
    dev = batch.Z.device
    W, b = torch.from_numpy(params["W"]).to(dev), torch.from_numpy(params["b"]).to(dev)
    Q = None if params["Q"] is None else torch.from_numpy(params["Q"]).to(dev)
    with torch.no_grad():
        lg, A = article_logits(batch.Z, batch.art, batch.n, W, b, Q)
    S = lg.cpu().numpy().astype(np.float64)
    S[:, ~ok] = np.nan
    return S, (None if A is None else A.cpu().numpy())


# --------------------------------------------------------------------------- one fold ----
def run_learned(D, s, train_idx, test_idx, seed, units, fraction=1.0, lams=LAMBDAS, keep=False, scaled=False,
                heads=()):
    """Both learned arms on one outer fold (or train/test split). units: {name: (Zu, unit_art, P)}
    with Zu raw unit bias on the design's axes. Returns {arm: (S_test, Present_test, info)}."""
    from steps.s6_frame_model.frames import cutoffs, make_projection, present
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_idx)
    n_hold = max(1, int(round(0.2 * len(perm))))
    hold, fit = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])
    if fraction < 1.0:
        fit = np.sort(rng.choice(fit, max(10, int(round(fraction * len(fit)))), replace=False))
    Y, Xa = D["Y"], D["Xa"]
    m = make_projection(s).fit(Xa[fit], Y[fit], s["min_articles"], D["groups"][fit])
    ok = m.ok.copy()
    std = lambda X: ((np.asarray(X, dtype=np.float64) - m.mu) / m.sd).astype(np.float32)   # noqa: E731
    out = {}
    # no attention: each article its only unit
    Za = std(Xa)
    arts = np.arange(len(Y))
    W0, b0, _, _, _ = init_params(None, None, Y[fit], m.W, ok, False, m.score(Xa[fit]))
    bf, bh, bt = (Batch(Za, arts, idx, Y[idx]) for idx in (fit, hold, test_idx))
    out["noatt"] = _fit_arm(bf, bh, bt, W0, b0, None, ok, Y[hold], s, lams, cutoffs, present)
    out["noatt"][2]["model"] = m
    out["start_article"] = _start_arm(bh, bt, W0, b0, None, ok, Y[hold], s, cutoffs, present)
    if scaled:                          # stage 3b: fixed essences, one shared per-axis scaling
        E = np.where(ok[:, None], m.E, 0.0)
        alpha, tau = _ratio(W0, m.W), None
        pf, ph, pt = (_whitened(b_, m.precision) for b_ in (bf, bh, bt))
        out["scaled"] = _fit_scaled(pf, ph, pt, E, alpha, b0, None, ok, Y[hold], s, SCALED_LAMBDAS, cutoffs, present)
    for name, (Zu_raw, unit_art, P) in units.items():
        Zu = std(Zu_raw)
        Su = score_rows(m, Zu_raw)
        W0, b0, Q0, c, spread = init_params(Su, P[fit], Y[fit], m.W, ok, True)
        bf, bh, bt = (Batch(Zu, unit_art, idx, Y[idx]) for idx in (fit, hold, test_idx))
        res = _fit_arm(bf, bh, bt, W0, b0, Q0, ok, Y[hold], s, lams, cutoffs, present)
        res[2].update({"c": c, "spread": spread, "W_today": m.W, "batch_test": bt if keep else None, "model": m})
        out[f"learned_{name}"] = res
        out[f"start_{name}"] = _start_arm(bh, bt, W0, b0, Q0, ok, Y[hold], s, cutoffs, present)
        for H in heads:                 # stage 4a: H queries per frame
            r = _fit_mh(bf, bh, bt, W0, b0, head_starts(Q0, H, seed * 100 + H), ok, Y[hold], s, lams, cutoffs,
                        present)
            r[2]["batch_test"] = bt if keep else None
            out[f"heads{H}_{name}"] = r
        if scaled:
            E = np.where(ok[:, None], m.E, 0.0)
            alpha, tau = _ratio(W0, m.W), c / spread
            pf, ph, pt = (_whitened(b_, m.precision) for b_ in (bf, bh, bt))
            out[f"scaledatt_{name}"] = _fit_scaled(pf, ph, pt, E, alpha, b0, tau, ok, Y[hold], s, SCALED_LAMBDAS,
                                                   cutoffs, present)
    return out


def _start_arm(bh, bt, W0, b0, Q0, ok, Y_hold, s, cutoffs, present):
    """The starting point (stage 1 rescaled, or today's weights for no attention), trained on the
    same 80% and cut off on the same held-out 20% as the learned arm: what training adds."""
    p0 = {"W": W0.astype(np.float32), "b": b0.astype(np.float32), "Q": None if Q0 is None else Q0.astype(np.float32)}
    S_h, _ = predict(p0, bh, ok)
    cut = cutoffs(S_h, Y_hold, s["threshold"], s["precision_target"], s["false_alarm"])
    S_te, _ = predict(p0, bt, ok)
    return S_te, present(S_te, cut), {"lam": None, "records": []}


def _fit_arm(bf, bh, bt, W0, b0, Q0, ok, Y_hold, s, lams, cutoffs, present):
    best, recs = None, []
    for lam in lams:
        params, rec = train(bf, bh, W0, b0, Q0, ok, lam)
        recs.append(rec)
        if best is None or (rec["hold_auc"] > best[1]["hold_auc"]):
            best = (params, rec)
    params, rec = best
    cut = cutoffs(params["S_hold"], Y_hold, s["threshold"], s["precision_target"], s["false_alarm"])
    S_te, A = predict(params, bt, ok)
    return S_te, present(S_te, cut), {"params": params, "lam": rec["lam"], "records": recs, "A": A,
                                      "W0": W0, "Q0": Q0, "S_test": S_te}


# ------------------------------------------------------------ stage 3b: scaled essences ----
SCALED_LAMBDAS = [0.0001, 0.001, 0.01, 0.1, 1.0]
# Adam step sizes for the scaled model (6 Dec): the first run used stage 3's 0.003 and never left
# the start (each step moved all 1,000 log-scalings by 0.003 at once). Much smaller steps, a short
# warmup and more patience; the step size is chosen with lam on the held-out 20%.
SCALED_LRS = [1e-5, 3e-5, 1e-4, 3e-4]
SCALED_TRAINING = {"max_epochs": 2000, "patience": 200, "check_every": 10, "warmup": 50}


def _ratio(W0, W):
    """Per frame, the scale a with W0 = a * W (1 where a frame has no weights)."""
    den = (W * W).sum(1)
    return np.where(den > 0, (W0 * W).sum(1) / np.where(den > 0, den, 1.0), 1.0)


def _whitened(batch, precision):
    """A copy of the batch with every unit's z replaced by P z (P = the inverse covariance,
    symmetric): then (d * E_f) . (P z) = ((d * E_f) P) . z, the scaled model's frame score."""
    torch = _torch()
    out = Batch.__new__(Batch)
    out.__dict__.update(batch.__dict__)
    Pt = torch.tensor(precision, dtype=torch.float32, device=batch.Z.device)
    out.Z = torch.cat([batch.Z[i:i + 20000] @ Pt for i in range(0, batch.Z.shape[0], 20000)]) \
        if batch.Z.shape[0] else batch.Z
    return out


def scaled_weights(E, g, alpha, ga=None, tau=None):
    """Frame weights alpha_f * (exp(g) * E_f) and the query tau_f * (exp(ga) * E_f), in the
    whitened space (multiply by P to get them on z). Works on tensors and arrays."""
    exp = np.exp if isinstance(g, np.ndarray) else (lambda x: x.exp())
    W = alpha[:, None] * (exp(g)[None, :] * E)
    Q = None if ga is None else tau[:, None] * (exp(ga)[None, :] * E)
    return W, Q


def train_scaled(fit, hold, E, alpha0, b0, tau0, ok, lam, lr=1e-4, max_epochs=2000, patience=200, check_every=10,
                 warmup=50):
    """Like train(), for the scaled model: g (and ga, tau with attention) start at today's model
    (stage 1's with attention); decay lam * (|g|^2 + |ga|^2) pulls every axis back to 1. The step
    size rises linearly to lr over the first `warmup` steps."""
    torch = _torch()
    from steps.s6_frame_model.frames import mean_auc
    dev = fit.Z.device
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)   # noqa: E731
    okm, Et = t(ok.astype(np.float32)), t(E)
    p = Et.shape[1]
    params = {"g": torch.zeros(p, device=dev), "alpha": t(alpha0), "b": t(b0)}
    if tau0 is not None:
        params.update({"ga": torch.zeros(p, device=dev), "tau": t(tau0)})
    for v in params.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(params.values()), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / max(1, warmup)))

    def logits(batch, P_):
        W, Q = scaled_weights(Et, P_["g"], P_["alpha"], P_.get("ga"), P_.get("tau"))
        return article_logits(batch.Z, batch.art, batch.n, W, P_["b"], Q)

    def bce(batch, lg):
        l = torch.nn.functional.binary_cross_entropy_with_logits(lg, batch.Y, reduction="none")
        return (l * okm).sum() / (batch.n * okm.sum())

    def held():
        with torch.no_grad():
            return float(bce(hold, logits(hold, params)[0]))

    snap = lambda: {k: v.detach().clone() for k, v in params.items()}   # noqa: E731
    best_loss = start_loss = held()
    best, best_epoch, since, epoch, fit_loss = snap(), 0, 0, 0, np.nan
    for epoch in range(1, max_epochs + 1):
        opt.zero_grad()
        reg = (params["g"] ** 2).sum() + ((params["ga"] ** 2).sum() if "ga" in params else 0)
        loss = bce(fit, logits(fit, params)[0]) + lam * reg
        loss.backward()
        opt.step()
        sched.step()
        fit_loss = float(loss.detach())
        if epoch % check_every == 0:
            hl = held()
            if hl < best_loss - 1e-5:
                best_loss, best, best_epoch, since = hl, snap(), epoch, 0
            else:
                since += check_every
                if since >= patience:
                    break
    with torch.no_grad():
        S_hold = logits(hold, best)[0].cpu().numpy().astype(np.float64)
    S_hold[:, ~ok] = np.nan
    rec = {"lam": lam, "lr": lr, "epochs_run": epoch, "best_epoch": best_epoch, "hold_loss_start": start_loss,
           "hold_loss_best": best_loss, "fit_loss_last": fit_loss,
           "hold_auc": mean_auc(hold.Y.cpu().numpy().astype(int), S_hold)}
    params = {k: v.cpu().numpy() for k, v in best.items()}
    g = np.exp(params["g"])
    rec["d_moved_10pct"] = int((np.abs(g - 1) > 0.1).sum())
    return params, S_hold, rec


def predict_scaled(params, E, batch, ok):
    torch = _torch()
    dev = batch.Z.device
    P_ = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(dev) for k, v in params.items()}
    W, Q = scaled_weights(torch.tensor(E, dtype=torch.float32, device=dev), P_["g"], P_["alpha"], P_.get("ga"),
                          P_.get("tau"))
    with torch.no_grad():
        lg, A = article_logits(batch.Z, batch.art, batch.n, W, P_["b"], Q)
    S = lg.cpu().numpy().astype(np.float64)
    S[:, ~ok] = np.nan
    return S, (None if A is None else A.cpu().numpy())


def _fit_scaled(pf, ph, pt, E, alpha0, b0, tau0, ok, Y_hold, s, lams, cutoffs, present, lrs=None):
    """Every lam and step size; the best held-out mean AUC wins (ties: the earlier, i.e. smaller)."""
    best, recs = None, []
    for lr in (lrs or SCALED_LRS):
        for lam in lams:
            params, S_hold, rec = train_scaled(pf, ph, E, alpha0, b0, tau0, ok, lam, lr=lr, **SCALED_TRAINING)
            recs.append(rec)
            if best is None or rec["hold_auc"] > best[2]["hold_auc"]:
                best = (params, S_hold, rec)
    params, S_hold, rec = best
    cut = cutoffs(S_hold, Y_hold, s["threshold"], s["precision_target"], s["false_alarm"])
    S_te, A = predict_scaled(params, E, pt, ok)
    return S_te, present(S_te, cut), {"params": params, "lam": rec["lam"], "lr": rec["lr"], "records": recs, "A": A,
                                      "E": E, "S_test": S_te}


# --------------------------------------------------- stage 4a: several queries per frame ----
def article_logits_mh(Z, art, n_art, W, b, Q, beta):
    """Several attention heads per frame. Q: frames x heads x axes; beta: frames x heads. Each
    head pools the same unit frame scores; the logit is sum_h beta_fh * pooled_fh. Returns
    (logits articles x frames, attention units x frames x heads)."""
    torch = _torch()
    S = Z @ W.T + b                                                  # units x frames
    K, H = Q.shape[0], Q.shape[1]
    L = (Z @ Q.reshape(K * H, -1).T).reshape(-1, K, H)               # units x frames x heads
    idx = art[:, None, None].expand_as(L)
    mx = torch.full((n_art, K, H), -torch.inf, dtype=L.dtype, device=L.device).scatter_reduce(0, idx, L, "amax")
    e = torch.exp(L - mx[art])
    den = torch.zeros((n_art, K, H), dtype=L.dtype, device=L.device).index_add(0, art, e)
    A = e / den[art]
    pooled = torch.zeros((n_art, K, H), dtype=S.dtype, device=S.device).index_add(0, art, A * S[:, :, None])
    return (pooled * beta[None]).sum(-1), A


def head_starts(Q0, H, seed, push=0.1):
    """H starting queries per frame: stage 1's query plus a push of `push` times its length in a
    random direction of its own (frames x heads x axes). H = 1: no push."""
    if H == 1:
        return Q0[:, None, :].copy()
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(Q0.shape[0], H, Q0.shape[1]))
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    return Q0[:, None, :] + push * np.linalg.norm(Q0, axis=1)[:, None, None] * U


def train_mh(fit, hold, W0, b0, Qh0, ok, lam, lr=0.003, max_epochs=300, patience=40, check_every=5):
    """Stage 3's training (same Adam settings and early stopping) with several heads: W, b, every
    head's query and the head weights beta (start 1/H). Decay toward each head's own start."""
    torch = _torch()
    from steps.s6_frame_model.frames import mean_auc
    dev = fit.Z.device
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)   # noqa: E731
    okm, W0t, Q0t = t(ok.astype(np.float32)), t(W0), t(Qh0)
    K, H = Qh0.shape[0], Qh0.shape[1]
    params = {"W": W0t.clone(), "b": t(b0), "Q": Q0t.clone(), "beta": torch.full((K, H), 1.0 / H, device=dev)}
    for v in params.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(params.values()), lr=lr)

    def logits(batch, P_):
        return article_logits_mh(batch.Z, batch.art, batch.n, P_["W"], P_["b"], P_["Q"], P_["beta"])

    def bce(batch, lg):
        l = torch.nn.functional.binary_cross_entropy_with_logits(lg, batch.Y, reduction="none")
        return (l * okm).sum() / (batch.n * okm.sum())

    def held():
        with torch.no_grad():
            return float(bce(hold, logits(hold, params)[0]))

    snap = lambda: {k: v.detach().clone() for k, v in params.items()}   # noqa: E731
    best_loss = start_loss = held()
    best, best_epoch, since, epoch, fit_loss = snap(), 0, 0, 0, np.nan
    for epoch in range(1, max_epochs + 1):
        opt.zero_grad()
        reg = ((params["W"] - W0t) ** 2).sum() + ((params["Q"] - Q0t) ** 2).sum()
        loss = bce(fit, logits(fit, params)[0]) + lam * reg / K
        loss.backward()
        opt.step()
        fit_loss = float(loss.detach())
        if epoch % check_every == 0:
            hl = held()
            if hl < best_loss - 1e-5:
                best_loss, best, best_epoch, since = hl, snap(), epoch, 0
            else:
                since += check_every
                if since >= patience:
                    break
    with torch.no_grad():
        S_hold = logits(hold, best)[0].cpu().numpy().astype(np.float64)
    S_hold[:, ~ok] = np.nan
    rec = {"lam": lam, "epochs_run": epoch, "best_epoch": best_epoch, "hold_loss_start": start_loss,
           "hold_loss_best": best_loss, "fit_loss_last": fit_loss,
           "hold_auc": mean_auc(hold.Y.cpu().numpy().astype(int), S_hold)}
    return {k: v.cpu().numpy() for k, v in best.items()}, S_hold, rec


def predict_mh(params, batch, ok):
    torch = _torch()
    dev = batch.Z.device
    P_ = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(dev) for k, v in params.items()}
    with torch.no_grad():
        lg, A = article_logits_mh(batch.Z, batch.art, batch.n, P_["W"], P_["b"], P_["Q"], P_["beta"])
    S = lg.cpu().numpy().astype(np.float64)
    S[:, ~ok] = np.nan
    return S, A.cpu().numpy()


def head_diversity(A, art, ok):
    """Per frame, how alike the heads read: the mean correlation of two heads' attention weights
    over the units of an article (articles with at least 3 units), and the share of articles where
    two heads put their most weight on the same unit. A: units x frames x heads."""
    K, H = A.shape[1], A.shape[2]
    out = []
    order = np.argsort(art, kind="stable")
    bounds = np.flatnonzero(np.diff(np.r_[-1, art[order], art.max() + 1]))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    for k in range(K):
        if not ok[k] or H < 2:
            continue
        cors, same = [], []
        for g in groups:
            if len(g) < 3:
                continue
            a = A[g, k, :]
            for h1 in range(H):
                for h2 in range(h1 + 1, H):
                    if a[:, h1].std() > 0 and a[:, h2].std() > 0:
                        cors.append(np.corrcoef(a[:, h1], a[:, h2])[0, 1])
                    same.append(np.argmax(a[:, h1]) == np.argmax(a[:, h2]))
        out.append({"frame_index": k, "head_corr": float(np.mean(cors)) if cors else np.nan,
                    "same_top_unit": float(np.mean(same)) if same else np.nan})
    return out


def _fit_mh(bf, bh, bt, W0, b0, Qh0, ok, Y_hold, s, lams, cutoffs, present):
    best, recs = None, []
    for lam in lams:
        params, S_hold, rec = train_mh(bf, bh, W0, b0, Qh0, ok, lam)
        recs.append(rec)
        if best is None or rec["hold_auc"] > best[2]["hold_auc"]:
            best = (params, S_hold, rec)
    params, S_hold, rec = best
    cut = cutoffs(S_hold, Y_hold, s["threshold"], s["precision_target"], s["false_alarm"])
    S_te, A = predict_mh(params, bt, ok)
    return S_te, present(S_te, cut), {"params": params, "lam": rec["lam"], "records": recs, "A": A,
                                      "S_test": S_te, "diversity": head_diversity(A, bt.art_np, ok)}


# ------------------------------------------------------------------------- evaluation ----
def arm_key(name):
    """run_learned's result names as (arm, unit): noatt -> (noatt, article), learned_min15 ->
    (learned, min15), start_min15 -> (start, min15), start_article -> (start, article)."""
    if name in ("noatt", "scaled"):
        return name, "article"
    arm, unit = name.split("_", 1)
    return arm, unit

def paired(Y, Sa, Pa, Sb, Pb, rng, n_boot):
    """Arm a minus arm b on the same articles: mean AUC and micro-F1 differences with intervals
    and the share of resamples where a is ahead."""
    from steps.s6_frame_model.frames import f1_score, mean_auc
    da0, df0 = mean_auc(Y, Sa) - mean_auc(Y, Sb), f1_score(Pa, Y) - f1_score(Pb, Y)
    da, dff = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(Y), len(Y))
        da.append(mean_auc(Y[i], Sa[i]) - mean_auc(Y[i], Sb[i]))
        dff.append(f1_score(Pa[i], Y[i]) - f1_score(Pb[i], Y[i]))
    lo, hi = np.nanpercentile(da, [2.5, 97.5])
    flo, fhi = np.nanpercentile(dff, [2.5, 97.5])
    return {"d_auc": da0, "d_auc_low": lo, "d_auc_high": hi, "auc_ahead_share": float(np.mean(np.array(da) > 0)),
            "d_f1": df0, "d_f1_low": flo, "d_f1_high": fhi, "f1_ahead_share": float(np.mean(np.array(dff) > 0))}


def build_units(D, units):
    out, stats = {}, []
    for name, n_min in units:
        C, art, nw, ranges = unit_counts(D["tokens"], D["ends"], D["vocab"], n_min=n_min)
        U = unit_bias(C, D["S"], nw, D["cols"])
        out[name] = (U, art, padded(art, len(D["Y"])))
        D.setdefault("ranges", {})[name] = ranges
        stats.append({"unit": name, "units": len(art)})
    return out


def run(cfg, n_folds=None, seeds=(1, 2, 3), units=UNITS, curve=True, transfer=True, n_boot=200,
        fractions=(0.25, 0.5, 0.75, 1.0), explain_n=3, scaled=False, out_name="learned_attention", heads=()):
    """scaled: also the stage 3b arms (scaled, scaledatt_<unit>), with their reports.
    heads: also the stage 4a arms (heads<H>_<unit>), with head diversity and explanations."""
    from steps.s6_frame_model.frames import FRAMES, evaluate, settings
    _torch()
    s = settings(cfg)
    if s["features"] != "bias":
        raise RuntimeError("stage 3 scores bias only (frames.features: bias)")
    t0 = time.time()
    D = prepare(cfg, s, "news")
    folds = make_folds(D, s)
    if n_folds:
        folds = folds[:n_folds]
    U = build_units(D, units)
    out_dir = cfg.step_dir("frames", dataset="news") / "experiments" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    axis_names = np.array(D["axes"]["axis_id"])[D["cols"]]
    test_all = np.concatenate([f["test"] for f in folds])
    Y = D["Y"][test_all]
    K = Y.shape[1]

    # fixed arms: today and stage 1 (as stage 1 computed them)
    arms = {}
    r = evaluate_unit(D, s, folds, None, None, None, ["article"])
    arms[("today", "article", 0)] = r["article"][1:3]
    for name, (Zu, art, P) in U.items():
        r = evaluate_unit(D, s, folds, Zu, P, art, ["soft"])
        arms[("stage1", name, 0)] = r["soft"][1:3]
    log.info("today and stage 1 done (%.1f min)", (time.time() - t0) / 60)

    # learned arms: per seed, per fold
    train_rows, explain, qrows, scal, free, div = [], [], [], [], [], []
    for seed in seeds:
        acc = {}
        for fi, f in enumerate(folds):
            t1 = time.time()
            res = run_learned(D, s, f["train"], f["test"], s["seed"] + seed, U,
                              keep=(seed == seeds[0] and fi == 0), scaled=scaled, heads=heads)
            for arm, (S_te, P_te, info) in res.items():
                acc.setdefault(arm, ([], []))
                acc[arm][0].append(S_te)
                acc[arm][1].append(P_te)
                for rec in info["records"]:
                    chosen = rec["lam"] == info["lam"] and rec.get("lr") == info.get("lr")
                    train_rows.append({"seed": seed, "fold": fi + 1, "arm": arm, "chosen": chosen, **rec})
                if seed == seeds[0] and fi == 0 and arm.startswith("learned_"):
                    name = arm[len("learned_"):]
                    explain += explain_rows(D, name, f["test"], U[name], info, explain_n)
                    if scaled:
                        free += free_measures(name, info)
                    else:
                        qrows += query_axes(D, name, info)
                if arm.startswith("heads"):
                    for r_ in info["diversity"]:
                        div.append({"arm": arm, "seed": seed, "fold": fi + 1, "frame": FRAMES[r_["frame_index"]],
                                    "head_corr": r_["head_corr"], "same_top_unit": r_["same_top_unit"]})
                    if seed == seeds[0] and fi == 0:
                        explain += explain_heads(D, arm, f["test"], info, explain_n)
                if arm.startswith("scaled"):
                    pr = info["params"]
                    scal.append({"arm": arm, "seed": seed, "fold": fi + 1, "g": pr["g"], "ga": pr.get("ga"), "E": info["E"]})
                    if seed == seeds[0] and fi == 0 and arm.startswith("scaledatt_"):
                        name = arm[len("scaledatt_"):]
                        explain += explain_rows(D, name, f["test"], U[name], dict(info, batch_test=res[f"learned_{name}"][2]["batch_test"]),
                                                explain_n, label=arm)
            log.info("seed %d fold %d/%d: %s (%.1f min)", seed, fi + 1, len(folds),
                     ", ".join(f"{a} lam {i['lam']}" for a, (_, _, i) in res.items() if i["lam"] is not None),
                     (time.time() - t1) / 60)
        for arm, (Ss, Ps) in acc.items():
            a, unit = arm_key(arm)
            arms[(a, unit, seed)] = (np.vstack(Ss), np.vstack(Ps))

    # results
    rows, prs = [], []
    rng_seed = s["seed"]
    for (arm, unit, seed), (S_, P_) in arms.items():
        for k, rr in enumerate(evaluate(Y, S_, P_, np.random.default_rng(rng_seed), n_boot)):
            rows.append({"arm": arm, "unit": unit, "seed": seed, "frame": FRAMES[k] if k < K else "ALL", **rr})
        a = rows[-1]
        log.info("%-8s %-7s seed %d: mean AUC %.4f [%.4f, %.4f], micro-F1 %.4f [%.4f, %.4f]", arm, unit, seed,
                 a["auc"], a["auc_low"], a["auc_high"], a["f1"], a["f1_low"], a["f1_high"])
        if arm in ("today", "stage1"):
            continue
        bases = [("today", "article", 0)]
        if arm in ("learned", "scaledatt"):
            bases.append(("stage1", unit, 0))
        if arm in ("learned", "noatt", "scaled", "scaledatt"):
            bases.append(("start", unit, seed))
        if arm == "learned":
            bases.append(("noatt", "article", seed))      # what attention adds over learned weights alone
        if arm == "scaled":
            bases.append(("noatt", "article", seed))      # the free model without attention
        if arm == "scaledatt":
            bases += [("learned", unit, seed), ("scaled", "article", seed)]
        if arm.startswith("heads"):
            bases += [("stage1", unit, 0), ("learned", unit, seed), ("start", unit, seed)]
        for base in bases:
            Sb, Pb = arms[base]
            prs.append({"arm": arm, "unit": unit, "seed": seed, "against": f"{base[0]}:{base[1]}" + (":seed" if base[2] else ""),
                        **paired(Y, S_, P_, Sb, Pb, np.random.default_rng(rng_seed), n_boot)})
    res_df = pd.DataFrame(rows)
    res_df.round(4).to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
    allr = res_df[res_df["frame"] == "ALL"]
    mean = (allr.groupby(["arm", "unit"], as_index=False)[["auc", "f1", "precision", "recall"]]
            .agg(["mean", "min", "max"]))
    mean.columns = ["_".join(c).strip("_") for c in mean.columns.to_flat_index()]
    allr.round(4).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    mean.round(4).to_csv(out_dir / "summary_seeds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prs).round(4).to_csv(out_dir / "paired.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(train_rows).round(5).to_csv(out_dir / "training.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(explain).to_csv(out_dir / "explain.csv", index=False, encoding="utf-8-sig")
    if div:
        dv = pd.DataFrame(div)
        dv.round(4).to_csv(out_dir / "head_diversity.csv", index=False, encoding="utf-8-sig")
        for arm, g in dv.groupby("arm"):
            log.info("%s: heads' attention correlation %.3f on average, same top unit in %.0f%% of articles", arm,
                     g["head_corr"].mean(), 100 * g["same_top_unit"].mean())
    if scaled:
        scaling_reports(scal, axis_names, out_dir)
        pd.DataFrame(free).round(4).to_csv(out_dir / "free_measures.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(qrows).to_csv(out_dir / "query_axes.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out_dir / "scores.npz", Y=Y, article_ids=np.array(D["ids"], dtype=object)[test_all],
                        **{f"{a}__{u}__{sd}__S": v[0] for (a, u, sd), v in arms.items()},
                        **{f"{a}__{u}__{sd}__P": v[1] for (a, u, sd), v in arms.items()})
    for _, p in pd.DataFrame(prs).iterrows():
        log.info("paired %-8s %-7s seed %d vs %-14s AUC %+.4f [%+.4f, %+.4f], F1 %+.4f [%+.4f, %+.4f]",
                 p["arm"], p["unit"], p["seed"], p["against"], p["d_auc"], p["d_auc_low"], p["d_auc_high"],
                 p["d_f1"], p["d_f1_low"], p["d_f1_high"])
    log.info("main comparison done (%.1f min)", (time.time() - t0) / 60)

    if curve:
        learning_curve(D, s, folds, U, seeds[0], fractions, out_dir)
    if transfer:
        transfer_to_cook(cfg, s, D, U, seeds[0], out_dir, scaled=scaled, heads=heads)
    log.info("all done in %.1f min; results in %s", (time.time() - t0) / 60, out_dir)
    return res_df


def learning_curve(D, s, folds, U, seed, fractions, out_dir):
    from steps.s6_frame_model.frames import mean_auc, f1_score
    rows = []
    test_all = np.concatenate([f["test"] for f in folds])
    Y = D["Y"][test_all]
    for frac in fractions:
        acc = {}
        for f in folds:
            res = run_learned(D, s, f["train"], f["test"], s["seed"] + seed, U, fraction=frac)
            for arm, (S_te, P_te, _) in res.items():
                acc.setdefault(arm, ([], []))
                acc[arm][0].append(S_te)
                acc[arm][1].append(P_te)
        for arm, (Ss, Ps) in acc.items():
            S_, P_ = np.vstack(Ss), np.vstack(Ps)
            rows.append({"fraction": frac, "arm": arm, "auc": mean_auc(Y, S_), "f1": f1_score(P_, Y)})
            log.info("curve %.2f %-14s AUC %.4f F1 %.4f", frac, arm, rows[-1]["auc"], rows[-1]["f1"])
    pd.DataFrame(rows).round(4).to_csv(out_dir / "curve.csv", index=False, encoding="utf-8-sig")


def transfer_to_cook(cfg, s, D, U, seed, out_dir, scaled=False, heads=()):
    """Trained on all news (design B's axes), tested on Cook's 274 articles."""
    from sklearn.model_selection import KFold
    from steps.s6_frame_model.frames import FRAMES, coder_comparison, evaluate, fit_full, make_projection, present
    C = prepare(cfg, s, "cook", design="B")
    if list(C["axes"]["axis_id"]) != list(D["axes"]["axis_id"]):
        raise RuntimeError("cook and news were scored on different axes")
    Uc = build_units(C, [(n, int(n[3:])) for n in U])
    n_news = len(D["Y"])
    rows = []

    def report(arm, unit, S_, P_):
        r = evaluate(C["Y"], S_, P_, np.random.default_rng(s["seed"]), 0)[-1]
        cc = coder_comparison(C["Y"], P_, C["c1"], C["c2"], FRAMES)[-1]
        rows.append({"arm": arm, "unit": unit, "auc": r["auc"], "f1_final": r["f1"], "precision": r["precision"],
                     "recall": r["recall"], "f1_coder1": cc["f1_coder1"], "f1_coder2": cc["f1_coder2"],
                     "coder1_vs_coder2": cc["coder1_vs_coder2"]})
        log.info("transfer %-8s %-7s AUC %.3f, F1 final %.3f, coders %.3f / %.3f", arm, unit, r["auc"], r["f1"],
                 cc["f1_coder1"], cc["f1_coder2"])

    m, cut, _ = fit_full(D["Xa"], D["Y"], s, s["seed"], D["groups"])
    S_ = m.score(C["Xa"])
    report("today", "article", S_, present(S_, cut))
    # learned arms: news all as the training set, cook as the test set (joined index space)
    J = {"Xa": np.vstack([D["Xa"], C["Xa"]]), "Y": np.vstack([D["Y"], C["Y"]]),
         "groups": np.vstack([D["groups"], np.zeros((len(C["Y"]), D["groups"].shape[1]))])}
    JU = {}
    for name in U:
        Zn, an, _ = U[name]
        Zc, ac, _ = Uc[name]
        art = np.concatenate([an, ac + n_news])
        JU[name] = (np.vstack([Zn, Zc]), art, padded(art, n_news + len(C["Y"])))
    res = run_learned(J, s, np.arange(n_news), np.arange(n_news, n_news + len(C["Y"])), s["seed"] + seed, JU,
                      scaled=scaled, heads=heads)
    for arm, (S_te, P_te, _) in res.items():
        report(*arm_key(arm), S_te, P_te)
    # stage 1 soft, closed form trained on all news
    for name in U:
        Zu, art, P = JU[name]
        tr = np.arange(n_news)
        fold = {"train": tr, "test": np.arange(n_news, n_news + len(C["Y"])), "model": m, "inner": []}
        for a, b in KFold(s["inner_folds"], shuffle=True, random_state=s["seed"]).split(tr):
            fold["inner"].append((tr[b], make_projection(s).fit(D["Xa"][tr[a]], D["Y"][tr[a]], s["min_articles"],
                                                               D["groups"][tr[a]])))
        r = evaluate_unit(J, s, [fold], Zu, P, art, ["soft"])
        report("stage1", name, r["soft"][1], r["soft"][2])
    pd.DataFrame(rows).round(4).to_csv(out_dir / "transfer.csv", index=False, encoding="utf-8-sig")


def explain_rows(D, name, test, unit_data, info, n_articles, top=3, label=None):
    from steps.s6_frame_model.frames import FRAMES
    _, unit_art, _ = unit_data
    bt, A = info["batch_test"], info["A"]
    if bt is None or A is None:
        return []
    S_te = info["S_test"]
    test = np.asarray(test)
    ranges = D["ranges"][name]
    out = []
    for k, f in enumerate(FRAMES):
        order = np.argsort(-np.nan_to_num(S_te[:, k], nan=-np.inf))
        cand = [j for j in order if D["Y"][test[j], k] == 1][:n_articles]
        for j in cand:
            sel = np.flatnonzero(bt.art_np == j)
            w = A[sel, k]
            for rank, t in enumerate(np.argsort(-w)[:top], 1):
                u = bt.units[sel[t]]
                st, en = ranges[u]
                i = test[j]
                out.append({"arm": label or f"learned_{name}", "unit_setting": name, "frame": f, "article_id": D["ids"][i], "rank": rank,
                            "units_in_article": int(len(sel)), "attention": round(float(w[t]), 3),
                            "words": " ".join(D["tokens"][i][st:en])[:300]})
    return out


def explain_heads(D, arm, test, info, n_articles):
    """Stage 4a: for the articles each frame scores highest (labelled with the frame), every
    head's top unit, its attention and the head's weight beta."""
    from steps.s6_frame_model.frames import FRAMES
    bt, A = info.get("batch_test"), info["A"]
    if bt is None:
        return []
    name = arm.split("_", 1)[1]
    ranges = D["ranges"][name]
    S_te, beta = info["S_test"], info["params"]["beta"]
    test = np.asarray(test)
    out = []
    for k, f in enumerate(FRAMES):
        order = np.argsort(-np.nan_to_num(S_te[:, k], nan=-np.inf))
        for j in [j for j in order if D["Y"][test[j], k] == 1][:n_articles]:
            sel = np.flatnonzero(bt.art_np == j)
            i = test[j]
            for h in range(A.shape[2]):
                t = int(np.argmax(A[sel, k, h]))
                st, en = ranges[bt.units[sel[t]]]
                out.append({"arm": arm, "unit_setting": name, "frame": f, "article_id": D["ids"][i], "head": h + 1,
                            "head_weight": round(float(beta[k, h]), 3), "units_in_article": int(len(sel)),
                            "attention": round(float(A[sel[t], k, h]), 3),
                            "words": " ".join(D["tokens"][i][st:en])[:300]})
    return out


def free_measures(name, info):
    """Stage 3's free weights, as summary measures only (fold 1 of the first seed): how closely
    the learned weights and query score like their start (correlation of scores, under the
    residual covariance), and how similar their implied essences (weights times Sigma) are to
    the frame's essence."""
    from steps.s6_frame_model.frames import FRAMES
    m = info["model"]
    Sig = np.linalg.inv(m.precision)
    p = info["params"]
    W, W0, Q, Q0 = p["W"], info["W0"], p["Q"], info["Q0"]
    corr = lambda a, b: float(a @ Sig @ b / np.sqrt((a @ Sig @ a) * (b @ Sig @ b)))   # noqa: E731
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))          # noqa: E731
    rows = []
    for k, f in enumerate(FRAMES):
        if not m.ok[k]:
            continue
        E = m.E[k]
        rows.append({"unit_setting": name, "frame": f, "w_score_corr_start": corr(W[k], W0[k]),
                     "w_implied_essence_cos": cos(W[k] @ Sig, E), "q_score_corr_start": corr(Q[k], Q0[k]),
                     "q_implied_essence_cos": cos(Q[k] @ Sig, E)})
    return rows


def scaling_reports(scal, axis_names, out_dir, n=15):
    """scaling.csv: every axis's scaling d = exp(g) (frame scores) and d_a = exp(g_a) (attention),
    mean, spread, min and max over folds and seeds. effective_essence.csv: per frame, the top
    axes of today's essence and of the effective essences d * E and d_a * E (fold 1, first seed;
    d averaged over every run)."""
    from steps.s6_frame_model.frames import FRAMES
    if not scal:
        return
    rows = []
    for arm in sorted({r["arm"] for r in scal}):
        for key in ("g", "ga"):
            G = np.array([r[key] for r in scal if r["arm"] == arm and r[key] is not None])
            if not len(G):
                continue
            d = np.exp(G)
            for j, a in enumerate(axis_names):
                rows.append({"arm": arm, "scaling": "frame" if key == "g" else "attention", "axis": a,
                             "d_mean": d[:, j].mean(), "d_sd": d[:, j].std(), "d_min": d[:, j].min(),
                             "d_max": d[:, j].max(), "runs": len(d)})
            dm = d.mean(0)
            log.info("%s %s scaling: %d of %d axes moved more than 10%% (mean over %d runs); range %.2f to %.2f",
                     arm, "frame" if key == "g" else "attention", int((np.abs(dm - 1) > 0.1).sum()), len(dm), len(d),
                     dm.min(), dm.max())
    sc = pd.DataFrame(rows)
    sc.round(4).to_csv(out_dir / "scaling.csv", index=False, encoding="utf-8-sig")
    first = {}
    for r in scal:
        first.setdefault(r["arm"], r)
    ess = []
    for arm, r in first.items():
        E = r["E"]
        for key, label in (("g", "frame"), ("ga", "attention")):
            sub = sc[(sc["arm"] == arm) & (sc["scaling"] == label)]
            if sub.empty:
                continue
            d = sub["d_mean"].to_numpy()
            for k, f in enumerate(FRAMES):
                if not np.any(E[k]):
                    continue
                for kind, v in (("today", E[k]), (f"effective_{label}", d * E[k])):
                    if kind == "today" and label == "attention":
                        continue
                    for side, idx in (("+", np.argsort(-v)[:n]), ("-", np.argsort(v)[:n])):
                        for rank, j in enumerate(idx, 1):
                            ess.append({"arm": arm, "frame": f, "essence": kind, "side": side, "rank": rank,
                                        "axis": axis_names[j], "value": v[j], "d": d[j]})
    pd.DataFrame(ess).round(5).to_csv(out_dir / "effective_essence.csv", index=False, encoding="utf-8-sig")


def query_axes(D, name, info, n=10):
    """Per frame: the axes the learned query leans on most, and how far the weights moved."""
    from steps.s6_frame_model.frames import FRAMES
    p = info["params"]
    if p["Q"] is None:
        return []
    axes = np.array(D["axes"]["axis_id"])[D["cols"]]
    rows = []
    for k, f in enumerate(FRAMES):
        w0, w, q0, q = info["W0"][k], p["W"][k], info["Q0"][k], p["Q"][k]
        if not np.any(w0):
            continue
        cos = float(w @ w0 / (np.linalg.norm(w) * np.linalg.norm(w0) + 1e-12))
        cq = float(q @ q0 / (np.linalg.norm(q) * np.linalg.norm(q0) + 1e-12))
        for sign, idx in [("+", np.argsort(-q)[:n]), ("-", np.argsort(q)[:n])]:
            for r, j in enumerate(idx, 1):
                rows.append({"unit_setting": name, "frame": f, "side": sign, "rank": r, "axis": axes[j],
                             "q": round(float(q[j]), 4), "q_start": round(float(q0[j]), 4),
                             "w_cos_to_start": round(cos, 4), "q_cos_to_start": round(cq, 4),
                             "w_rel_change": round(float(np.linalg.norm(w - w0) / np.linalg.norm(w0)), 4)})
    return rows


def save_models(cfg, units=UNITS, seed=1):
    """Retrain fold 1 with one seed (as the full run's seed 1, fold 1) and save the closed-form
    model and every learned arm's parameters to models_fold1_seed<seed>.npz. Touches no other file."""
    from steps.s6_frame_model.frames import settings
    s = settings(cfg)
    D = prepare(cfg, s, "news")
    f = make_folds(D, s)[0]
    U = build_units(D, units)
    res = run_learned(D, s, f["train"], f["test"], s["seed"] + seed, U)
    m = res["noatt"][2]["model"]
    out = {"axis_ids": np.array(D["axes"]["axis_id"])[D["cols"]].astype(object), "frames": np.array(FRAMES_(), dtype=object),
           "mu": m.mu, "sd": m.sd, "essence": m.E, "precision": m.precision, "W_today": m.W, "ok": m.ok}
    for arm in ["noatt"] + [f"learned_{n}" for n, _ in units]:
        info = res[arm][2]
        p = info["params"]
        out.update({f"{arm}__W": p["W"], f"{arm}__b": p["b"], f"{arm}__W0": info["W0"], f"{arm}__lam": info["lam"]})
        if p["Q"] is not None:
            out.update({f"{arm}__Q": p["Q"], f"{arm}__Q0": info["Q0"], f"{arm}__c": info["c"], f"{arm}__spread": info["spread"]})
    out_dir = cfg.step_dir("frames", dataset="news") / "experiments" / "learned_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"models_fold1_seed{seed}.npz"
    np.savez(path, **out)
    log.info("saved %s", path)
    return path


def FRAMES_():
    from steps.s6_frame_model.frames import FRAMES
    return FRAMES


def main(argv=None):
    global SCALED_LRS, SCALED_LAMBDAS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--folds", type=int, default=None, help="run only the first k outer folds (a quick check)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--no-curve", action="store_true")
    p.add_argument("--no-transfer", action="store_true")
    p.add_argument("--device", default="auto", help="cpu, cuda (or cuda:1 ...) or auto (default: cuda if available)")
    p.add_argument("--stage3b", action="store_true",
                   help="stage 3b: fixed essences with a learned shared per-axis scaling, N = 20, beside stage 3's "
                        "arms; results in experiments/scaled_attention/, no learning curve")
    p.add_argument("--stage4a", action="store_true",
                   help="stage 4a: several queries per frame (H = 2, 3, 4) beside stage 3, N = 20; results in "
                        "experiments/multihead_attention/, no learning curve")
    p.add_argument("--heads", type=int, nargs="+", default=[2, 3, 4], help="stage 4a: numbers of heads")
    p.add_argument("--scaled-lrs", type=float, nargs="+", default=None,
                   help=f"stage 3b: Adam step sizes to try (default {SCALED_LRS})")
    p.add_argument("--scaled-lambdas", type=float, nargs="+", default=None,
                   help=f"stage 3b: weight decays to try (default {SCALED_LAMBDAS})")
    p.add_argument("--save-models", action="store_true",
                   help="only retrain fold 1, seed 1 and save its models (models_fold1_seed1.npz); no other output")
    a = p.parse_args(argv)
    setup_logging()
    set_device(a.device)
    if a.save_models:
        save_models(load_config(a.config))
        return 0
    cfg = load_config(a.config)
    if a.stage4a:
        run(cfg, n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), units=[("min20", 20)], curve=False,
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name="multihead_attention", heads=tuple(a.heads))
        return 0
    if a.stage3b:
        SCALED_LRS = a.scaled_lrs or SCALED_LRS
        SCALED_LAMBDAS = a.scaled_lambdas or SCALED_LAMBDAS
        log.info("stage 3b: step sizes %s, weight decays %s", SCALED_LRS, SCALED_LAMBDAS)
        run(cfg, n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), units=[("min20", 20)], curve=False,
            transfer=not a.no_transfer, n_boot=a.bootstrap, scaled=True, out_name="scaled_attention")
        return 0
    run(cfg, n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), curve=not a.no_curve,
        transfer=not a.no_transfer, n_boot=a.bootstrap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
