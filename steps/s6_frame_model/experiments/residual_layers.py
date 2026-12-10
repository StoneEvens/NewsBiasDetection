"""Plan E, stage 5: main plus transformer-like layers, every one residual on top of main.

    python -m steps.s6_frame_model.experiments.residual_layers --config config.prototype.yaml
    (a quick check first: add --folds 1 --seeds 1 --no-transfer)

Main stays whole and frozen: word axis scores (S5), standardization, essences E, Sigma^-1 (its
frame weights W = E Sigma^-1) and the share cut-off. Its article score is the mean over the
article's words of the word frame scores s_tf = W_f . z_t, rescaled to log-odds (alpha_f, b_f:
a one-variable logistic fit on the training articles, as stage 3's start). Every layer adds a
correction that starts at zero, so with nothing learned the model is exactly main:

  modifiers     (self-attention) function words scale nearby content words' lean around the
                axis baseline: z~_t = z_t + F_t (z_t * u), F_t = sum_s m_{w_s} r_{t-s}, with the
                distance weight fixed to 1 at -1 and +1 (so m_w reads as the effect on the next or
                previous word), learned at -4..-2 and +2..+4; u = sigmoid(v) per axis
  ffn           (feed-forward) up through main's frame weights, a threshold per frame, down along
                each frame's essence: h_tf = max(0, s_tf - theta_f),
                z'_t = z_t + sum_f beta_f h_tf E_f  ->  s'_tg = s_tg + sum_f beta_f h_tf C_gf,
                C = W E^T (frame g's weights against frame f's essence); beta starts at 0,
                theta at the 98th percentile of each frame's word scores
  word          (word attention within units, as in hierarchical attention networks) per frame:
                a_tf = softmax over the unit's words of (tau_w_f s'_tf), the unit's frame score
                m_uf + g_w_f (sum_t a_tf s'_tf - m_uf); the query is the frame's own weights
                with a learned sharpness tau_w (start 1 / spread of the word scores), gate g_w 0
  sent, pos     (cross-attention: frame queries over units) A_uf = softmax over the article's
                units of (tau_s_f u_uf + pos_{f, bucket(u)}); article score
                base_f + g_s_f (sum_u A_uf u_uf - base_f), base_f the word-count-weighted mean of
                the unit scores (= main's article mean while the gates are 0). sent learns the
                sharpness tau_s (start: stage 1's c / spread); pos learns the 7 position buckets
                (first, second, third, 4-6, 7-12, 13+, last); either needs the gate g_s (start 0)
  inter         (frame interaction) logit'_g = logit_g + sum_{f != g} M_gf sigmoid(logit_f), M
                starting at 0, probabilities from the logits before the correction

Queries keep each frame's own direction (main's weights) and learn only their sharpness, so every
learned number reads (one thing per layer: a word's lean, a word's or unit's weight, a frame's
score). Everything runs in frame-score space (14 numbers per word) except the modifiers' axis
profile.

Arms (N = 20 units, S6's folds; seeds change the held-out 20% of the training articles that
early-stops the new parts and sets the cut-offs). Default (revised 7 Dec after fold 1): main (all
layers off: main rescaled, cut-offs on the held-out 20%); mod, ffn, sent, inter alone; cumulative
block (mod + ffn), block_sent (+ sent), all (+ inter, trained last on top of the trained
block_sent, which stays fixed). Word attention and position are kept but not run by default: word,
pos, block_w (mod + ffn + word), block_sent_wp (+ word + pos + sent), all_wp (+ inter, staged).
References: today, stage 1 (soft, N = 20) and stage 3 (learned_attention, same split).

Output (output/news/s6/experiments/residual_layers/): results.csv, summary.csv, summary_seeds.csv,
paired.csv, training.csv, layers.csv (per run and frame: theta and its percentile, beta, tau_w,
g_w, tau_s, g_s, position biases), modifiers.csv, axis_profile.csv, ffn_words.csv (the words that
cross each frame's threshold most often), interaction.csv (M, mean over runs, beside the labels'
co-occurrence), transfer.csv, scores.npz.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from common.config import load_config, log, setup_logging
from steps.s6_frame_model.experiments import learned_attention as LA
from steps.s6_frame_model.experiments import token_attention as TA
from steps.s6_frame_model.experiments.attention import evaluate_unit, make_folds, prepare

LAYERS = ("mod", "ffn", "word", "pos", "sent", "inter")
# Revised 7 Dec after fold 1: word attention and position did nothing alone and are left out of
# the default runs (kept as arms: word, pos, block_w, block_sent_wp, all_wp); frame interaction is
# trained last, on top of the trained block_sent (it hurt when trained together with it); the decay
# grid moved down (the combined arms chose its lowest value, 0.001).
ARMS = {"main": (), "mod": ("mod",), "ffn": ("ffn",), "word": ("word",), "pos": ("pos",), "sent": ("sent",),
        "inter": ("inter",), "block": ("mod", "ffn"), "block_sent": ("mod", "ffn", "sent"),
        "all": ("mod", "ffn", "sent", "inter"),
        "block_w": ("mod", "ffn", "word"), "block_sent_wp": ("mod", "ffn", "word", "pos", "sent"), "all_wp": LAYERS}
# Stage 5c (7 Dec): "pat" learns how strongly main's Sigma^-1 suppresses each of the top K_PATTERNS
# shared patterns (one number per pattern, all frames); arms prefixed "t_" use main with essence
# "today" (no topic adjustment) in place of S6's setting.
ARMS.update({"pat": ("pat",), "block_sent_wp_pat": ("mod", "ffn", "word", "pos", "sent", "pat"),
             "all_wp_pat": ("mod", "ffn", "word", "pos", "sent", "inter", "pat")})
# Stage 5d (8 Dec): "ppat" gives every frame its own weight on each of the top K_PATTERNS patterns
# (article pattern scores in standard deviations): a bottom-up stand-in for topic, used with the
# topic-free essence ("t_" arms) and mapped to CAP topics and outlets afterwards.
ARMS.update({"ppat": ("ppat",), "block_sent_wp_ppat": ("mod", "ffn", "word", "pos", "sent", "ppat"),
             "all_wp_ppat": ("mod", "ffn", "word", "pos", "sent", "inter", "ppat")})
STAGED = {"all": ("block_sent", ("inter",)), "all_wp": ("block_sent_wp", ("inter",)),
          "all_wp_pat": ("block_sent_wp_pat", ("inter",)),
          "all_wp_ppat": ("block_sent_wp_ppat", ("inter",))}   # parent frozen, new layers
PREVIOUS = {"block_sent": "block", "all": "block_sent", "block_sent_wp": "block_w", "all_wp": "block_sent_wp"}
DEFAULT_ARMS = ["main", "mod", "ffn", "sent", "inter", "block", "block_sent", "all"]
STAGE5C_ARMS = [p + a for p in ("", "t_") for a in ("main", "pat", "all_wp", "all_wp_pat")]
STAGE5D_ARMS = ["main", "all_wp", "t_main", "t_ppat", "t_all_wp", "t_all_wp_ppat"]
# Stage 6 (8 Dec): a learned weighted average of the article, one reading for all frames, scored by
# main. "wordw": a learned importance per vocabulary word; "attnw": a softmax over the article's
# words of one shared score (query . word axis scores + position in the article + nearby function
# words). R-arms refit main in closed form on the weighted readings (one round, cross-fitted).
ARMS.update({"wordw": ("wordw",), "attnw": ("attnw",), "wordw_ppat": ("wordw", "ppat"),
             "attnw_ppat": ("attnw", "ppat")})
REFIT6 = {"Rwordw": "wordw", "Rattnw": "attnw"}
# stage 6b: word weights with modifiers and self-attention (mixing), over whole articles
ARMS.update({"mix": ("mix",), "wordw_mod": ("mod", "wordw"), "wordw_mix": ("wordw", "mix"),
             "wordw_mod_mix": ("mod", "wordw", "mix")})
STAGE6B_ARMS = ["main", "mod", "mix", "wordw", "wordw_mod", "wordw_mix", "wordw_mod_mix"]
AXIS_SET = None           # --stage7: negation axes added to design B's (negation_axes.py)
STAGE7_ARMS = ["main", "wordw_mod"]
ARTICLE_UNITS = False     # --stage6b: the token windows (modifiers, mixing) run over whole articles
MIX_DK = 32               # self-attention query/key size
STAGE6_ARMS = [p + a for p in ("", "t_") for a in ("main", "ppat", "wordw", "attnw", "Rwordw", "Rattnw",
                                                  "wordw_ppat", "attnw_ppat")]
N_VOCAB = 1                # set in run()
N_DECILES = 10
K_PATTERNS = 50
LAMBDAS = [0.0001, 0.001]
LR = 0.01
BATCH_ARTICLES = 128
MAX_EPOCHS = 100
PATIENCE = 8
N_BUCKETS = 7
THETA_Q = 0.98


def position_buckets(unit_art):
    """Bucket of every unit's position in its article: 0, 1, 2 (first three), 3 (4-6), 4 (7-12),
    5 (13+), 6 (last unit of an article with two or more)."""
    unit_art = np.asarray(unit_art)
    pos = np.zeros(len(unit_art), dtype=np.int64)
    last = np.zeros(len(unit_art), dtype=bool)
    i = 0
    while i < len(unit_art):
        j = i
        while j < len(unit_art) and unit_art[j] == unit_art[i]:
            j += 1
        pos[i:j] = np.arange(j - i)
        if j - i >= 2:
            last[j - 1] = True
        i = j
    b = np.select([pos < 3, pos < 6, pos < 12], [pos, 3, 4], 5)
    b[last] = 6
    return b


# ------------------------------------------------------------------------------ model ----
class Base:
    """Main on one split, as tensors: frame weights W (frames x axes, on standardized axes),
    essences E, C = W E^T, mu and sd (article model's), alpha and b (log-odds rescale)."""

    def __init__(self, m, alpha, b, dev, W=None, E=None, ok=None):
        """m: main's Projection on the split; W, E, ok: refitted frame weights and essences (stage 5b,
        on m's standardized axes) in place of m's."""
        torch = LA._torch()
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)   # noqa: E731
        ok = m.ok if ok is None else ok
        W = m.W if W is None else W
        E = m.E if E is None else E
        self.W = t(np.where(ok[:, None], W, 0.0))
        self.E = t(np.where(ok[:, None], E, 0.0))
        self.C = self.W @ self.E.T
        self.mu, self.sd = t(m.mu), t(m.sd)
        # stage 5c: the top K_PATTERNS shared patterns of Sigma (main's residual covariance)
        Sig = np.linalg.inv(m.precision)
        lam, vec = np.linalg.eigh((Sig + Sig.T) / 2)
        order = np.argsort(lam)[::-1][:K_PATTERNS]
        self.V_np, self.pattern_var = vec[:, order], lam[order] / lam.sum()
        self.pattern_lam = lam[order]
        self.V = t(self.V_np)
        self.EV = self.E @ self.V
        self.Vn = t(self.V_np / np.sqrt(np.maximum(lam[order], 1e-12)))   # stage 5d: pattern scores in SDs
        self.EVn = self.E @ self.Vn
        self.alpha, self.b = t(alpha), t(b)
        self.ok = ok


def word_scores(P, tb, Sx, base, layers, return_z=False):
    """Per kept token: frame scores s (tokens x frames; 0 for function words) after the
    modifiers, and the content mask (and, with return_z, the words' standardized axis scores after
    the modifiers, tokens x axes)."""
    torch = LA._torch()
    content = tb.kind == 0
    X = torch.zeros((len(tb.kind), Sx.shape[1]), dtype=Sx.dtype, device=Sx.device)
    X[content] = Sx[tb.id[content]]
    Z = torch.where(content[:, None], (X - base.mu) / base.sd, torch.zeros_like(X))
    s = Z @ base.W.T
    if "pat" in layers:                                  # E (Sigma^-1 + V diag(d) V^T) z
        s = s + ((Z @ base.V) * P["d"][None, :]) @ base.EV.T
    if "ppat" in layers:                                 # + sum_j c_fj (pattern score_j in SDs)
        s = s + (Z @ base.Vn) @ P["c"].T
    if "mod" in layers:
        mval = torch.where(tb.kind == 1, P["m"][tb.id.clamp(max=P["m"].shape[0] - 1)], torch.zeros_like(P["m"][:1]))
        r = distance_profile(P)
        F = torch.zeros(len(tb.kind), dtype=X.dtype, device=X.device)
        for i, o in enumerate(TA._offs()):
            same = TA._shift(tb.unit, o, -1) == tb.unit
            F = F + torch.where(same, TA._shift(mval, o), torch.zeros_like(F)) * r[i]
        u = torch.sigmoid(P["v"])
        Wm = base.W if "pat" not in layers else base.W + (base.EV * P["d"][None, :]) @ base.V.T
        if "ppat" in layers:
            Wm = Wm + P["c"] @ base.Vn.T
        s = s + F[:, None] * ((Z * u) @ Wm.T)
        if return_z:
            Z = Z + F[:, None] * (Z * u)
    if return_z:
        return s, content, Z
    return s, content


def distance_profile(P):
    """Offsets -4..-1, +1..+4; fixed to 1 at -1 and +1."""
    torch = LA._torch()
    r = P["r_far"]                                       # -4, -3, -2, +2, +3, +4
    one = torch.ones(1, dtype=r.dtype, device=r.device)
    return torch.cat([r[:3], one, one, r[3:]])


def z_rms(base, Sx):
    """Stage 6: the root mean square of the vocabulary's standardized axis scores (one number per
    fold, cached on the fold's base)."""
    if getattr(base, "zrms", None) is None:
        base.zrms = float((((Sx - base.mu) / base.sd) ** 2).mean().sqrt().clamp(min=1e-6))
    return base.zrms


def weighted_average(P, tb, s, content, Z, layers, zrms=1.0):
    """Stage 6: every word's weight in its article's reading (one for all frames, softmax over the
    article's words) and the weighted article mean of the word frame scores."""
    torch = LA._torch()
    art = tb.unit_art[tb.unit]
    if "wordw" in layers:
        L = P["omega"][tb.id.clamp(max=P["omega"].shape[0] - 1)]
    elif "attnw" not in layers:
        L = torch.zeros(len(tb.kind), dtype=s.dtype, device=s.device)
    else:
        idx = torch.arange(len(tb.kind), device=s.device)
        start = torch.full((tb.n,), len(tb.kind), dtype=idx.dtype, device=s.device).scatter_reduce(0, art, idx, "amin")
        ntok = torch.zeros(tb.n, dtype=s.dtype, device=s.device).index_add(0, art, torch.ones_like(s[:, 0]))
        dec = ((idx - start[art]).to(s.dtype) * N_DECILES / ntok[art]).long().clamp(max=N_DECILES - 1)
        mval = torch.where(tb.kind == 1, P["mw"][tb.id.clamp(max=P["mw"].shape[0] - 1)], torch.zeros_like(P["mw"][:1]))
        F = torch.zeros(len(tb.kind), dtype=s.dtype, device=s.device)
        for i, o in enumerate(TA._offs()):
            same = TA._shift(tb.unit, o, -1) == tb.unit
            F = F + torch.where(same, TA._shift(mval, o), torch.zeros_like(F)) * P["rw"][i]
        # scaled dot product: q . z / (sqrt(p) * zrms), zrms = the root mean square of the
        # vocabulary's standardized axis scores (word scores are far wider than the article means
        # they are standardized by; unscaled, a tiny q makes the softmax collapse onto a few words)
        L = (Z @ P["q"]) / (zrms * Z.shape[1] ** 0.5) + P["posw"][dec] + F
    L = torch.where(content, L, torch.full_like(L, -1e9))
    mx = torch.full((tb.n,), -1e9, dtype=s.dtype, device=s.device).scatter_reduce(0, art, L, "amax")
    e = torch.exp(L - mx.detach()[art]) * content.to(s.dtype)
    den = torch.zeros(tb.n, dtype=s.dtype, device=s.device).index_add(0, art, e)
    w = e / den.clamp(min=1e-30)[art]
    if "mix" in layers:
        w = mixed_weights(P, tb, w, content, Z, zrms)
    score = torch.zeros((tb.n, s.shape[1]), dtype=s.dtype, device=s.device).index_add(0, art, w[:, None] * s)
    return score, w


def mixed_weights(P, tb, w, content, Z, zrms):
    """Stage 6b self-attention (stage 4b's mixing, scaled as stage 6): each content word t takes in
    part of its content-word neighbours s (offsets -4..+4, same unit): a_ts = softmax_s(q_t . k_s /
    sqrt(d) + pos_(t-s)), q = A_q z_t, k = A_k z_s, z = the word's standardized axis scores / zrms.
    x'_t = x_t + gamma (sum_s a_ts x_s - x_t); averaged with weights w this is the reweighting
    v_s = w_s (1 - gamma [s has neighbours]) + gamma sum_t w_t a_ts (still sums to 1 per article)."""
    torch = LA._torch()
    zn = Z / zrms
    q, k = zn @ P["mq"].T, zn @ P["mk"].T
    scores, valid = [], []
    for i, o in enumerate(TA._offs()):
        ok = (TA._shift(tb.unit, o, -1) == tb.unit) & content & (TA._shift(tb.kind, o, 1) == 0)
        sc = (q * TA._shift(k, o)).sum(1) / MIX_DK ** 0.5 + P["mpos"][i]
        scores.append(torch.where(ok, sc, torch.full_like(sc, -1e9)))
        valid.append(ok)
    valid = torch.stack(valid, 1)
    anyv = valid.any(1).to(w.dtype)
    A = torch.softmax(torch.stack(scores, 1), 1) * valid
    recv = torch.zeros_like(w)
    for i, o in enumerate(TA._offs()):
        recv = recv + TA._shift(A[:, i] * w, -o)       # what token t+o receives from t, weighted by w_t
    return w * (1 - P["mgamma"] * anyv) + P["mgamma"] * recv


def article_logits(P, tb, Sx, base, layers, buckets_t, details=False):
    torch = LA._torch()
    if "wordw" in layers or "attnw" in layers or "mix" in layers:  # stage 6 / 6b
        s, content, Z = word_scores(P, tb, Sx, base, layers, return_z=True)
        score, w = weighted_average(P, tb, s, content, Z, layers, z_rms(base, Sx))
        if details == "score":
            return score
        logit = base.alpha[None, :] * score + base.b[None, :]
        if details:
            return logit, {"s": s, "content": content, "A": None, "w_word": w[:, None].expand(-1, s.shape[1])}
        return logit
    s, content = word_scores(P, tb, Sx, base, layers)
    if "ffn" in layers:
        h = torch.relu(s - P["theta"][None, :])
        C = base.C if "pat" not in layers else base.C + (base.EV * P["d"][None, :]) @ base.EV.T
        if "ppat" in layers:
            C = C + P["c"] @ base.EVn.T
        s = s + (h * P["beta"][None, :]) @ C.T               # s'_tg = s_tg + sum_f beta_f h_tf C_gf
    K = s.shape[1]
    cw = content.to(s.dtype)
    nu = torch.zeros(tb.n_units, dtype=s.dtype, device=s.device).index_add(0, tb.unit, cw)
    su = torch.zeros((tb.n_units, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit, s * cw[:, None])
    um = su / nu.clamp(min=1)[:, None]                         # unit mean of word frame scores
    if "word" in layers:
        L = P["tau_w"][None, :] * s
        L = torch.where(content[:, None], L, torch.full_like(L, -1e9))
        mx = torch.full((tb.n_units, K), -1e9, dtype=s.dtype, device=s.device).scatter_reduce(
            0, tb.unit[:, None].expand_as(L), L, "amax")
        e = torch.exp(L - mx.detach()[tb.unit]) * cw[:, None]
        den = torch.zeros((tb.n_units, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit, e)
        att = torch.zeros((tb.n_units, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit, e * s)
        att = att / den.clamp(min=1e-12)
        uu = um + P["g_w"][None, :] * (att - um)
        w_tok = (1 - P["g_w"][None, :]) * (cw / nu.clamp(min=1)[tb.unit])[:, None] \
            + P["g_w"][None, :] * e / den.clamp(min=1e-12)[tb.unit]
    else:
        uu = um
        w_tok = (cw / nu.clamp(min=1)[tb.unit])[:, None].expand(-1, K)
    na = torch.zeros(tb.n, dtype=s.dtype, device=s.device).index_add(0, tb.unit_art, nu)
    base_score = torch.zeros((tb.n, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit_art, uu * nu[:, None])
    base_score = base_score / na.clamp(min=1)[:, None]
    A = None
    if "sent" in layers or "pos" in layers:
        L = torch.zeros_like(uu)
        if "sent" in layers:
            L = L + P["tau_s"][None, :] * uu
        if "pos" in layers:
            L = L + P["pos"][buckets_t]                       # pos: buckets x frames
        mx = torch.full((tb.n, K), -1e9, dtype=s.dtype, device=s.device).scatter_reduce(
            0, tb.unit_art[:, None].expand_as(L), L, "amax")
        e = torch.exp(L - mx.detach()[tb.unit_art])
        den = torch.zeros((tb.n, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit_art, e)
        A = e / den[tb.unit_art]
        pooled = torch.zeros((tb.n, K), dtype=s.dtype, device=s.device).index_add(0, tb.unit_art, A * uu)
        score = base_score + P["g_s"][None, :] * (pooled - base_score)
        v_unit = (1 - P["g_s"][None, :]) * (nu / na.clamp(min=1)[tb.unit_art])[:, None] + P["g_s"][None, :] * A
    else:
        score = base_score
        v_unit = (nu / na.clamp(min=1)[tb.unit_art])[:, None].expand(-1, K)
    if details == "score":
        return score
    logit = base.alpha[None, :] * score + base.b[None, :]
    if "inter" in layers:
        p = torch.sigmoid(logit)
        M = P["M"] * (1 - torch.eye(K, dtype=s.dtype, device=s.device))
        logit = logit + p @ M.T
    if details:
        # every word's weight in its article's reading, per frame (sums to 1 per article and frame)
        return logit, {"s": s, "content": content, "A": A, "w_word": w_tok * v_unit[tb.unit]}
    return logit


def init_params(layers, n_mod, p, K, theta0, tau_w0, tau_s0, dev):
    torch = LA._torch()
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)   # noqa: E731
    P = {}
    if "mod" in layers:
        P["m"] = torch.zeros(n_mod, device=dev)
        P["r_far"] = t([0.125, 0.25, 0.5, 0.5, 0.25, 0.125])       # offsets -4, -3, -2, +2, +3, +4
        P["v"] = torch.zeros(p, device=dev)
    if "ffn" in layers:
        P["theta"], P["beta"] = t(theta0), torch.zeros(K, device=dev)
    if "word" in layers:
        P["tau_w"], P["g_w"] = t(tau_w0), torch.zeros(K, device=dev)
    if "sent" in layers or "pos" in layers:
        P["g_s"] = torch.zeros(K, device=dev)
    if "sent" in layers:
        P["tau_s"] = t(tau_s0)
    if "pos" in layers:
        P["pos"] = torch.zeros((N_BUCKETS, K), device=dev)
    if "inter" in layers:
        P["M"] = torch.zeros((K, K), device=dev)
    if "pat" in layers:
        P["d"] = torch.zeros(min(K_PATTERNS, p), device=dev)
    if "ppat" in layers:
        P["c"] = torch.zeros((K, min(K_PATTERNS, p)), device=dev)
    if "wordw" in layers:
        P["omega"] = torch.zeros(N_VOCAB, device=dev)
    if "mix" in layers:
        g = torch.Generator(device="cpu").manual_seed(42)
        P["mq"] = (0.01 * torch.randn(MIX_DK, p, generator=g)).to(dev)
        P["mk"] = (0.01 * torch.randn(MIX_DK, p, generator=g)).to(dev)
        P["mpos"] = torch.zeros(len(TA._offs()), device=dev)
        P["mgamma"] = torch.zeros((), device=dev)
    if "attnw" in layers:
        P["q"] = torch.zeros(p, device=dev)
        P["posw"] = torch.zeros(N_DECILES, device=dev)
        P["mw"] = torch.zeros(n_mod, device=dev)
        P["rw"] = t([0.125, 0.25, 0.5, 1.0, 1.0, 0.5, 0.25, 0.125])     # offsets -4..-1, +1..+4
    return P


DECAYED = ("m", "beta", "g_w", "g_s", "pos", "M", "d", "c", "omega", "q", "posw", "mw", "mq", "mk", "mpos")


def _batches(T, unit_art, arts, Y, dev, size, rng=None):
    torch = LA._torch()
    for tb in TA.batches(T, unit_art, arts, Y, dev, size, rng):
        tb.buckets = torch.from_numpy(T["bucket"][tb.unit_global]).to(dev)
        yield tb


def train(T, unit_art, fit, hold, Y, Sx, base, ok, layers, lam, inits, n_mod, seed, dev, frozen=None,
          new_layers=None, start=None):
    """frozen: trained parameters of a parent arm, kept fixed; only new_layers' parameters learn.
    start: values to start the learned parameters from (stage 5b's warm start)."""
    torch = LA._torch()
    from steps.s6_frame_model.frames import mean_auc
    P = init_params(new_layers if frozen is not None else layers, n_mod, Sx.shape[1], len(ok), *inits, dev)
    for k, v in (start or {}).items():
        if k in P:
            P[k] = torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev).clone()
    trainable = list(P)
    for v in P.values():
        v.requires_grad_(True)
    if frozen is not None:
        P.update({k: v.detach().clone() for k, v in frozen.items()})
    okm = torch.from_numpy(ok.astype(np.float32)).to(dev)

    def bce(tb, lg):
        l = torch.nn.functional.binary_cross_entropy_with_logits(lg, tb.Y, reduction="none")
        return (l * okm).sum() / (tb.n * okm.sum())

    def held(params):
        tot, n, S = 0.0, 0, []
        with torch.no_grad():
            for tb in _batches(T, unit_art, hold, Y, dev, BATCH_ARTICLES):
                lg = article_logits(params, tb, Sx, base, layers, tb.buckets)
                tot += float(bce(tb, lg)) * tb.n
                n += tb.n
                S.append(lg.cpu().numpy())
        return tot / n, np.vstack(S)

    snap = lambda: {k: v.detach().clone() for k, v in P.items()}   # noqa: E731
    best_loss, S_hold = held(P)
    start_loss, best, best_epoch, since, epoch = best_loss, snap(), 0, 0, 0
    if trainable:
        opt = torch.optim.Adam([P[k] for k in trainable], lr=LR)
        rng = np.random.default_rng(seed)
        for epoch in range(1, MAX_EPOCHS + 1):
            for tb in _batches(T, unit_art, fit, Y, dev, BATCH_ARTICLES, rng):
                opt.zero_grad()
                loss = bce(tb, article_logits(P, tb, Sx, base, layers, tb.buckets))
                reg = sum((P[k] ** 2).sum() for k in DECAYED if k in trainable)
                (loss + lam * reg).backward()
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
    rec = {"lam": lam, "epochs_run": epoch, "best_epoch": best_epoch, "hold_loss_start": start_loss,
           "hold_loss_best": best_loss, "hold_auc": mean_auc(Y[hold].astype(int), S_hold)}
    return best, S_hold, rec


def predict(P, T, unit_art, arts, Y, Sx, base, ok, layers, dev):
    torch = LA._torch()
    S = []
    with torch.no_grad():
        for tb in _batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            S.append(article_logits(P, tb, Sx, base, layers, tb.buckets).cpu().numpy())
    S = np.vstack(S).astype(np.float64)
    S[:, ~ok] = np.nan
    return S


# ------------------------------------------------- stage 5b: refit main to the readings ----
REFIT_ROUNDS = 0          # set by --refit-rounds (stage 5b)
REFIT_PARENT = "block_sent_wp"
REFIT_TOP = "all_wp"


def readings(P, T, unit_art, arts, Y, Sx, base, layers, dev):
    """Every article's reading per frame: the average of its words' standardized axis scores
    after the modifiers (not the feed-forward block), each word weighted by its word-attention
    weight times its unit's sentence-attention weight (with the residual gates). articles x frames
    x axes, float32."""
    torch = LA._torch()
    out = []
    with torch.no_grad():
        for tb in _batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            _, det = article_logits(P, tb, Sx, base, layers, tb.buckets, details=True)
            _, content, Z = word_scores(P, tb, Sx, base, layers, return_z=True)
            w = det["w_word"] * content.to(Z.dtype)[:, None]
            art = tb.unit_art[tb.unit]
            R = torch.zeros((tb.n, w.shape[1], Z.shape[1]), dtype=Z.dtype, device=Z.device)
            for k in range(w.shape[1]):
                R[:, k, :] = torch.zeros((tb.n, Z.shape[1]), dtype=Z.dtype, device=Z.device).index_add(
                    0, art, w[:, k:k + 1] * Z)
            out.append(R.cpu().numpy())
    return np.concatenate(out)


def refit_main(R, Y, groups, s):
    """Main refitted in closed form on the readings: per frame f, S6's Projection on frame f's
    readings gives the essence (S6's essence setting, topic groups included) and the residual
    covariance; one Sigma shared by all frames (the mean of the frames' covariances). Returns frame
    weights W and essences E on the readings' axes (main's standardized axes) and ok."""
    from steps.s6_frame_model.frames import make_projection
    K, p = R.shape[1], R.shape[2]
    E_std, sds, covs, ok = np.zeros((K, p)), np.zeros((K, p)), [], np.zeros(K, dtype=bool)
    for k in range(K):
        pk = make_projection(s).fit(R[:, k, :].astype(np.float64), Y, s["min_articles"], groups)
        E_std[k], sds[k], ok[k] = pk.E[k], pk.sd, pk.ok[k]
        covs.append(np.linalg.inv(pk.precision))
    Pshared = np.linalg.inv(np.mean(covs, axis=0))
    W = (E_std @ Pshared) / sds                  # per unit of the readings' (main's standardized) axes
    E = E_std * sds                               # essences in those units (for the feed-forward block)
    W[~ok], E[~ok] = 0.0, 0.0
    return W, E, ok


def rescale(P, T, unit_art, arts, Y, Sx, base, layers, dev):
    """alpha_f, b_f: a one-variable logistic fit of the model's frame score (before the rescale) on
    the training articles, as for main."""
    from sklearn.linear_model import LogisticRegression
    torch = LA._torch()
    S = []
    with torch.no_grad():
        for tb in _batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            S.append(article_logits(P, tb, Sx, base, [l for l in layers if l != "inter"], tb.buckets,
                                    details="score").cpu().numpy())
    S = np.vstack(S)
    alpha, b = np.ones(S.shape[1]), np.zeros(S.shape[1])
    for k in range(S.shape[1]):
        y = Y[arts, k]
        if base.ok[k] and 0 < y.sum() < len(y) and np.isfinite(S[:, k]).all():
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(S[:, [k]], y)
            alpha[k], b[k] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return alpha, b


def refit_rounds(D, s, T, unit_art, fit, hold, test_idx, m, base0, trained, info_parent, info_top, ok, Sx, n_mod,
                 inits, seed, dev, cutoffs, present):
    """Stage 5b: rounds of (readings -> refit main -> retrain the layers from where they were).
    Returns {f"refit{r}": (S_test, P_test, info)} and the essence moves per round."""
    Y = D["Y"]
    layers_p, layers_t = ARMS[REFIT_PARENT], ARMS[REFIT_TOP]
    Pp = {k: v.detach().clone() for k, v in trained[REFIT_PARENT].items()}
    base = base0
    sw_old = word_frame_scores(T, unit_art, fit, Y, Sx, base, dev).std(0)
    out, moves = {}, []
    E_main = np.where(m.ok[:, None], m.E, 0.0)
    for r in range(1, REFIT_ROUNDS + 1):
        R = readings(Pp, T, unit_art, fit, Y, Sx, base, layers_p, dev)
        W, E, ok_r = refit_main(R, Y[fit], D["groups"][fit], s)
        ok_r &= ok
        base = Base(m, np.ones(len(ok)), np.zeros(len(ok)), dev, W=W, E=E, ok=ok_r)
        sw = word_frame_scores(T, unit_art, fit, Y, Sx, base, dev)
        ratio = np.where(sw.std(0) > 0, sw.std(0) / np.where(sw_old > 0, sw_old, 1), 1.0)
        sw_old = sw.std(0)
        start = {k: v.cpu().numpy() for k, v in Pp.items()}
        if "theta" in start:
            start["theta"] = np.quantile(sw, THETA_Q, axis=0)
        for k in ("tau_w", "tau_s"):
            if k in start:
                start[k] = start[k] / ratio
        alpha, b = rescale(Pp, T, unit_art, fit, Y, Sx, base, layers_p, dev)
        base = Base(m, alpha, b, dev, W=W, E=E, ok=ok_r)
        Pp, S_hold, rec_p = train(T, unit_art, fit, hold, Y, Sx, base, ok_r, layers_p, info_parent["lam"], inits,
                                  n_mod, seed, dev, start=start)
        Pt, S_hold, rec_t = train(T, unit_art, fit, hold, Y, Sx, base, ok_r, layers_t, info_top["lam"], inits, n_mod,
                                  seed, dev, frozen=Pp, new_layers=STAGED[REFIT_TOP][1])
        cut = cutoffs(S_hold, Y[hold], s["threshold"], s["precision_target"], s["false_alarm"])
        cut_f1 = cutoffs(S_hold, Y[hold], "best_f1")
        S_te = predict(Pt, T, unit_art, test_idx, Y, Sx, base, ok_r, layers_t, dev)
        rec = dict(rec_t, round=r, parent_hold_auc=rec_p["hold_auc"])
        out[f"refit{r}"] = (S_te, present(S_te, cut), {"params": {k: v.cpu().numpy() for k, v in Pt.items()},
                                                      "lam": info_top["lam"], "records": [rec], "theta0": None,
                                                      "sw": None, "P_best_f1": present(S_te, cut_f1)})
        for k in range(len(ok)):
            if ok_r[k] and np.any(E_main[k]):
                moves.append({"round": r, "frame_index": k, "E": E[k], "E_main": E_main[k]})
    return out, moves


# ---------------------------------------------- stage 6: refit main on the weighted reading ----
def reading_one(P, T, unit_art, arts, Y, Sx, base, layers, dev):
    """Every article's weighted reading (one for all frames): sum_t w_t z_t (articles x axes)."""
    torch = LA._torch()
    out = []
    with torch.no_grad():
        for tb in _batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            s, content, Z = word_scores(P, tb, Sx, base, layers, return_z=True)
            _, w = weighted_average(P, tb, s, content, Z, layers, z_rms(base, Sx))
            art = tb.unit_art[tb.unit]
            R = torch.zeros((tb.n, Z.shape[1]), dtype=Z.dtype, device=Z.device).index_add(0, art, w[:, None] * Z)
            out.append(R.cpu().numpy())
    return np.concatenate(out)


def refit_weighted(D, st, pre, key, P_full, info_w, T, unit_art, Y, Sx, test_idx, n_mod, seed, dev, s, cutoffs,
                   present):
    """Stage 6 R-arms: weights learned on one half of the training articles read the other half;
    main (S6's essence, or "today" for t_) is refitted in closed form on those readings; the test
    articles are read with the weights learned on all training articles (P_full)."""
    from steps.s6_frame_model.frames import make_projection
    fit, hold, m, ok, base, inits = (st[k] for k in ("fit", "hold", "m", "ok", "base", "inits"))
    layers = ARMS[REFIT6[key]]
    s_var = dict(s, essence="today") if pre == "t_" else s
    rng = np.random.default_rng(seed + 7)
    perm = rng.permutation(fit)
    halves = [np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])]
    R, order = [], []
    for a, b in ((0, 1), (1, 0)):
        Ph, _, _ = train(T, unit_art, halves[a], hold, Y, Sx, base, ok, layers, info_w["lam"], inits, n_mod, seed, dev)
        R.append(reading_one(Ph, T, unit_art, halves[b], Y, Sx, base, layers, dev))
        order.append(halves[b])
    order = np.concatenate(order)
    R = np.vstack(R)[np.argsort(order)]                   # rows in the order of sorted fit
    fit_sorted = np.sort(order)
    proj = make_projection(s_var).fit(R.astype(np.float64), Y[fit_sorted], s["min_articles"], D["groups"][fit_sorted])
    W = proj.W / proj.sd
    E = proj.E * proj.sd
    ok_r = proj.ok & ok
    W[~ok_r], E[~ok_r] = 0.0, 0.0
    base1 = Base(m, np.ones(len(ok)), np.zeros(len(ok)), dev, W=W, E=E, ok=ok_r)
    alpha, b = rescale(P_full, T, unit_art, fit, Y, Sx, base1, layers, dev)
    base2 = Base(m, alpha, b, dev, W=W, E=E, ok=ok_r)
    S_hold = predict(P_full, T, unit_art, hold, Y, Sx, base2, ok_r, layers, dev)
    cut = cutoffs(S_hold, Y[hold], s["threshold"], s["precision_target"], s["false_alarm"])
    cut_f1 = cutoffs(S_hold, Y[hold], "best_f1")
    S_te = predict(P_full, T, unit_art, test_idx, Y, Sx, base2, ok_r, layers, dev)
    from steps.s6_frame_model.frames import mean_auc
    rec = {"lam": info_w["lam"], "hold_auc": mean_auc(Y[hold].astype(int), S_hold)}
    E_main = np.where(m.ok[:, None], m.E, 0.0)
    cos = [float(E[k] @ E_main[k] / (np.linalg.norm(E[k]) * np.linalg.norm(E_main[k]) + 1e-12))
           for k in range(len(ok)) if ok_r[k]]
    rec["essence_cos_to_main"] = float(np.mean(cos)) if cos else np.nan
    return S_te, present(S_te, cut), {"params": {k: v.cpu().numpy() for k, v in P_full.items()}, "lam": info_w["lam"],
                                      "records": [rec], "theta0": None, "sw": None, "P_best_f1": present(S_te, cut_f1),
                                      "V": None, "pattern_var": None, "m": None,
                                      "alpha": base2.alpha.cpu().numpy()}


# ---------------------------------------------------------------------------- one fold ----
def word_frame_scores(T, unit_art, arts, Y, Sx, base, dev):
    """Main's word frame scores of the content words of these articles (tokens x frames)."""
    torch = LA._torch()
    out = []
    with torch.no_grad():
        for tb in _batches(T, unit_art, arts, Y, dev, BATCH_ARTICLES):
            s, content = word_scores({}, tb, Sx, base, ())
            out.append(s[content].cpu().numpy())
    return np.vstack(out)


def run_arms(D, s, T, unit_art, unit_data, train_idx, test_idx, seed, Sx, n_mod, arms):
    from steps.s6_frame_model.frames import cutoffs, present
    dev = LA.DEVICE
    Y = D["Y"]
    setups = {}

    def setup(prefix):
        """Main on this split (S6's essence, or "today" for prefix t_), rescaled, and the starts."""
        if prefix in setups:
            return setups[prefix]
        s_var = dict(s, essence="today") if prefix == "t_" else s
        fit, hold, m, W0, b0, Q0 = TA.setup_fold(D, s_var, train_idx, seed, unit_data)
        ok = m.ok.copy()
        alpha0, b_art, _, _, _ = LA.init_params(None, None, Y[fit], m.W, ok, False, m.score(D["Xa"][fit]))
        base = Base(m, LA._ratio(alpha0, m.W), b_art, dev)
        sw = word_frame_scores(T, unit_art, fit, Y, Sx, base, dev)
        spread_w = sw.std(0)
        spread_w[~(spread_w > 0)] = 1.0
        Zu_raw, ua, Pu = unit_data
        _, _, _, c, spread_u = LA.init_params(LA.score_rows(m, Zu_raw), Pu[fit], Y[fit], m.W, ok, True)
        setups[prefix] = dict(fit=fit, hold=hold, m=m, ok=ok, base=base, sw=sw,
                              inits=(np.quantile(sw, THETA_Q, axis=0), 1.0 / spread_w, c / spread_u))
        return setups[prefix]

    st = setup("")
    fit, hold, m, ok, base, sw, inits = (st[k] for k in ("fit", "hold", "m", "ok", "base", "sw", "inits"))
    theta0 = inits[0]
    out, trained = {}, {}
    order = []
    for arm in arms:                                  # a staged arm needs its parent first
        pre, key = ("t_", arm[2:]) if arm.startswith("t_") else ("", arm)
        if key in STAGED and pre + STAGED[key][0] not in order:
            order.append(pre + STAGED[key][0])
        if key in REFIT6 and pre + REFIT6[key] not in order:
            order.append(pre + REFIT6[key])
        if arm not in order:
            order.append(arm)
    for arm in order:
        pre, key = ("t_", arm[2:]) if arm.startswith("t_") else ("", arm)
        if key in REFIT6:                              # stage 6: refit main on the weighted readings
            out[arm] = refit_weighted(D, setup(pre), pre, key, trained[pre + REFIT6[key]], out[pre + REFIT6[key]][2],
                                      T, unit_art, Y, Sx, test_idx, n_mod, seed, dev, s, cutoffs, present)
            continue
        layers = ARMS[key]
        stv = setup(pre)
        fit, hold, m, ok, base, sw, inits = (stv[k] for k in ("fit", "hold", "m", "ok", "base", "sw", "inits"))
        theta0 = inits[0]
        frozen, new = (trained[pre + STAGED[key][0]], STAGED[key][1]) if key in STAGED else (None, None)
        best, recs = None, []
        for lam in (LAMBDAS if layers else [0.0]):
            P, S_hold, rec = train(T, unit_art, fit, hold, Y, Sx, base, ok, layers, lam, inits, n_mod, seed, dev,
                                   frozen=frozen, new_layers=new)
            recs.append(rec)
            if best is None or rec["hold_auc"] > best[2]["hold_auc"]:
                best = (P, S_hold, rec)
        P, S_hold, rec = best
        trained[arm] = P
        cut = cutoffs(S_hold, Y[hold], s["threshold"], s["precision_target"], s["false_alarm"])
        cut_f1 = cutoffs(S_hold, Y[hold], "best_f1")
        S_te = predict(P, T, unit_art, test_idx, Y, Sx, base, ok, layers, dev)
        out[arm] = (S_te, present(S_te, cut), {"params": {k: v.cpu().numpy() for k, v in P.items()},
                                               "lam": rec["lam"], "records": recs, "theta0": theta0,
                                               "sw": sw if key in ("ffn", "all", "all_wp") else None,
                                               "P_best_f1": present(S_te, cut_f1),
                                               "V": stv["base"].V_np if ("pat" in layers or "ppat" in layers) else None,
                                               "pattern_var": stv["base"].pattern_var
                                               if ("pat" in layers or "ppat" in layers) else None,
                                               "m": m if ("pat" in layers or "ppat" in layers) else None,
                                               "alpha": stv["base"].alpha.cpu().numpy()})
    st = setup("")
    fit, hold, m, ok, base, sw, inits = (st[k] for k in ("fit", "hold", "m", "ok", "base", "sw", "inits"))
    moves = []
    if REFIT_ROUNDS and REFIT_PARENT in trained and REFIT_TOP in trained:
        got, moves = refit_rounds(D, s, T, unit_art, fit, hold, test_idx, m, base, trained, out[REFIT_PARENT][2],
                                  out[REFIT_TOP][2], ok, Sx, n_mod, inits, seed, dev, cutoffs, present)
        out.update(got)
    out["_moves"] = moves
    return out, base


# -------------------------------------------------------------------------------- run ----
def run(cfg, n_folds=None, seeds=(1, 2, 3), arms=tuple(DEFAULT_ARMS), transfer=True, n_boot=200,
        out_name="residual_layers"):
    from steps.s6_frame_model.frames import FRAMES, evaluate, settings
    LA._torch()
    s = settings(cfg)
    t0 = time.time()
    D = prepare(cfg, s, "news")
    if AXIS_SET:
        from steps.s6_frame_model.experiments import negation_axes as NA
        NA.extend(D, *NA.load(cfg), AXIS_SET, log)
    folds = make_folds(D, s)
    if n_folds:
        folds = folds[:n_folds]
    U = LA.build_units(D, [("min20", 20)])
    unit_data = U["min20"]
    unit_art = unit_data[1]
    modifiers = TA.read_modifiers(cfg, D["tokens"], D["vocab"])
    global N_VOCAB
    N_VOCAB = len(D["vocab"])
    unit_art_tok = unit_art
    if ARTICLE_UNITS:        # stage 6b: the token windows run over whole articles
        unit_art_tok = np.arange(len(D["tokens"]))
        T = TA.build_tokens(D["tokens"], unit_art_tok, [(0, len(t)) for t in D["tokens"]], D["vocab"], modifiers)
    else:
        T = TA.build_tokens(D["tokens"], unit_art, D["ranges"]["min20"], D["vocab"], modifiers)
    T["bucket"] = position_buckets(unit_art_tok)
    torch = LA._torch()
    Sx = torch.tensor(np.asarray(D["S"][:, D["cols"]], dtype=np.float32), device=LA.DEVICE)
    out_dir = cfg.step_dir("frames", dataset="news") / "experiments" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    axis_names = np.array(D["axes"]["axis_id"])[D["cols"]]
    vocab_inv = {i: w for w, i in D["vocab"].items()}
    test_all = np.concatenate([f["test"] for f in folds])
    Y = D["Y"][test_all]
    K = Y.shape[1]
    log.info("stage 5: %d units, %d modifier words, arms %s", len(unit_art), len(modifiers), ", ".join(arms))

    res = {}
    r = evaluate_unit(D, s, folds, None, None, None, ["article"])
    res[("today", 0)] = r["article"][1:3]
    r = evaluate_unit(D, s, folds, unit_data[0], unit_data[2], unit_art, ["soft"])
    res[("stage1", 0)] = r["soft"][1:3]
    train_rows, layer_rows, mods, axp, inter, ffnw, moves, acc_f1, pats, w6 = [], [], [], [], [], [], [], {}, [], []
    for seed in seeds:
        acc = {}
        for fi, f in enumerate(folds):
            t1 = time.time()
            ref = LA.run_learned(D, s, f["train"], f["test"], s["seed"] + seed, U)
            got, base = run_arms(D, s, T, unit_art_tok, unit_data, f["train"], f["test"], s["seed"] + seed, Sx,
                                 len(modifiers), arms)
            moves += [dict(mv, seed=seed, fold=fi + 1) for mv in got.pop("_moves")]
            got["stage3"] = ref["learned_min20"]
            for arm, (S_te, P_te, info) in got.items():
                acc.setdefault(arm, ([], []))
                acc[arm][0].append(S_te)
                acc[arm][1].append(P_te)
                if arm == "stage3":
                    continue
                acc_f1.setdefault((arm, seed), []).append(info["P_best_f1"])
                for rec in info["records"]:
                    train_rows.append({"seed": seed, "fold": fi + 1, "arm": arm, "chosen": rec["lam"] == info["lam"], **rec})
                pr6 = info["params"]
                if "omega" in pr6 or "q" in pr6 or "mgamma" in pr6:
                    w6.append({"arm": arm, "seed": seed, "fold": fi + 1, **{k: pr6[k] for k in
                                                                         ("omega", "q", "posw", "mw", "rw", "mgamma", "mpos")
                                                                         if k in pr6}})
                if info.get("V") is not None:
                    pats.append({"arm": arm, "seed": seed, "fold": fi + 1, "V": info["V"], "var": info["pattern_var"],
                                 "d": info["params"].get("d"), "c": info["params"].get("c"), "alpha": info["alpha"],
                                 "m": info["m"], "test": f["test"], "train": f["train"]})
                if arm not in ARMS:
                    continue
                layer_rows += layer_summary(arm, seed, fi + 1, info, FRAMES)
                pr = info["params"]
                if "m" in pr:
                    mods.append({"arm": arm, "m": pr["m"], "r": pr["r_far"]})
                    axp.append({"arm": arm, "u": 1 / (1 + np.exp(-pr["v"]))})
                if "M" in pr:
                    inter.append({"arm": arm, "M": pr["M"] * (1 - np.eye(K))})
                if "beta" in pr and info["sw"] is not None and seed == seeds[0] and fi == 0:
                    ffnw += ffn_words(arm, T, unit_art, f["train"], pr, D, vocab_inv, FRAMES, base, Sx)
            log.info("seed %d fold %d/%d (%.1f min): %s", seed, fi + 1, len(folds), (time.time() - t1) / 60,
                     ", ".join(f"{a} lam {i['lam']}" for a, (_, _, i) in got.items() if a in ARMS and ARMS[a]))
            for a in [a for a in got if a.startswith("refit")]:
                rr = got[a][2]["records"][0]
                log.info("  %s: held-out AUC %.4f (block %.4f)", a, rr["hold_auc"], rr["parent_hold_auc"])
        for arm, (Ss, Ps) in acc.items():
            res[(arm, seed)] = (np.vstack(Ss), np.vstack(Ps))

    rows, prs = [], []
    for (arm, seed), (S_, P_) in res.items():
        for k, rr in enumerate(evaluate(Y, S_, P_, np.random.default_rng(s["seed"]), n_boot)):
            rows.append({"arm": arm, "seed": seed, "frame": FRAMES[k] if k < K else "ALL", **rr})
        a = rows[-1]
        log.info("%-10s seed %d: mean AUC %.4f [%.4f, %.4f], micro-F1 %.4f", arm, seed, a["auc"], a["auc_low"],
                 a["auc_high"], a["f1"])
        bases = []
        key = arm[2:] if arm.startswith("t_") else arm
        pre6 = "t_" if arm.startswith("t_") else ""
        if ARTICLE_UNITS and key in STAGE6B_ARMS and key != "main":                         # stage 6b
            bases = ["main", "stage3"] + (["wordw"] if key.startswith("wordw_") else []) + \
                (["wordw_mod", "wordw_mix"] if key == "wordw_mod_mix" else [])
            key = None
        elif key in ("wordw", "attnw", "Rwordw", "Rattnw", "wordw_ppat", "attnw_ppat") or \
                (key == "ppat" and any(k[0].endswith("wordw") for k in res)):              # stage 6
            bases = [pre6 + "main", "stage3"]
            if key.startswith("R"):
                bases.append(pre6 + key[1:])
            if key.endswith("_ppat"):
                bases += [pre6 + key[:-5], pre6 + "ppat"]
            if pre6:
                bases.append(key)
            key = None
        if key is None:
            pass
        elif key in ("pat", "all_wp", "all_wp_pat", "ppat", "all_wp_ppat") and any(k[0] == "t_main" for k in res):
            pre = "t_" if arm.startswith("t_") else ""     # stages 5c and 5d
            bases = [pre + "main", "stage3"]
            if key.endswith("_pat"):
                bases.append(pre + key[:-4])               # the learned weight
            if key.endswith("_ppat"):
                bases += [pre + key[:-5], key[:-5]]        # the per-frame pattern weights; blend without them
            if pre:
                bases.append(key)                          # the essence without topic
        elif arm == "t_main":
            bases = ["main"]
        elif arm.startswith("refit"):
            bases = ["main", "stage3", REFIT_TOP] + ([f"refit{int(arm[5:]) - 1}"] if arm != "refit1" else [])
        elif arm in ARMS and arm != "main":
            bases = ["main", "stage3"]
            prev = PREVIOUS.get(arm)
            if prev in ARMS and (prev, seed) in res:
                bases.append(prev)
        elif arm == "stage3":
            bases = ["main"]
        for b in dict.fromkeys(bases):                   # each comparison once
            if (b, seed) not in res:
                continue
            Sb, Pb = res[(b, seed)]
            prs.append({"arm": arm, "seed": seed, "against": b,
                        **LA.paired(Y, S_, P_, Sb, Pb, np.random.default_rng(s["seed"]), n_boot)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
    allr = df[df["frame"] == "ALL"]
    allr.round(4).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    mean = allr.groupby("arm", as_index=False)[["auc", "f1", "precision", "recall"]].agg(["mean", "min", "max"])
    mean.columns = ["_".join(c).strip("_") for c in mean.columns.to_flat_index()]
    mean.round(4).to_csv(out_dir / "summary_seeds.csv", index=False, encoding="utf-8-sig")
    pr = pd.DataFrame(prs)
    pr.round(4).to_csv(out_dir / "paired.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(train_rows).round(5).to_csv(out_dir / "training.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(layer_rows).round(4).to_csv(out_dir / "layers.csv", index=False, encoding="utf-8-sig")
    reports(mods, axp, inter, ffnw, modifiers, T, axis_names, D, FRAMES, out_dir)
    cutoff_report(res, acc_f1, Y, FRAMES, out_dir)
    if pats:
        pattern_report(pats, D, axis_names, FRAMES, out_dir)
    if w6:
        weighting_report(w6, D, T, modifiers, axis_names, out_dir)
    if moves:
        essence_moves(moves, axis_names, FRAMES, out_dir)
    np.savez_compressed(out_dir / "scores.npz", Y=Y, **{f"{a}__{sd}__S": v[0] for (a, sd), v in res.items()},
                        **{f"{a}__{sd}__P": v[1] for (a, sd), v in res.items()})
    for _, p in pr.iterrows():
        log.info("paired %-10s seed %d vs %-10s AUC %+.4f [%+.4f, %+.4f], F1 %+.4f [%+.4f, %+.4f]", p["arm"], p["seed"],
                 p["against"], p["d_auc"], p["d_auc_low"], p["d_auc_high"], p["d_f1"], p["d_f1_low"], p["d_f1_high"])
    if transfer:
        transfer_to_cook(cfg, s, D, U, modifiers, Sx, seeds[0], arms, out_dir)
    log.info("all done in %.1f min; results in %s", (time.time() - t0) / 60, out_dir)
    return df


def layer_summary(arm, seed, fold, info, frames):
    P, rows = info["params"], []
    for k, f in enumerate(frames):
        r = {"arm": arm, "seed": seed, "fold": fold, "frame": f}
        if "theta" in P:
            r.update({"theta": P["theta"][k], "theta_start": info["theta0"][k], "beta": P["beta"][k]})
            if info["sw"] is not None:
                r["theta_percentile"] = float((info["sw"][:, k] < P["theta"][k]).mean())
        if "tau_w" in P:
            r.update({"tau_w": P["tau_w"][k], "g_w": P["g_w"][k]})
        if "g_s" in P:
            r["g_s"] = P["g_s"][k]
        if "tau_s" in P:
            r["tau_s"] = P["tau_s"][k]
        if "pos" in P:
            r.update({f"pos_{n}": P["pos"][j, k] for j, n in
                      enumerate(["first", "second", "third", "4_6", "7_12", "13on", "last"])})
        rows.append(r)
    return rows


def ffn_words(arm, T, unit_art, arts, P, D, vocab_inv, frames, base, Sx, n=15):
    """The words that cross each frame's threshold most often in the training articles."""
    torch = LA._torch()
    dev = LA.DEVICE
    counts = {}
    with torch.no_grad():
        theta = torch.tensor(P["theta"], device=dev)
        for tb in _batches(T, unit_art, arts, D["Y"], dev, BATCH_ARTICLES):
            s, content = word_scores({}, tb, Sx, base, ())
            hit = (s > theta[None, :]) & content[:, None]
            ids = tb.id.cpu().numpy()
            hn = hit.cpu().numpy()
            for k in range(hn.shape[1]):
                for w in ids[hn[:, k]]:
                    counts[(k, w)] = counts.get((k, w), 0) + 1
    rows = []
    for k, f in enumerate(frames):
        items = sorted(((c, w) for (kk, w), c in counts.items() if kk == k), reverse=True)[:n]
        for rank, (c, w) in enumerate(items, 1):
            rows.append({"arm": arm, "frame": f, "rank": rank, "word": vocab_inv[w], "times_over": c,
                         "beta": float(P["beta"][k])})
    return rows


def reports(mods, axp, inter, ffnw, modifiers, T, axis_names, D, frames, out_dir):
    freq = np.bincount(T["id"][T["kind"] == 1], minlength=len(modifiers))
    rows = []
    for arm in sorted({r["arm"] for r in mods}):
        M = np.array([r["m"] for r in mods if r["arm"] == arm])
        for j, w in enumerate(modifiers):
            rows.append({"arm": arm, "word": w, "tokens": int(freq[j]), "effect_on_next_word": M[:, j].mean(),
                         "sd": M[:, j].std(), "runs": len(M)})
    if rows:
        md = pd.DataFrame(rows).sort_values(["arm", "effect_on_next_word"])
        md.round(4).to_csv(out_dir / "modifiers.csv", index=False, encoding="utf-8-sig")
        for arm, g in md[md["tokens"] >= 1000].groupby("arm"):
            log.info("%s modifiers: damp %s; amplify %s", arm,
                     ", ".join(f"{w} {v:+.2f}" for w, v in zip(g["word"][:6], g["effect_on_next_word"][:6])),
                     ", ".join(f"{w} {v:+.2f}" for w, v in zip(g["word"][::-1][:6], g["effect_on_next_word"][::-1][:6])))
    ax = []
    for arm in sorted({r["arm"] for r in axp}):
        Uu = np.array([r["u"] for r in axp if r["arm"] == arm])
        ax += [{"arm": arm, "axis": a, "u_mean": Uu[:, j].mean(), "u_sd": Uu[:, j].std()} for j, a in enumerate(axis_names)]
    if ax:
        pd.DataFrame(ax).sort_values(["arm", "u_mean"], ascending=[True, False]).round(4).to_csv(
            out_dir / "axis_profile.csv", index=False, encoding="utf-8-sig")
    if inter:
        Y = D["Y"]
        co = (Y.T @ Y) / np.maximum(Y.sum(0)[None, :], 1)        # P(g | f): row g, column f
        rows = []
        for arm in sorted({r["arm"] for r in inter}):
            M = np.mean([r["M"] for r in inter if r["arm"] == arm], axis=0)
            for g, fg in enumerate(frames):
                for f, ff in enumerate(frames):
                    if f != g:
                        rows.append({"arm": arm, "frame": fg, "from_frame": ff, "M": M[g, f],
                                     "labels_p_frame_given_from": co[g, f], "labels_p_frame": Y[:, g].mean()})
        pd.DataFrame(rows).round(4).to_csv(out_dir / "interaction.csv", index=False, encoding="utf-8-sig")
    if ffnw:
        pd.DataFrame(ffnw).to_csv(out_dir / "ffn_words.csv", index=False, encoding="utf-8-sig")


def cutoff_report(res, acc_f1, Y, frames, out_dir):
    """F1 with the share rule (as everywhere) and with best-F1 cut-offs, per arm and seed (ALL and
    per frame); AUC does not depend on the cut-offs."""
    from steps.s6_frame_model.frames import f1_score
    rows = []
    for (arm, seed), Ps in acc_f1.items():
        Pb = np.vstack(Ps)
        Psh = res[(arm, seed)][1]
        rows.append({"arm": arm, "seed": seed, "frame": "ALL", "f1_share": f1_score(Psh, Y), "f1_best_f1": f1_score(Pb, Y)})
        for k, f in enumerate(frames):
            rows.append({"arm": arm, "seed": seed, "frame": f, "f1_share": f1_score(Psh[:, k], Y[:, k]),
                         "f1_best_f1": f1_score(Pb[:, k], Y[:, k])})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(out_dir / "cutoffs.csv", index=False, encoding="utf-8-sig")
    g = df[df["frame"] == "ALL"].groupby("arm")[["f1_share", "f1_best_f1"]].mean()
    for arm, r in g.iterrows():
        log.info("cut-offs %-14s F1 share %.4f, best-F1 %.4f", arm, r["f1_share"], r["f1_best_f1"])


def pattern_report(pats, D, axis_names, frames, out_dir, n_axes=6):
    """Stages 5c and 5d. Patterns are matched across runs to the first run's patterns (largest
    absolute cosine, sign aligned). pattern_d.csv: the shared scaling d per run (5c).
    pattern_c.csv: every frame's weight per pattern (5d), also in log-odds per standard deviation of
    the pattern score (c x the frame's rescale alpha). patterns.csv: what each pattern is: share of
    Sigma's variance; strongest axes at each pole; how much of its article scores (training
    articles of the first run) S3's CAP topics explain (R2), how much outlets add on top, and the
    rest (tone, genre, style); its top topics, outlets and frame labels by correlation; mean d.
    frame_patterns.csv (5d): each frame's strongest pattern weights with those descriptions."""
    ref = pats[0]["V"]
    drows, crows = [], []
    for p in pats:
        cos = np.abs(ref.T @ p["V"])                     # reference x run
        j = cos.argmax(1)
        sign = np.sign(np.sum(ref * p["V"][:, j], axis=0))
        for i in range(ref.shape[1]):
            base_row = {"arm": p["arm"], "seed": p["seed"], "fold": p["fold"], "pattern": i + 1,
                        "matched_cos": float(cos[i, j[i]])}
            if p["d"] is not None:
                drows.append(dict(base_row, d=float(p["d"][j[i]])))
            if p["c"] is not None:
                for k, f in enumerate(frames):
                    c = float(p["c"][k, j[i]] * sign[i])
                    crows.append(dict(base_row, frame=f, c=c, c_logodds=c * float(p["alpha"][k])))
    dd = pd.DataFrame(drows)
    if len(dd):
        dd.round(4).to_csv(out_dir / "pattern_d.csv", index=False, encoding="utf-8-sig")
    cc = pd.DataFrame(crows)
    if len(cc):
        cc.round(4).to_csv(out_dir / "pattern_c.csv", index=False, encoding="utf-8-sig")
    p0 = pats[0]
    m, V = p0["m"], ref
    tr = np.asarray(p0["train"])
    Zp = ((D["Xa"][tr] - m.mu) / m.sd) @ V                 # training articles x patterns
    G, gn = D["groups"][tr], D.get("group_names", [f"g{j}" for j in range(D["groups"].shape[1])])
    outlets = np.asarray(D["docs"]["outlet"])[tr] if "docs" in D else np.full(len(tr), "unknown")
    O = (outlets[:, None] == np.unique(outlets)[None, :]).astype(float)
    Yt = D["Y"][tr]
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan   # noqa: E731

    def r2(y, X):
        X1 = np.c_[np.ones(len(y)), X]
        res = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]
        return 1 - res.var() / max(y.var(), 1e-12)

    desc = []
    dmean = dd.groupby(["arm", "pattern"])["d"].mean() if len(dd) else None
    for i in range(V.shape[1]):
        z = Zp[:, i]
        r_topic = r2(z, G)
        r_both = r2(z, np.c_[G, O[:, 1:]])
        top_t = sorted(((corr(z, G[:, g]), gn[g]) for g in range(G.shape[1]) if G[:, g].any()),
                       key=lambda x: -abs(x[0]) if np.isfinite(x[0]) else 0)[:3]
        top_o = sorted(((corr(z, O[:, j]), o) for j, o in enumerate(np.unique(outlets))),
                       key=lambda x: -abs(x[0]) if np.isfinite(x[0]) else 0)[:3]
        top_f = sorted(((corr(z, Yt[:, k]), frames[k]) for k in range(Yt.shape[1])),
                       key=lambda x: -abs(x[0]) if np.isfinite(x[0]) else 0)[:3]
        r = {"pattern": i + 1, "variance_share": float(p0["var"][i]),
             "r2_topics": r_topic, "r2_outlets_added": r_both - r_topic, "r2_other": 1 - r_both,
             "axes_plus": ", ".join(axis_names[np.argsort(-V[:, i])[:n_axes]]),
             "axes_minus": ", ".join(axis_names[np.argsort(V[:, i])[:n_axes]]),
             "topics": "; ".join(f"{t} {c:+.2f}" for c, t in top_t),
             "outlets": "; ".join(f"{o} {c:+.2f}" for c, o in top_o),
             "frames": "; ".join(f"{f} {c:+.2f}" for c, f in top_f)}
        if dmean is not None:
            for arm in dmean.index.get_level_values(0).unique():
                r[f"d_{arm}"] = float(dmean.loc[(arm, i + 1)])
        desc.append(r)
    dp = pd.DataFrame(desc)
    dp.round(4).to_csv(out_dir / "patterns.csv", index=False, encoding="utf-8-sig")
    log.info("patterns: CAP topics explain %.0f%% of the top 10 patterns' article scores on average, outlets "
             "%.0f%% more, %.0f%% is other (tone, genre, style)", 100 * dp["r2_topics"][:10].mean(),
             100 * dp["r2_outlets_added"][:10].mean(), 100 * dp["r2_other"][:10].mean())
    if dmean is not None:
        for arm in dmean.index.get_level_values(0).unique():
            g = dmean.loc[arm]
            big = g.reindex(g.abs().sort_values(ascending=False).index).head(5)
            log.info("%s: largest pattern scalings %s", arm, ", ".join(f"#{int(k)} {v:+.3f}" for k, v in big.items()))
    if len(cc):
        cm = cc.groupby(["arm", "frame", "pattern"])["c_logodds"].agg(["mean", "std"]).reset_index()
        rows = []
        for (arm, f), g in cm.groupby(["arm", "frame"]):
            g = g.reindex(g["mean"].abs().sort_values(ascending=False).index).head(5)
            for rank, (_, r) in enumerate(g.iterrows(), 1):
                pd_ = dp.iloc[int(r["pattern"]) - 1]
                rows.append({"arm": arm, "frame": f, "rank": rank, "pattern": int(r["pattern"]),
                             "logodds_per_sd": r["mean"], "sd_over_runs": r["std"],
                             "r2_topics": pd_["r2_topics"], "r2_outlets_added": pd_["r2_outlets_added"],
                             "topics": pd_["topics"], "outlets": pd_["outlets"], "axes_plus": pd_["axes_plus"],
                             "axes_minus": pd_["axes_minus"]})
        fp = pd.DataFrame(rows)
        fp.round(4).to_csv(out_dir / "frame_patterns.csv", index=False, encoding="utf-8-sig")
        for (arm, f), g in fp[fp["rank"] <= 2].groupby(["arm", "frame"]):
            log.info("%s %-45s %s", arm, f, "; ".join(f"#{r.pattern} {r.logodds_per_sd:+.2f} (topics {100 * r.r2_topics:.0f}%)"
                                                      for r in g.itertuples()))


def weighting_report(w6, D, T, modifiers, axis_names, out_dir, n=40):
    """Stage 6. word_weights.csv: the vocabulary words with the highest and lowest learned
    importance (mean over runs; exp(omega) = how much more the word counts than average), with
    their frequency. attention_weights.csv: the shared query's strongest axes, the position profile
    (tenths of the article) and every function word's effect on its neighbours' weight (log scale,
    at distance 1), mean over runs."""
    vocab_inv = np.array(sorted(D["vocab"], key=D["vocab"].get))
    freq = np.bincount(T["id"][T["kind"] == 0], minlength=len(vocab_inv))
    rows = []
    for arm in sorted({r["arm"] for r in w6 if "omega" in r}):
        Om = np.mean([r["omega"] for r in w6 if r["arm"] == arm and "omega" in r], axis=0)
        seen = freq >= 50
        idx = np.flatnonzero(seen)
        for side, sel in (("high", idx[np.argsort(-Om[idx])[:n]]), ("low", idx[np.argsort(Om[idx])[:n]])):
            for rank, j in enumerate(sel, 1):
                rows.append({"arm": arm, "side": side, "rank": rank, "word": vocab_inv[j], "weight": float(np.exp(Om[j])),
                             "tokens": int(freq[j])})
        log.info("%s word weights: highest %s; lowest %s", arm,
                 ", ".join(f"{vocab_inv[j]} {np.exp(Om[j]):.2f}" for j in idx[np.argsort(-Om[idx])[:8]]),
                 ", ".join(f"{vocab_inv[j]} {np.exp(Om[j]):.2f}" for j in idx[np.argsort(Om[idx])[:8]]))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(out_dir / "word_weights.csv", index=False, encoding="utf-8-sig")
    rows = []
    mfreq = np.bincount(T["id"][T["kind"] == 1], minlength=len(modifiers))
    for arm in sorted({r["arm"] for r in w6 if "q" in r}):
        rs = [r for r in w6 if r["arm"] == arm and "q" in r]
        q = np.mean([r["q"] for r in rs], axis=0)
        for side, sel in (("plus", np.argsort(-q)[:20]), ("minus", np.argsort(q)[:20])):
            for rank, j in enumerate(sel, 1):
                rows.append({"arm": arm, "part": f"query_{side}", "rank": rank, "item": axis_names[j], "value": q[j]})
        pw = np.mean([r["posw"] for r in rs], axis=0)
        rows += [{"arm": arm, "part": "position", "rank": i + 1, "item": f"tenth {i + 1}", "value": pw[i]}
                 for i in range(len(pw))]
        mw = np.mean([r["mw"] * r["rw"][4] for r in rs], axis=0)      # effect at distance +1
        ok = mfreq >= 500
        for side, sel in (("up", np.argsort(-np.where(ok, mw, -np.inf))[:20]), ("down", np.argsort(np.where(ok, mw, np.inf))[:20])):
            for rank, j in enumerate(sel, 1):
                rows.append({"arm": arm, "part": f"function_word_{side}", "rank": rank, "item": modifiers[j],
                             "value": mw[j]})
        log.info("%s attention: position %s; function words up %s, down %s", arm,
                 " ".join(f"{v:+.2f}" for v in pw),
                 ", ".join(f"{modifiers[j]} {mw[j]:+.2f}" for j in np.argsort(-np.where(ok, mw, -np.inf))[:5]),
                 ", ".join(f"{modifiers[j]} {mw[j]:+.2f}" for j in np.argsort(np.where(ok, mw, np.inf))[:5]))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(out_dir / "attention_weights.csv", index=False, encoding="utf-8-sig")
    rows = []
    for arm in sorted({r["arm"] for r in w6 if "mgamma" in r}):         # stage 6b self-attention
        rs = [r for r in w6 if r["arm"] == arm and "mgamma" in r]
        g = np.array([float(r["mgamma"]) for r in rs])
        rows.append({"arm": arm, "part": "gamma", "item": "share mixed in", "mean": g.mean(), "sd": g.std()})
        mp = np.array([r["mpos"] for r in rs])
        rows += [{"arm": arm, "part": "position", "item": f"offset {o:+d}", "mean": mp[:, i].mean(), "sd": mp[:, i].std()}
                 for i, o in enumerate(TA._offs())]
        log.info("%s self-attention: gamma %.3f (sd %.3f); position %s", arm, g.mean(), g.std(),
                 " ".join(f"{o:+d}:{v:+.2f}" for o, v in zip(TA._offs(), mp.mean(0))))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(out_dir / "self_attention.csv", index=False, encoding="utf-8-sig")


def essence_moves(moves, axis_names, frames, out_dir, n=10):
    """Stage 5b: how far each frame's refitted essence moved from main's (cosine, relative change),
    mean over runs per round, and the axes it moved most on (last round, mean change)."""
    rows, top = [], []
    for (r, k), g in pd.DataFrame(moves).groupby(["round", "frame_index"]):
        cos = [float(e @ e0 / (np.linalg.norm(e) * np.linalg.norm(e0) + 1e-12)) for e, e0 in zip(g["E"], g["E_main"])]
        rel = [float(np.linalg.norm(e - e0) / (np.linalg.norm(e0) + 1e-12)) for e, e0 in zip(g["E"], g["E_main"])]
        rows.append({"round": r, "frame": frames[k], "cos_to_main": np.mean(cos), "rel_change": np.mean(rel),
                     "runs": len(g)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(out_dir / "essence_moves.csv", index=False, encoding="utf-8-sig")
    last = max(m["round"] for m in moves)
    for k in sorted({m["frame_index"] for m in moves}):
        d = np.mean([m["E"] - m["E_main"] for m in moves if m["round"] == last and m["frame_index"] == k], axis=0)
        for side, idx in (("up", np.argsort(-d)[:n]), ("down", np.argsort(d)[:n])):
            for rank, j in enumerate(idx, 1):
                top.append({"frame": frames[k], "side": side, "rank": rank, "axis": axis_names[j], "change": d[j]})
    pd.DataFrame(top).round(4).to_csv(out_dir / "essence_moves_axes.csv", index=False, encoding="utf-8-sig")
    for _, r in df[df["round"] == last].iterrows():
        log.info("essence %-45s cos to main %.3f, change %.0f%%", r["frame"], r["cos_to_main"], 100 * r["rel_change"])


def transfer_to_cook(cfg, s, D, U, modifiers, Sx, seed, arms, out_dir):
    """Trained on all news, tested on Cook's 274 articles."""
    from steps.s6_frame_model.frames import FRAMES, coder_comparison, evaluate
    C = prepare(cfg, s, "cook", design="B")
    if AXIS_SET:
        from steps.s6_frame_model.experiments import negation_axes as NA
        NA.extend(C, *NA.load(cfg), AXIS_SET, log)
    Uc = LA.build_units(C, [("min20", 20)])
    n_news = len(D["Y"])
    Zn, an, _ = U["min20"]
    Zc, ac, _ = Uc["min20"]
    art = np.concatenate([an, ac + n_news])
    J = {"Xa": np.vstack([D["Xa"], C["Xa"]]), "Y": np.vstack([D["Y"], C["Y"]]),
         "groups": np.vstack([D["groups"], np.zeros((len(C["Y"]), D["groups"].shape[1]))])}
    Jd = (np.vstack([Zn, Zc]), art, LA.padded(art, n_news + len(C["Y"])))
    if ARTICLE_UNITS:
        an_t, ac_t = np.arange(n_news), np.arange(len(C["Y"]))
        Tn = TA.build_tokens(D["tokens"], an_t, [(0, len(t)) for t in D["tokens"]], D["vocab"], modifiers)
        Tc = TA.build_tokens(C["tokens"], ac_t, [(0, len(t)) for t in C["tokens"]], D["vocab"], modifiers)
    else:
        an_t, ac_t = an, ac
        Tn = TA.build_tokens(D["tokens"], an, D["ranges"]["min20"], D["vocab"], modifiers)
        Tc = TA.build_tokens(C["tokens"], ac, C["ranges"]["min20"], D["vocab"], modifiers)
    art_tok = np.concatenate([an_t, ac_t + n_news])
    TJ = {"kind": np.concatenate([Tn["kind"], Tc["kind"]]), "id": np.concatenate([Tn["id"], Tc["id"]]),
          "unit": np.concatenate([Tn["unit"], Tc["unit"] + len(an_t)]),
          "unit_start": np.concatenate([Tn["unit_start"], Tc["unit_start"] + len(Tn["kind"])]),
          "unit_end": np.concatenate([Tn["unit_end"], Tc["unit_end"] + len(Tn["kind"])])}
    TJ["bucket"] = position_buckets(art_tok)
    test = np.arange(n_news, n_news + len(C["Y"]))
    got, _ = run_arms(J, s, TJ, art_tok, Jd, np.arange(n_news), test, s["seed"] + seed, Sx, len(modifiers), arms)
    got.pop("_moves", None)
    got["stage3"] = LA.run_learned(J, s, np.arange(n_news), test, s["seed"] + seed, {"min20": Jd})["learned_min20"]
    rows = []
    for arm, (S_, P_, _) in got.items():
        r = evaluate(C["Y"], S_, P_, np.random.default_rng(s["seed"]), 0)[-1]
        cc = coder_comparison(C["Y"], P_, C["c1"], C["c2"], FRAMES)[-1]
        rows.append({"arm": arm, "auc": r["auc"], "f1_final": r["f1"], "f1_coder1": cc["f1_coder1"],
                     "f1_coder2": cc["f1_coder2"], "coder1_vs_coder2": cc["coder1_vs_coder2"]})
        log.info("transfer %-10s AUC %.3f, F1 final %.3f, coders %.3f / %.3f", arm, r["auc"], r["f1"],
                 cc["f1_coder1"], cc["f1_coder2"])
    pd.DataFrame(rows).round(4).to_csv(out_dir / "transfer.csv", index=False, encoding="utf-8-sig")


def main(argv=None):
    global LAMBDAS, BATCH_ARTICLES, MAX_EPOCHS, REFIT_ROUNDS, K_PATTERNS, ARTICLE_UNITS, AXIS_SET
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--no-transfer", action="store_true")
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                   choices=[p_ + a for p_ in ("", "t_") for a in list(ARMS) + list(REFIT6)],
                   help=f"default {DEFAULT_ARMS}; also word, pos, block_w, block_sent_wp, all_wp")
    p.add_argument("--lambdas", type=float, nargs="+", default=None, help=f"decay grid ({LAMBDAS})")
    p.add_argument("--batch-articles", type=int, default=None, help=f"articles per batch ({BATCH_ARTICLES})")
    p.add_argument("--max-epochs", type=int, default=None, help=f"({MAX_EPOCHS})")
    p.add_argument("--stage5b", action="store_true",
                   help="stage 5b: main, block_sent_wp, all_wp, then rounds of refitting main to the readings "
                        "(refit1..refitN); results in experiments/refit_main/")
    p.add_argument("--refit-rounds", type=int, default=3)
    p.add_argument("--stage5c", action="store_true",
                   help="stage 5c: essence {S6's, today} x weight {fixed, pattern scaling learned}, on main and "
                        "under stage 5's full model; results in experiments/essence_weight/")
    p.add_argument("--patterns", type=int, default=None, help=f"stages 5c, 5d: number of patterns ({K_PATTERNS})")
    p.add_argument("--stage7", action="store_true",
                   help="stage 7 part B: main and main + word weights + modifiers on design B's axes plus the "
                        "negation axes of --axis-set; results in experiments/negation_axes_<set>/")
    p.add_argument("--axis-set", choices=["ok", "all", "ok_raw"], default="ok")
    p.add_argument("--stage6b", action="store_true",
                   help="stage 6b: main + word weights with and without modifiers and self-attention, the token "
                        "windows over whole articles; results in experiments/word_weights_context/")
    p.add_argument("--stage6", action="store_true",
                   help="stage 6: a learned weighted average of the article (word weights, attention weights), with "
                        "and without refitting main, with and without patterns; results in experiments/weighted_average/")
    p.add_argument("--stage5d", action="store_true",
                   help="stage 5d: topic-free essence with per-frame pattern weights, mapped to topics and outlets; "
                        "results in experiments/topic_patterns/")
    p.add_argument("--out-name", default=None, help="results folder under experiments/ (default: the stage's own)")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    setup_logging()
    LA.set_device(a.device)
    LAMBDAS = a.lambdas or LAMBDAS
    BATCH_ARTICLES = a.batch_articles or BATCH_ARTICLES
    MAX_EPOCHS = a.max_epochs or MAX_EPOCHS
    if a.stage7:
        ARTICLE_UNITS, AXIS_SET = True, a.axis_set
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else STAGE7_ARMS
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name=a.out_name or f"negation_axes_{a.axis_set}")
        return 0
    if a.stage6b:
        ARTICLE_UNITS = True
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else STAGE6B_ARMS
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name=a.out_name or "word_weights_context")
        return 0
    if a.stage6:
        K_PATTERNS = a.patterns or K_PATTERNS
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else STAGE6_ARMS
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name=a.out_name or "weighted_average")
        return 0
    if a.stage5d:
        K_PATTERNS = a.patterns or K_PATTERNS
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else STAGE5D_ARMS
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name=a.out_name or "topic_patterns")
        return 0
    if a.stage5c:
        K_PATTERNS = a.patterns or K_PATTERNS
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else STAGE5C_ARMS
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name="essence_weight")
        return 0
    if a.stage5b:
        REFIT_ROUNDS = a.refit_rounds
        arms = a.arms if a.arms != list(DEFAULT_ARMS) else ["main", REFIT_PARENT, REFIT_TOP]
        run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(arms),
            transfer=not a.no_transfer, n_boot=a.bootstrap, out_name="refit_main")
        return 0
    run(load_config(a.config), n_folds=a.folds, seeds=tuple(range(1, a.seeds + 1)), arms=tuple(a.arms),
        transfer=not a.no_transfer, n_boot=a.bootstrap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
