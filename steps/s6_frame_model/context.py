"""S6 model with word weights and modifiers (Plan G): `ours_context`.

Main (`ours`: blend essence, inverse residual covariance, fitted on the training split) stays fixed.
Two parts learned on the training split are added before the article is averaged (Plan E, stage 6b):

    modifiers     function words within +-4 kept tokens change a content word's standardized axis
                  scores: z'_t = z_t + F_t (z_t * u), F_t = sum_o m[function word at t+o] r_o,
                  r = a distance profile fixed to 1 at -1 and +1, u = sigmoid(v) an axis profile
    word weights  every content word w counts exp(omega_w) (softmax over the article's content words)

    reading  R = sum_t a_t z'_t (a: the word weights, summing to 1 per article)
    score    = R . weights[frame]                    (main's projection; linear in the reading)

With omega = 0 and m = 0 the reading is the plain mean of the word scores and the model scores
exactly as `ours`. Training as Plan E: the training split cut once into 80% to learn on and 20%
held (seed); Adam, batches of articles, early stopping on the held loss, decay lambda chosen on it;
binary cross-entropy on a_f * score + b_f (a, b: a one-dimensional logistic fit of main's scores on
the 80%). Cut-offs (share rule) and probabilities (one-dimensional logistic per frame) come from the
held articles' scores.

Tokens kept: vocabulary words (content, with axis scores) and modifier words (S5's stopword files
plus the Chinese words S5 dropped as too common); others are left out, and the +-4 window counts
kept tokens only, within one article.
"""
import hashlib
import json
import time

import numpy as np

from common.config import log

OFFSETS = (-4, -3, -2, -1, 1, 2, 3, 4)
R_FAR0 = (0.125, 0.25, 0.5, 0.5, 0.25, 0.125)          # offsets -4, -3, -2, +2, +3, +4
DECAYED = ("omega", "m")


def context_settings(cfg):
    c = (cfg.get("frames") or {}).get("context") or {}
    return {"lambdas": [float(x) for x in c.get("lambdas", [0.0001, 0.001])], "lr": float(c.get("lr", 0.01)),
            "batch": int(c.get("batch_articles", 128)), "max_epochs": int(c.get("max_epochs", 100)),
            "patience": int(c.get("patience", 8)), "held_share": float(c.get("held_share", 0.2)),
            "device": str(c.get("device", "auto")), "max_batch_tokens": int(c.get("max_batch_tokens", 20000))}


def _torch():
    import torch
    return torch


def device(name):
    torch = _torch()
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


# ------------------------------------------------------------------------------ tokens ----
def read_modifiers(cfg, tokens_list=None, vocab=None):
    """S5's stopword files' words (lower-cased) plus the Chinese words S5 dropped as too common
    (in at least vocabulary.max_article_share of the articles and not in the vocabulary). Sorted."""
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
        han = re.compile(r"[一-鿿]")
        words |= {w.lower() for w, c in df.items()
                  if c >= share * len(tokens_list) and w not in vocab and han.search(w)}
    return sorted(w for w in words if not vocab or w not in vocab)


def kept_tokens(tokens_list, vocab, modifiers):
    """Flat arrays over the articles' kept tokens, in reading order: kind (0 content, 1 modifier),
    id (vocabulary or modifier index), art (article index), and start (first token of each article)."""
    mod_index = {w: i for i, w in enumerate(modifiers)}
    kind, ids, art = [], [], []
    start = np.zeros(len(tokens_list) + 1, dtype=np.int64)
    for a, toks in enumerate(tokens_list):
        for t in toks:
            if t in vocab:
                kind.append(0)
                ids.append(vocab[t])
            else:
                j = mod_index.get(t.lower())
                if j is None:
                    continue
                kind.append(1)
                ids.append(j)
            art.append(a)
        start[a + 1] = len(kind)
    return {"kind": np.array(kind, dtype=np.int8), "id": np.array(ids, dtype=np.int64),
            "art": np.array(art, dtype=np.int64), "start": start}


class Batch:
    """The kept tokens of some articles on the device, articles renumbered 0..n-1."""

    def __init__(self, T, articles, dev, Y=None):
        torch = _torch()
        articles = np.asarray(articles)
        sel = np.concatenate([np.arange(T["start"][a], T["start"][a + 1]) for a in articles]) \
            if len(articles) else np.zeros(0, dtype=np.int64)
        pos = np.zeros(len(T["start"]) - 1, dtype=np.int64)
        pos[articles] = np.arange(len(articles))
        self.n = len(articles)
        self.kind = torch.from_numpy(T["kind"][sel].astype(np.int64)).to(dev)
        self.id = torch.from_numpy(T["id"][sel]).to(dev)
        self.art = torch.from_numpy(pos[T["art"][sel]]).to(dev)
        self.Y = None if Y is None else torch.from_numpy(np.asarray(Y[articles], dtype=np.float32)).to(dev)


def _shift(x, o, fill=0):
    """Row t holds row t+o (fill outside)."""
    torch = _torch()
    out = torch.full_like(x, fill)
    if o > 0:
        out[:-o] = x[o:]
    elif o < 0:
        out[-o:] = x[:o]
    return out


# ------------------------------------------------------------------------------- model ----
def init_params(n_vocab, n_mod, p, dev):
    torch = _torch()
    return {"omega": torch.zeros(n_vocab, device=dev), "m": torch.zeros(max(n_mod, 1), device=dev),
            "r_far": torch.tensor(R_FAR0, dtype=torch.float32, device=dev), "v": torch.zeros(p, device=dev)}


class Base:
    """Main's fixed parts as tensors: W (frames x axes), mu, sd, ok, and the training rescale a, b."""

    def __init__(self, W, mu, sd, ok, a, b, Sw, dev):
        torch = _torch()
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)   # noqa: E731
        self.W = t(np.where(np.asarray(ok)[:, None], W, 0.0))
        self.mu, self.sd, self.a, self.b = t(mu), t(sd), t(np.nan_to_num(a)), t(np.nan_to_num(b))
        self.ok = np.asarray(ok, dtype=bool)
        self.Sw = t(Sw)                                    # vocabulary x model axes (word scores)


def forward(P, B, base):
    """(scores articles x frames, reading articles x axes, word weights per token, word frame
    scores per token) for one batch."""
    torch = _torch()
    content = B.kind == 0
    X = torch.zeros((len(B.kind), base.Sw.shape[1]), dtype=base.Sw.dtype, device=base.Sw.device)
    X[content] = base.Sw[B.id[content]]
    Z = torch.where(content[:, None], (X - base.mu) / base.sd, torch.zeros_like(X))
    mval = torch.where(B.kind == 1, P["m"][B.id.clamp(max=P["m"].shape[0] - 1)], torch.zeros_like(P["m"][:1]))
    one = torch.ones(1, dtype=P["r_far"].dtype, device=P["r_far"].device)
    r = torch.cat([P["r_far"][:3], one, one, P["r_far"][3:]])
    F = torch.zeros(len(B.kind), dtype=X.dtype, device=X.device)
    for i, o in enumerate(OFFSETS):
        same = _shift(B.art, o, -1) == B.art
        F = F + torch.where(same, _shift(mval, o), torch.zeros_like(F)) * r[i]
    Z = Z + F[:, None] * (Z * torch.sigmoid(P["v"]))
    L = torch.where(content, P["omega"][B.id.clamp(max=P["omega"].shape[0] - 1)], torch.full_like(F, -1e9))
    mx = torch.full((B.n,), -1e9, dtype=X.dtype, device=X.device).scatter_reduce(0, B.art, L, "amax")
    e = torch.exp(L - mx.detach()[B.art]) * content.to(X.dtype)
    den = torch.zeros(B.n, dtype=X.dtype, device=X.device).index_add(0, B.art, e)
    w = e / den.clamp(min=1e-30)[B.art]
    R = torch.zeros((B.n, Z.shape[1]), dtype=X.dtype, device=X.device).index_add(0, B.art, w[:, None] * Z)
    s = Z @ base.W.T
    return R @ base.W.T, R, w, s


def _batches(articles, size, rng=None):
    a = np.asarray(articles)
    if rng is not None:
        a = a[rng.permutation(len(a))]
    for i in range(0, len(a), size):
        yield a[i:i + size]


def _pieces(T, arts, max_tokens):
    """A batch's articles in consecutive pieces of at most max_tokens kept tokens each (an article
    longer than that is a piece of its own): same results, less memory at once."""
    n_tok = T["start"][np.asarray(arts) + 1] - T["start"][np.asarray(arts)]
    piece, used = [], 0
    for a, k in zip(arts, n_tok):
        if piece and used + k > max_tokens:
            yield np.array(piece)
            piece, used = [], 0
        piece.append(a)
        used += k
    if piece:
        yield np.array(piece)


def train(T, fit, held, Y, base, n_vocab, n_mod, cs, lam, seed, dev):
    """Word weights and modifiers on the fit articles, early-stopped on the held ones."""
    torch = _torch()
    P = init_params(n_vocab, n_mod, base.W.shape[1], dev)
    for v in P.values():
        v.requires_grad_(True)
    okm = torch.from_numpy(base.ok.astype(np.float32)).to(dev)

    def loss(B, score):
        lg = base.a[None, :] * score + base.b[None, :]
        lv = torch.nn.functional.binary_cross_entropy_with_logits(lg, B.Y, reduction="none")
        return (lv * okm).sum() / (B.n * okm.sum())

    def held_loss(params):
        tot = 0.0
        with torch.no_grad():
            for arts in _batches(held, cs["batch"]):
                for part in _pieces(T, arts, cs["max_batch_tokens"]):
                    B = Batch(T, part, dev, Y)
                    tot += float(loss(B, forward(params, B, base)[0])) * B.n
        return tot / len(held)

    snap = lambda: {k: v.detach().clone() for k, v in P.items()}   # noqa: E731
    best_loss = start = held_loss(P)
    best, best_epoch, since, epoch = snap(), 0, 0, 0
    opt = torch.optim.Adam(list(P.values()), lr=cs["lr"])
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for epoch in range(1, cs["max_epochs"] + 1):
        for arts in _batches(fit, cs["batch"], rng):
            opt.zero_grad()
            for part in _pieces(T, arts, cs["max_batch_tokens"]):   # gradients add up to the batch's
                B = Batch(T, part, dev, Y)
                (loss(B, forward(P, B, base)[0]) * (B.n / len(arts))).backward()
            (lam * sum((P[k] ** 2).sum() for k in DECAYED)).backward()
            opt.step()
        hl = held_loss(P)
        log.info("    epoch %d: held loss %.5f (%.0f s)", epoch, hl, time.time() - t0)
        if hl < best_loss - 1e-5:
            best_loss, best, best_epoch, since = hl, snap(), epoch, 0
        else:
            since += 1
            if since >= cs["patience"]:
                break
    log.info("  lambda %g: held loss %.5f -> %.5f (best epoch %d of %d)", lam, start, best_loss, best_epoch, epoch)
    return best, {"lam": lam, "held_loss_start": start, "held_loss_best": best_loss, "best_epoch": best_epoch,
                  "epochs_run": epoch}


def score_articles(P, T, articles, base, dev, batch=256, details=False, max_tokens=20000):
    """Scores (articles x frames) and readings (articles x axes); with details also the per-token
    word weights and frame scores (as numpy, token order as in T)."""
    torch = _torch()
    S, R, W8, Ws = [], [], [], []
    with torch.no_grad():
        for arts in (p for b in _batches(articles, batch) for p in _pieces(T, b, max_tokens)):
            sc, rd, w, s = forward(P, Batch(T, arts, dev), base)
            S.append(sc.cpu().numpy())
            R.append(rd.cpu().numpy())
            if details:
                W8.append(w.cpu().numpy())
                Ws.append(s.cpu().numpy())
    S = np.vstack(S).astype(np.float64) if S else np.zeros((0, len(base.ok)))
    S[:, ~base.ok] = np.nan
    R = np.vstack(R).astype(np.float64) if R else np.zeros((0, base.W.shape[1]))
    if details:
        return S, R, np.concatenate(W8), np.vstack(Ws)
    return S, R


def logistic(S, Y, ok):
    """Per frame, a one-dimensional logistic fit of the label on the score (a, b; NaN when none)."""
    from sklearn.linear_model import LogisticRegression
    a, b = np.full(len(ok), np.nan), np.full(len(ok), np.nan)
    for k in range(len(ok)):
        s, y = S[:, k], Y[:, k]
        keep = ~np.isnan(s)
        if ok[k] and 0 < y[keep].sum() < keep.sum():
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(s[keep, None], y[keep])
            a[k], b[k] = lr.coef_[0, 0], lr.intercept_[0]
    return a, b


def vocab_hash(vocab_list):
    return hashlib.sha256("\n".join(vocab_list).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------------- fit ----
def fit_context(cfg, s, D, main, cidx, names, words, out):
    """The `ours_context` model on D's articles (S6's training split): main fixed, word weights and
    modifiers learned. Saves models/ours_context.npz + .json; returns the meta."""
    from steps.s6_frame_model.frames import FRAMES, cutoffs
    torch = _torch()
    cs = context_settings(cfg)
    dev = device(cs["device"])
    if any(not n.startswith("bias:") for n in (names[j] for j in cidx)):
        raise ValueError("ours_context needs a bias-only model (frames.features: bias)")
    vocab_list = list(words["vocabulary"])
    vocab = {w: i for i, w in enumerate(vocab_list)}
    col = {a: j for j, a in enumerate(words["axis_ids"])}
    Sw = np.asarray(words["word_scores"][:, [col[names[j].split(":", 1)[1]] for j in cidx]], dtype=np.float32)
    modifiers = read_modifiers(cfg, D["tokens"], vocab)
    T = kept_tokens(D["tokens"], vocab, modifiers)
    Y = np.asarray(D["Y"])
    n = len(Y)
    rng = np.random.default_rng(s["seed"])
    perm = rng.permutation(n)
    n_held = max(int(round(cs["held_share"] * n)), 1)
    held, fit = np.sort(perm[:n_held]), np.sort(perm[n_held:])
    X = D["X"][:, cidx]
    S_main = main.score(X)
    a, b = logistic(S_main[fit], Y[fit], main.ok)
    base = Base(main.W, main.mu, main.sd, main.ok, a, b, Sw, dev)
    log.info("ours_context: %d training articles (%d to learn on, %d held), %d words, %d modifiers, on %s "
             "(at most %d tokens at once)", n, len(fit), len(held), len(vocab_list), len(modifiers), dev,
             cs["max_batch_tokens"])
    torch.manual_seed(s["seed"])
    runs = [train(T, fit, held, Y, base, len(vocab_list), len(modifiers), cs, lam, s["seed"], dev)
            for lam in cs["lambdas"]]
    P, rec = min(runs, key=lambda r: r[1]["held_loss_best"])
    S_held, _ = score_articles(P, T, held, base, dev, max_tokens=cs["max_batch_tokens"])
    cut = cutoffs(S_held, Y[held], s["threshold"], s["precision_target"], s["false_alarm"])
    ca, cb = logistic(S_held, Y[held], main.ok)
    Pn = {k: v.detach().cpu().numpy() for k, v in P.items()}
    path = out / "models" / "ours_context.npz"
    np.savez(path, mu=main.mu, sd=main.sd, weights=main.W, essence=main.E, ok=main.ok, cutoff=cut,
             share=Y.mean(0), cal_a=ca, cal_b=cb, train_a=a, train_b=b, omega=Pn["omega"], m=Pn["m"][:len(modifiers)],
             r_far=Pn["r_far"], v=Pn["v"], modifiers=np.array(modifiers, dtype=str),
             article_ids=np.array(D["ids"], dtype=str), held_ids=np.array([D["ids"][i] for i in held], dtype=str),
             held_scores=S_held, held_labels=Y[held])
    meta = {"labels": "ours (language models)", "base": "ours", "articles": int(n), "held": int(len(held)),
            "fit_splits": s["fit_splits"], "frames": FRAMES, "features": [names[j] for j in cidx],
            "essence": s["essence"], "threshold": s["threshold"],
            "cutoff": dict(zip(FRAMES, np.round(cut, 6).tolist())),
            "vocabulary": len(vocab_list), "vocabulary_hash": vocab_hash(vocab_list), "modifiers": len(modifiers),
            "training": {**cs, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()},
                         "lambdas_tried": [r[1] for r in runs], "device": dev},
            "score": "reading R = sum_t a_t z'_t (word weights a, modifiers in z'); score = R . weights[frame]; "
                     "present when >= cutoff[frame]"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    w = np.exp(Pn["omega"])
    log.info("ours_context saved (lambda %g, best epoch %d); words counting most: %s", rec["lam"], rec["best_epoch"],
             " ".join(vocab_list[i] for i in np.argsort(-w)[:10]))
    return meta


# ---------------------------------------------------------------------------- scoring ----
def load_params(z):
    """Saved parameters as tensors (CPU)."""
    torch = _torch()
    return {"omega": torch.tensor(z["omega"]), "m": torch.tensor(z["m"] if len(z["m"]) else np.zeros(1, np.float32)),
            "r_far": torch.tensor(z["r_far"]), "v": torch.tensor(z["v"])}


def base_from(z, Sw, dev="cpu"):
    return Base(z["weights"], z["mu"], z["sd"], z["ok"], z["train_a"], z["train_b"], Sw, dev)


def word_scores_for(z, meta, words):
    """S5's word scores in the model's axis order, after checking the vocabulary is the model's."""
    vocab_list = list(words["vocabulary"])
    if vocab_hash(vocab_list) != meta["vocabulary_hash"]:
        raise RuntimeError("S5's vocabulary differs from the one ours_context was trained with: rerun frames")
    col = {a: j for j, a in enumerate(words["axis_ids"])}
    cols = [col[f.split(":", 1)[1]] for f in meta["features"]]
    return {w: i for i, w in enumerate(vocab_list)}, np.asarray(words["word_scores"][:, cols], dtype=np.float32)


__all__ = ["fit_context", "read_modifiers", "kept_tokens", "score_articles", "load_params", "base_from",
           "word_scores_for", "logistic", "context_settings"]
