"""研究方法 E5：框架樣貌（essence）在 microframe 上的信度與區辨效度。

方法、結果與注意事項見 docs/evaluation/e5_profiles.md；讀資料與命令列在 e5_io.py。

essence 與 S6 最終模型同一個算法（steps/s6_frame_model/frames.py 的 Projection.fit，today、
within_topic、blend 三種），在這裡另寫一份，因為步驟之間只能用公開介面（AGENTS.md 第 3 節），
S6 的 Projection 不是公開介面。兩份是否一致由 tests/test_e5_matches_s6.py 檢查；S6 改了 essence
的算法，這裡要跟著改，或請 S6 把 essence 開成公開函式後改用它。

信度（每個框架）
    boot_cos_median / boot_cos_p05   有放回重抽文章後的 essence 與全樣本 essence 的 cosine
    topK_jaccard_mean               兩者 |essence| 最大的 top_k 軸重疊（Jaccard）
    split_half_cos / split_half_sb  隨機對半各估 essence 的 cosine（重複 n_halves 次取中位數），
                                    與 Spearman-Brown 校正；兩半不共用文章，較保守，以此為主
區辨效度（每個框架）
    nearest_frame / nearest_cos     全樣本 essence 最像的另一個框架與 cosine
    nearest_cos_p95                 與該框架相似度的 bootstrap 95 百分位
    gap                             boot_cos_median - nearest_cos：自己像自己比像別人多多少（主要判準）
    identify_rate                   bootstrap 的 essence 最像自己全樣本 essence 的比例（寬鬆，只當輔助）
    label_phi_nearest               與 nearest_frame 的標籤共現 phi
    partial_nearest_cos             控制其他框架標籤後（多元迴歸係數）與同一框架的 cosine
"""
from __future__ import annotations

import time

import numpy as np

ESSENCES = ("today", "within_topic", "blend")


# ---------------------------------------------------------------------------- essence ----
def topic_weights(codes):
    """一篇文章的主題群組權重（D-025）：兩個模型同一個代碼 -> 該主題 1；否則每個有效代碼各 1/2；
    都沒有 -> 不屬於任何群組。與 S6 的 topic_weights 相同。"""
    a, b = codes
    if a is not None and a == b:
        return {f"cap:{a}": 1.0}
    return {f"cap:{c}": 0.5 for c in (a, b) if c is not None}


def group_matrix(weights):
    """文章 x 主題群組的權重矩陣（weights 每列是 dict）。"""
    names = sorted({n for w in weights for n in w})
    col = {n: j for j, n in enumerate(names)}
    G = np.zeros((len(weights), len(names)))
    for i, w in enumerate(weights):
        for n, v in w.items():
            G[i, col[n]] = v
    return G


def _topic_essence(Z, Y, G, E_today, pos, neg, ok, essence, k_setting, min_side):
    """within_topic 與 blend 的 essence（與 S6 Projection._topic_essence 相同）。"""
    K, p = Y.shape[1], Z.shape[1]
    num, W = np.zeros((K, p)), np.zeros(K)
    ss, df = np.zeros((K, p)), np.zeros(K)
    for g in range(G.shape[1]):
        sel = G[:, g] > 0
        if not sel.any():
            continue
        w = G[sel, g][:, None]
        Yg, Zg = Y[sel], Z[sel]
        n1, n0 = (w * Yg).sum(0), (w * (1 - Yg)).sum(0)
        S1, S0 = (w * Yg).T @ Zg, (w * (1 - Yg)).T @ Zg
        ss += (w * Zg ** 2).sum(0)[None, :] - S1 ** 2 / np.maximum(n1, 1e-12)[:, None] \
            - S0 ** 2 / np.maximum(n0, 1e-12)[:, None]
        df += w.sum() - (n1 > 0) - (n0 > 0)
        use = (n1 >= min_side) & (n0 >= min_side)
        if not use.any():
            continue
        d = S1 / np.maximum(n1, 1e-12)[:, None] - S0 / np.maximum(n0, 1e-12)[:, None]
        wt = np.where(use, n1 * n0 / np.maximum(n1 + n0, 1), 0.0)
        num += wt[:, None] * d
        W += wt
    E_within = np.where(W[:, None] > 0, num / np.maximum(W, 1e-12)[:, None], E_today)
    if essence == "within_topic":
        return E_within
    if k_setting == "estimate":
        sigma2 = (np.maximum(ss, 0) / np.maximum(df, 1)[:, None]).mean(1)
        Wt = pos * neg / np.maximum(pos + neg, 1)
        noise = sigma2 * np.where(W > 0, 1 / np.maximum(W, 1e-12) - 1 / np.maximum(Wt, 1e-12), 0.0)
        tau2 = ((E_within - E_today) ** 2).mean(1) - noise
        use = ok & (W > 0)
        k = float(sigma2[use].mean() / max(tau2[use].mean(), 1e-6)) if use.any() else np.inf
    else:
        k = float(k_setting)
    lam = np.where(W > 0, W / (W + k), 0.0)
    return lam[:, None] * E_within + (1 - lam)[:, None] * E_today


def essence(X, Y, G=None, essence="today", blend_k="estimate", min_articles=5, min_group_side=3):
    """框架 x 特徵的 essence 與 ok 遮罩（框架兩側都至少 min_articles 篇）；不足的框架 essence 為 0。"""
    if essence not in ESSENCES:
        raise ValueError(f"essence 只能是 {', '.join(ESSENCES)}")
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    pos, neg = Y.sum(0), (1 - Y).sum(0)
    ok = (pos >= min_articles) & (neg >= min_articles)
    E = (Y.T @ Z) / np.maximum(pos, 1)[:, None] - ((1 - Y).T @ Z) / np.maximum(neg, 1)[:, None]
    if essence != "today":
        if G is None:
            raise ValueError(f"essence {essence} 需要主題群組")
        E = _topic_essence(Z, Y, np.asarray(G, dtype=np.float64), E, pos, neg, ok, essence, blend_k,
                           min_group_side)
    E = np.array(E)
    E[~ok] = 0.0
    return E, ok


def partial_essence(X, Y):
    """控制其他框架：標準化分數對全部框架標籤做多元迴歸，取每個框架的係數（框架 x 特徵）。"""
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(0)) / sd
    D = np.hstack([np.ones((len(Z), 1)), np.asarray(Y, dtype=np.float64)])
    return np.linalg.lstsq(D, Z, rcond=None)[0][1:]


# ----------------------------------------------------------------------------- 相似度 ----
def cos_rows(A, B):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))


def cos_matrix(A, B=None):
    B = A if B is None else B
    with np.errstate(invalid="ignore", divide="ignore"):
        return (A / np.linalg.norm(A, axis=1, keepdims=True)) @ (B / np.linalg.norm(B, axis=1, keepdims=True)).T


def _topk(E, k):
    return [set(np.argsort(-np.abs(row))[:k].tolist()) for row in E]


def _argmax_nan(row):
    return int(np.argmax(np.where(np.isnan(row), -np.inf, row)))


# --------------------------------------------------------------------------------- E5 ----
def e5(X, Y, G, frames, settings=None, n_boot=200, n_halves=20, top_k=10, seed=42, log=print):
    """回傳 (逐框架 rows, 框架兩兩 rows, 摘要 dict)。

    X：文章 x 軸的 bias 分數；Y：文章 x 框架的 0/1 標籤（欄順序 = frames）；
    G：文章 x 主題群組權重（essence 為 today 時可為 None）；settings：essence、blend_k、
    min_articles、min_group_side（未給用 today、estimate、5、3）。
    只描述，不調整任何參數；要據此加軸或合併框架時，只傳入 train 的文章。"""
    s = {"essence": "today", "blend_k": "estimate", "min_articles": 5, "min_group_side": 3, **(settings or {})}
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y)
    G = None if G is None else np.asarray(G, dtype=np.float64)
    if X.ndim != 2 or Y.shape != (len(X), len(frames)):
        raise ValueError("X 必須是 N x 軸，Y 必須是 N x 框架")
    est = dict(essence=s["essence"], blend_k=s["blend_k"], min_articles=s["min_articles"],
               min_group_side=s["min_group_side"])
    sub = (lambda i: None) if G is None else (lambda i: G[i])
    rng = np.random.default_rng(seed)
    n, K = Y.shape

    E0, ok0 = essence(X, Y, G, **est)
    S0 = cos_matrix(E0)
    np.fill_diagonal(S0, np.nan)
    S0[~ok0, :] = np.nan
    S0[:, ~ok0] = np.nan
    nearest0 = np.array([_argmax_nan(S0[k]) if ok0[k] else -1 for k in range(K)])
    top0 = _topk(E0, top_k)

    self_cos = np.full((n_boot, K), np.nan)
    jac = np.full((n_boot, K), np.nan)
    ident = np.zeros((n_boot, K), dtype=bool)
    near_b = np.full((n_boot, K), np.nan)
    t0 = time.time()
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        Eb, okb = essence(X[i], Y[i], sub(i), **est)
        use = ok0 & okb
        self_cos[b, use] = cos_rows(Eb, E0)[use]
        tb = _topk(Eb, top_k)
        for k in np.flatnonzero(use):
            jac[b, k] = len(tb[k] & top0[k]) / len(tb[k] | top0[k])
        C = cos_matrix(Eb, E0)
        C[:, ~ok0] = -np.inf
        ident[b] = (np.argmax(C, axis=1) == np.arange(K)) & use
        Sb = cos_matrix(Eb)
        for k in np.flatnonzero(use):
            if okb[nearest0[k]]:
                near_b[b, k] = Sb[k, nearest0[k]]
        if log and (b + 1) % max(n_boot // 10, 1) == 0:
            log(f"bootstrap {b + 1}/{n_boot}（{time.time() - t0:.0f} 秒）")

    halves = []
    for _ in range(n_halves):
        perm = rng.permutation(n)
        a, c = perm[: n // 2], perm[n // 2:]
        Ea, oka = essence(X[a], Y[a], sub(a), **est)
        Ec, okc = essence(X[c], Y[c], sub(c), **est)
        h = cos_rows(Ea, Ec)
        h[~(oka & okc)] = np.nan
        halves.append(h)
    halves = np.array(halves)
    with np.errstate(invalid="ignore"):
        half = np.array([np.nanmedian(halves[:, k]) if np.isfinite(halves[:, k]).any() else np.nan
                         for k in range(K)])
        sb = 2 * half / (1 + half)

    SP = cos_matrix(partial_essence(X, Y))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.corrcoef(np.asarray(Y, dtype=np.float64).T)

    rows, pairs = [], []
    for k, f in enumerate(frames):
        base = {"frame": f, "ok": bool(ok0[k]), "n_pos": int(Y[:, k].sum()),
                "share": round(float(Y[:, k].mean()), 4)}
        if not ok0[k]:
            rows.append(base)
            continue
        j = nearest0[k]
        sc = self_cos[:, k]
        med = float(np.nanmedian(sc))
        rows.append({**base, "boot_cos_median": med, "boot_cos_p05": float(np.nanpercentile(sc, 5)),
                     f"top{top_k}_jaccard_mean": float(np.nanmean(jac[:, k])),
                     "split_half_cos": float(half[k]), "split_half_sb": float(sb[k]),
                     "nearest_frame": frames[j], "nearest_cos": float(S0[k, j]),
                     "nearest_cos_p95": float(np.nanpercentile(near_b[:, k], 95))
                     if np.isfinite(near_b[:, k]).any() else None,
                     "gap": med - float(S0[k, j]), "identify_rate": float(ident[:, k].mean()),
                     "label_phi_nearest": float(phi[k, j]), "partial_nearest_cos": float(SP[k, j])})
        for jj in range(k + 1, K):
            if ok0[jj]:
                pairs.append({"frame_a": f, "frame_b": frames[jj], "essence_cos": float(S0[k, jj]),
                              "partial_cos": float(SP[k, jj]), "label_phi": float(phi[k, jj])})
    pairs.sort(key=lambda r: -r["essence_cos"])
    okr = [r for r in rows if r["ok"]]
    worst = min(okr, key=lambda r: r["boot_cos_median"]) if okr else None
    summary = {
        "articles": int(n), "features": int(X.shape[1]), "frames_with_essence": int(ok0.sum()),
        "bootstrap": n_boot, "split_halves": n_halves, "top_k": top_k, "seed": seed, **est,
        "reliability": {
            "boot_cos_median_of_frames": float(np.median([r["boot_cos_median"] for r in okr])) if okr else None,
            "worst_frame": worst["frame"] if worst else None,
            "worst_boot_cos_median": worst["boot_cos_median"] if worst else None,
            "split_half_sb_median": float(np.nanmedian([r["split_half_sb"] for r in okr])) if okr else None},
        "validity": {
            "mean_offdiag_cos": float(np.nanmean(S0)) if ok0.sum() > 1 else None,
            "max_pair": [pairs[0]["frame_a"], pairs[0]["frame_b"]] if pairs else None,
            "max_pair_cos": pairs[0]["essence_cos"] if pairs else None,
            "pairs_cos_ge_0.8": sum(r["essence_cos"] >= 0.8 for r in pairs),
            "identify_rate_mean": float(np.mean([r["identify_rate"] for r in okr])) if okr else None,
            "frames_gap_below_0.1": [r["frame"] for r in okr if r["gap"] < 0.1]},
    }
    return rows, pairs, summary
