"""方法文件第 1 章尚未檢驗、需要大檔案（S2 全文交付檔 933MB、S5 分數矩陣 760MB）的項目（彥勳，2026-12-06）。
說明與方法：docs/evaluation/chapter1_gaps.md。

在 repo 根目錄執行（約 3GB 記憶體，幾分鐘）：

    python -m steps.s8_analysis.yanxun.local_checks

結果寫到 output/s8/yanxun/：

    k_reprints.csv          信度：同一篇通稿被不同媒體轉載時，判斷是否一致（對照隨機配對）
    l_length.csv            效度：文章長度會不會讓模型的判斷偏向某一邊（與 LLM 標籤比較）
    m_topic_words_news.csv  可解釋性：框架樣貌有多少來自主題（我們的新聞，LLM 標籤）
    local_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.frames import FRAME_NAMES
from steps.s8_analysis.yanxun import s6_source

FRAMES = sorted(FRAME_NAMES)


def read_s2(root, ids):
    """只讀需要的欄位（串流讀取 933MB 的 JSONL）。"""
    want, rows = set(ids), []
    with open(root / "s2/s2_articles_v2.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["article_id"] in want:
                rows.append({"article_id": r["article_id"], "n_chars": r.get("n_chars"),
                             "dup_group": r.get("dup_group"), "pub_day": r.get("pub_day")})
    return pd.DataFrame(rows)


def jaccard(a, b):
    u = (a | b).sum(1)
    return np.where(u > 0, (a & b).sum(1) / np.maximum(u, 1), 1.0)


# ------------------------------------------------------------- K. 轉載一致性 ----
def reprints(meta, P, L, S, seed=42, max_pairs=200000):
    """同一個 dup_group（S2 的近似重複群組，D-019）裡、不同媒體的兩篇組成一對。
    對照組：同一個月、同一個議題（兩模型一致的 CAP 主題）、不同媒體、但不在同一群組的隨機兩篇。
    比較：預測框架集合的 Jaccard、14 個分數的相關、LLM 標籤的 Jaccard。"""
    rng = np.random.default_rng(seed)
    m = meta[meta["dup_group"].notna()]
    pairs = []
    for _, g in m.groupby("dup_group"):
        idx, out = g.index.to_numpy(), g["outlet"].to_numpy()
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if out[i] != out[j]:
                    pairs.append((idx[i], idx[j]))
    pairs = np.array(pairs[:max_pairs])
    rows = []
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        # 對照組：與每一對的第一篇同月、同議題、不同媒體、不同群組的隨機一篇
        key = meta["month"].astype(str) + "|" + meta["topic"].fillna("NA")
        pool = {k: v.to_numpy() for k, v in meta.groupby(key).groups.items()}
        ra, rb = [], []
        for x in a:
            cand = pool.get(key.iat[x], np.array([], dtype=int))
            cand = cand[(meta["outlet"].to_numpy()[cand] != meta["outlet"].iat[x])
                        & (meta["dup_group"].to_numpy()[cand] != meta["dup_group"].iat[x])]
            if len(cand):
                ra.append(x)
                rb.append(rng.choice(cand))
        ra, rb = np.array(ra), np.array(rb)
        for name, (x, y) in (("轉載配對", (a, b)), ("隨機配對（同月同議題）", (ra, rb))):
            sc = np.array([np.corrcoef(S[i], S[j])[0, 1] for i, j in zip(x[:20000], y[:20000])])
            rows.append({"pairs": name, "n": len(x), "jaccard_model": float(jaccard(P[x], P[y]).mean()),
                         "jaccard_llm": float(jaccard(L[x], L[y]).mean()),
                         "same_frame_set_model": float((P[x] == P[y]).all(1).mean()),
                         "score_corr_median": float(np.nanmedian(sc))})
    return pd.DataFrame(rows), len(pairs)


# ---------------------------------------------------------------- L. 文章長度 ----
def length_bias(meta, P, L, chars_seen=1500):
    """依文章字數分五組（及是否超過 LLM 看到的 1,500 字），比較模型與 LLM 標籤：每篇框架數、各框架比例的差。
    若模型與標籤的差隨長度系統性變化，代表模型本身帶入了長度偏差。"""
    q = pd.qcut(meta["n_chars"], 5, labels=False, duplicates="drop")
    rows = []
    groups = [(f"Q{i + 1}", (q == i).to_numpy()) for i in sorted(q.dropna().unique())]
    groups += [(f"<= {chars_seen} 字", (meta["n_chars"] <= chars_seen).to_numpy()),
               (f"> {chars_seen} 字", (meta["n_chars"] > chars_seen).to_numpy())]
    for name, mask in groups:
        idx = np.flatnonzero(mask)
        r = {"group": name, "articles": len(idx), "chars_min": int(meta["n_chars"].iloc[idx].min()),
             "chars_max": int(meta["n_chars"].iloc[idx].max()),
             "frames_per_article_model": P[idx].sum(1).mean(), "frames_per_article_llm": L[idx].sum(1).mean()}
        for k, f in enumerate(FRAMES):
            r[f"diff_pp_{f}"] = 100 * (P[idx, k].mean() - L[idx, k].mean())
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------- M. 框架樣貌有多少來自主題 ----
def topic_words_news(root, meta, L, min_side=3):
    """整體差（today：有框架減沒框架的平均，標準化後）與主題內差（每個議題內有減沒，依 n1*n0/(n1+n0) 加權平均；
    議題只用兩模型一致的 CAP 主題、兩側各至少 min_side 篇）。與 S6 的 within_topic essence 同一個想法，
    這裡為了不 import S6 的內部程式另寫，只用單一主題（不含兩模型不一致時各 1/2 的權重）。"""
    rows_s5 = meta["row"].to_numpy()
    B = np.load(root / "s5/s5_bias_v1.npy", mmap_mode="r")
    X = np.asarray(B[rows_s5], dtype=np.float32)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    X = (X - mu) / sd
    Y = L.astype(np.float32)
    pos, neg = Y.sum(0), (1 - Y).sum(0)
    D = (Y.T @ X) / pos[:, None] - ((1 - Y).T @ X) / neg[:, None]
    num, W = np.zeros_like(D), np.zeros(len(FRAMES))
    for _, g in meta[meta["topic"].notna()].groupby("topic"):
        i = g.index.to_numpy()
        Yg, Xg = Y[i], X[i]
        n1, n0 = Yg.sum(0), (1 - Yg).sum(0)
        use = (n1 >= min_side) & (n0 >= min_side)
        if not use.any():
            continue
        d = (Yg.T @ Xg) / np.maximum(n1, 1)[:, None] - ((1 - Yg).T @ Xg) / np.maximum(n0, 1)[:, None]
        w = np.where(use, n1 * n0 / (n1 + n0), 0)
        num += w[:, None] * d
        W += w
    Wd = num / W[:, None]
    out = []
    for k, f in enumerate(FRAMES):
        d, w = D[k], Wd[k]
        top = np.argsort(-np.abs(d))[:20]
        out.append({"frame": f, "corr_d_within": float(np.corrcoef(d, w)[0, 1]),
                    "within_over_d_norm": float(np.linalg.norm(w) / np.linalg.norm(d)),
                    "top20_same_sign": int((np.sign(d[top]) == np.sign(w[top])).sum()),
                    "top20_within_over_d": float(np.median(w[top] / d[top]))})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output")
    ap.add_argument("--out")
    s6_source.add_args(ap)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "s8" / "yanxun"
    out.mkdir(parents=True, exist_ok=True)
    save = lambda df, n: df.round(4).to_csv(out / n, index=False, encoding="utf-8-sig")  # noqa: E731

    F = s6_source.load(root, a.s6, a.scope)
    meta, P, L, S = F.meta, F.P, F.L, F.S
    s2 = read_s2(root, meta["article_id"])
    meta = meta.merge(s2, on="article_id", how="left")
    print(f"S2 對到 {meta['n_chars'].notna().sum()} / {len(meta)} 篇")

    Kdf, n_pairs = reprints(meta, P.astype(bool), L.astype(bool), S)
    save(Kdf, "k_reprints.csv")
    Ldf = length_bias(meta, P, L)
    save(Ldf, "l_length.csv")
    Mdf = topic_words_news(root, meta, L)
    save(Mdf, "m_topic_words_news.csv")
    summary = {"source": F.source, "articles": int(len(meta)), "reprint_pairs": n_pairs, "reprints": Kdf.round(4).to_dict(orient="records"),
               "length_frames_per_article": Ldf[["group", "frames_per_article_model", "frames_per_article_llm"]]
               .round(3).to_dict(orient="records"),
               "topic_words_news_corr_median": float(Mdf["corr_d_within"].median()),
               "outlet_mean_chars": meta.groupby("outlet")["n_chars"].mean().round(0).to_dict()}
    (out / "local_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float),
                                            encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()
