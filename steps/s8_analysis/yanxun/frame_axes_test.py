"""S8 小型測試：框架解釋用的語意軸（frame axes v0，彥勳，2026-12-08）。

問題：只用「依 Policy Frames Codebook 挑出的語意軸」解釋框架，是否比現在依 |essence| 從 1,023 條軸裡排出的
前幾名更對得上框架？判斷框架仍用 S6 的 pooled 模型，這裡只換「給人看的解釋軸」，F1 不變。

軸檔：steps/s8_analysis/yanxun/resources/frame_axes_v0.csv（74 條，每條屬於一個框架的一個子概念）。
來源欄：M = 教育部反義詞（candidates_zh_tw.xlsx），K = Kwak et al. (2021) FrameAxis 的 WordNet 反義詞
中譯（axes_zh.csv），S = 兩者都沒有、依 codebook 補的詞（要另外說明）。極點用 "/" 列同義詞，
軸向量 = 右極同義詞平均 − 左極同義詞平均（與 S5 相同）。

在 repo 根目錄執行：

    python -m steps.s8_analysis.yanxun.frame_axes_test            # 只用已在向量快取裡的詞
    python -m steps.s8_analysis.yanxun.frame_axes_test --embed    # 先補算缺的極點詞（需要載入 Qwen 模型）

做法
    1. 極點詞：沒有向量的詞先拿掉（--embed 則補算），某一極沒有詞就整條軸不用；記錄每個詞在語料的出現篇數。
    2. 文章分數：與 S5 (score) 相同，bias = 文章詞頻加權的「詞與軸的 cos」平均。
    3. 標籤：S4 的 LLM 標籤（L）與 S6 pooled 的 out-of-fold 預測（P），文章與 chain_eval.predictions() 相同。
    4. essence = 有該框架文章的平均 − 沒有的平均，軸先用 train 的平均與標準差標準化（與 S6 相同）。
       在 train 上算，test 上重算一次看是否重現。
    5. 每條軸檢查：
       - own_abs：在「自己的框架」的 |essence|；
       - own_rank：自己的框架在 14 個框架裡排第幾（1 = 這條軸最能區分的就是自己的框架）；
       - pct_vs_current：自己的框架裡，現有 1,023 條軸有多少比例的 |essence| 不小於它（越小越好）；
       - test_same_sign：test 上方向是否與 train 相同；
       - faithful_same_sign：用模型預測（P）算的 essence 是否與用 LLM 標籤（L）算的同方向。
    6. 框架層級：
       - recovered：只看某框架自己的軸，平均 |essence| 最大的是不是這個框架（14 選 1）；
       - 對照：現有做法（1,023 條軸依 |essence| 取前 5）有幾條是框架軸以外、而且 12/1 評為 0 分的，
         這一項要人工看，程式只輸出兩邊的前 5 條並排，寫在 frame_compare.csv。

輸出 output/s8/yanxun/frame_axes/：
    word_coverage.csv   每個極點詞：有沒有向量、出現篇數
    axis_checks.csv     每條軸的上述檢查
    frame_summary.csv   每個框架：軸數、recovered、own_rank 為 1 的比例、中位 pct_vs_current
    frame_compare.csv   每個框架：框架軸依 |essence| 前 5 與現有前 5 並排（給人工判讀）
    article_axes.csv    單篇解釋（test 文章）：每個「模型預測有」的框架，列出該框架的軸裡這篇 |z| 最大的幾條，
                        z = (這篇的 bias − train 平均) / train 標準差；toward = 這篇偏向的那一極；
                        agrees_with_frame = 這篇偏的方向與該框架 essence 方向相同（是在「像這個框架」的方向上）
    compare_current.csv 每個框架兩列：frame_axes_v0 與 current_top5（現有 1,023 條軸依 train |essence| 取前 5），
                        同一套指標；現有前 5 是在 train 上挑的，所以強度要看 test 欄（mean_own_abs_test）
    current_top_checks.csv  現有前 5 每條軸的 essence（train/test/預測）、own_rank、best_frame
    info.json           參數與篇數
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config
from common.frames import FRAME_NAMES
from steps.s5_microframe.axes import check_axes, pole_words
from steps.s5_microframe.embed import VectorStore
from steps.s5_microframe.score import bias_intensity
import scipy.sparse as sp
from steps.s8_analysis.yanxun.chain_eval import predictions

FRAMES = sorted(FRAME_NAMES)
HERE = Path(__file__).resolve().parent
CHUNK = 50000


class CacheStore(VectorStore):
    """讀資料包裡的向量快取 <root>/s5/embed/vectors/<模型>/（strings.txt + vectors.npy）。

    不用 VectorStore(cfg)：資料包是扁平結構（output/s5/...，不是 output/news/s5/...），而且快取是在
    伺服器上用本機路徑的模型名稱建的，資料夾名稱和本機 config 算出來的不同。"""

    def __init__(self, cfg, root):
        d = root / "s5" / "embed" / "vectors"
        subs = sorted(p for p in d.iterdir() if (p / "vectors.npy").exists()) if d.exists() else []
        if len(subs) != 1:
            raise RuntimeError(f"{d} 底下應該剛好有一個含 vectors.npy 的模型資料夾，找到 {len(subs)} 個")
        self.dir = subs[0]
        self.strings = (self.dir / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1]
        self.vectors = np.load(self.dir / "vectors.npy")
        self.index = {s: i for i, s in enumerate(self.strings)}
        self.e = cfg.get("embedding") or {}
        self.backend = self.e.get("backend", "sentence_transformers")
        self._embedder = None


def load_vocabulary(root):
    d = root / "s5" / "embed"
    if not (d / "doc_term.npz").exists():
        raise RuntimeError(f"找不到 {d / 'doc_term.npz'}：--root 要指到資料包（含 s5/embed/）")
    vocab = (d / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    return vocab, sp.load_npz(d / "doc_term.npz").tocsr(), \
        pd.read_csv(d / "docs.csv", dtype={"doc_id": str}, encoding="utf-8-sig")


def essence(Z, Y):
    """Z：篇數 x 軸（已標準化）；Y：篇數 x 框架（0/1）。回傳 框架 x 軸 的平均差。"""
    Y = np.asarray(Y, dtype=np.float64)
    pos, neg = Y.sum(0), (1 - Y).sum(0)
    return (Y.T @ Z) / np.maximum(pos, 1)[:, None] - ((1 - Y).T @ Z) / np.maximum(neg, 1)[:, None]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axes", default=str(HERE / "resources" / "frame_axes_v0.csv"))
    ap.add_argument("--root", default="output")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--embed", action="store_true", help="補算沒有向量的極點詞（需要模型，會寫進資料包的向量快取）")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "s8" / "yanxun" / "frame_axes"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)

    ax = pd.read_csv(a.axes, dtype=str, encoding="utf-8-sig").fillna("")
    problems = check_axes(ax)
    if problems:
        raise ValueError("軸檔有問題：\n  " + "\n  ".join(problems))
    bad = sorted(set(ax["frame"]) - set(FRAMES))
    if bad:
        raise ValueError(f"不認得的框架名稱：{bad}")

    # 1. 極點詞與向量
    store = CacheStore(cfg, root)
    words = sorted({w for c in ("left", "right") for v in ax[c] for w in pole_words(v)})
    if a.embed:
        store.ensure(words, "frame-axis pole words")
    vocab, F, docs = load_vocabulary(root)
    vi = {w: i for i, w in enumerate(vocab)}
    df_all = np.asarray((F > 0).sum(0)).ravel()
    cov = pd.DataFrame({"word": words,
                        "has_vector": [w in store.index for w in words],
                        "in_vocabulary": [w in vi for w in words],
                        "articles": [int(df_all[vi[w]]) if w in vi else 0 for w in words]})
    cov.to_csv(out / "word_coverage.csv", index=False, encoding="utf-8-sig")

    keep, vecs, used = [], [], []
    for i, r in ax.iterrows():
        L = [w for w in pole_words(r["left"]) if w in store.index]
        R = [w for w in pole_words(r["right"]) if w in store.index]
        if not L or not R:
            continue
        v = store.get(R).mean(0) - store.get(L).mean(0)
        vecs.append(v / np.linalg.norm(v))
        keep.append(i)
        used.append(("/".join(L), "/".join(R)))
    ax = ax.loc[keep].reset_index(drop=True)
    ax["left_used"], ax["right_used"] = [u[0] for u in used], [u[1] for u in used]
    A = np.vstack(vecs).astype(np.float64)

    # 2. 文章分數（與 S5 score 相同）
    S = np.empty((len(vocab), len(A)), dtype=np.float64)
    for j in range(0, len(vocab), CHUNK):
        S[j:j + CHUNK] = store.get(vocab[j:j + CHUNK]).astype(np.float64) @ A.T
    B, _, _ = bias_intensity(F, S)

    # 3. 標籤與文章
    meta, P, L = predictions(root)
    if len(B) != len(pd.read_csv(root / "s5/s5_score_rows_v1.csv", encoding="utf-8-sig")):
        raise RuntimeError("s5/embed/docs.csv 的篇數和 s5_score_rows_v1.csv 不同，列對不起來")
    X = np.asarray(B[meta["row"].to_numpy()], dtype=np.float64)
    Bold = np.load(root / "s5/s5_bias_v1.npy", mmap_mode="r")
    tr = (meta["split"] == "train").to_numpy()
    te = (meta["split"] == "test").to_numpy()
    if not tr.any() or not te.any():
        raise RuntimeError(f"找不到 train 或 test：split 的值有 {sorted(meta['split'].unique())}")

    def z(M, sel):
        mu, sd = M[sel].mean(0), M[sel].std(0)
        sd[sd == 0] = 1.0
        return (M - mu) / sd

    Z = z(X, tr)
    E_tr, E_te = essence(Z[tr], L[tr]), essence(Z[te], L[te])
    E_pred = essence(Z[te], P[te])
    R = meta["row"].to_numpy()
    Xo = np.asarray(Bold[R[tr]], dtype=np.float32)
    mu_o, sd_o = Xo.mean(0, dtype=np.float64), Xo.std(0, dtype=np.float64)
    sd_o[sd_o == 0] = 1.0
    E_old = essence((Xo - mu_o) / sd_o, L[tr])
    del Xo
    Zo_te = (np.asarray(Bold[R[te]], dtype=np.float64) - mu_o) / sd_o
    E_old_te, E_old_pred = essence(Zo_te, L[te]), essence(Zo_te, P[te])
    del Zo_te
    old_axes = pd.read_csv(root / "s5/s5_axes_v1.csv", encoding="utf-8-sig")

    # 4. 每條軸
    fi = {f: k for k, f in enumerate(FRAMES)}
    rows = []
    for j, r in ax.iterrows():
        k = fi[r["frame"]]
        a_abs = np.abs(E_tr[:, j])
        rows.append({**r.to_dict(),
                     "essence_own_train": E_tr[k, j], "own_abs": a_abs[k],
                     "own_rank": int((a_abs > a_abs[k]).sum() + 1),
                     "best_frame": FRAMES[int(a_abs.argmax())],
                     "pct_vs_current": float((np.abs(E_old[k]) >= a_abs[k]).mean()),
                     "essence_own_test": E_te[k, j],
                     "test_same_sign": bool(np.sign(E_te[k, j]) == np.sign(E_tr[k, j])),
                     "essence_own_pred_test": E_pred[k, j],
                     "faithful_same_sign": bool(np.sign(E_pred[k, j]) == np.sign(E_te[k, j])),
                     "toward": r["right_used"] if E_tr[k, j] > 0 else r["left_used"]})
    chk = pd.DataFrame(rows)
    chk.to_csv(out / "axis_checks.csv", index=False, encoding="utf-8-sig")

    # 5. 框架層級
    summ, comp = [], []
    for f in FRAMES:
        k, cols = fi[f], np.flatnonzero(ax["frame"].to_numpy() == f)
        if not len(cols):
            continue
        prof = np.abs(E_tr[:, cols]).mean(1)
        c = chk[chk["frame"] == f]
        summ.append({"frame": f, "axes": len(cols), "recovered": FRAMES[int(prof.argmax())] == f,
                     "recovered_as": FRAMES[int(prof.argmax())], "share_own_rank1": (c["own_rank"] == 1).mean(),
                     "median_pct_vs_current": c["pct_vs_current"].median(),
                     "share_test_same_sign": c["test_same_sign"].mean(),
                     "share_faithful": c["faithful_same_sign"].mean()})
        new_top = c.reindex(c["own_abs"].sort_values(ascending=False).index).head(a.top)
        old_top = np.argsort(-np.abs(E_old[k]))[: a.top]
        for i in range(a.top):
            comp.append({"frame": f, "rank": i + 1,
                         "frame_axis": new_top["axis_id"].iloc[i] if i < len(new_top) else "",
                         "frame_axis_toward": new_top["toward"].iloc[i] if i < len(new_top) else "",
                         "frame_axis_essence": new_top["essence_own_train"].iloc[i] if i < len(new_top) else np.nan,
                         "current_axis": old_axes.at[old_top[i], "axis_id"],
                         "current_essence": E_old[k, old_top[i]]})
    pd.DataFrame(summ).to_csv(out / "frame_summary.csv", index=False, encoding="utf-8-sig")

    # 5b. 同一套標準比較：框架軸 v0 vs 現有做法（1,023 條軸裡依 train |essence| 取前 top 條）
    def group_stats(Etr, Ete, Epr, k, cols):
        a_tr, a_te = np.abs(Etr[:, cols]), np.abs(Ete[:, cols])
        own_rank = (a_tr > a_tr[k]).sum(0) + 1
        return {"axes": len(cols),
                "recovered_train": FRAMES[int(a_tr.mean(1).argmax())] == FRAMES[k],
                "recovered_test": FRAMES[int(a_te.mean(1).argmax())] == FRAMES[k],
                "share_own_rank1": float((own_rank == 1).mean()),
                "mean_own_rank": float(own_rank.mean()),
                "mean_own_abs_train": float(a_tr[k].mean()),
                "mean_own_abs_test": float(a_te[k].mean()),
                "share_test_same_sign": float((np.sign(Ete[k, cols]) == np.sign(Etr[k, cols])).mean()),
                "share_faithful": float((np.sign(Epr[k, cols]) == np.sign(Ete[k, cols])).mean())}
    cmp_rows, cur_rows = [], []
    for f in FRAMES:
        k, cols = fi[f], np.flatnonzero(ax["frame"].to_numpy() == f)
        if not len(cols):
            continue
        cur = np.argsort(-np.abs(E_old[k]))[: a.top]
        cmp_rows.append({"frame": f, "group": "frame_axes_v0", **group_stats(E_tr, E_te, E_pred, k, cols)})
        cmp_rows.append({"frame": f, "group": f"current_top{a.top}", **group_stats(E_old, E_old_te, E_old_pred, k, cur)})
        for i, j in enumerate(cur, 1):
            a_tr = np.abs(E_old[:, j])
            cur_rows.append({"frame": f, "rank": i, "axis_id": old_axes.at[j, "axis_id"],
                             "essence_train": E_old[k, j], "essence_test": E_old_te[k, j],
                             "essence_pred_test": E_old_pred[k, j],
                             "own_rank": int((a_tr > a_tr[k]).sum() + 1), "best_frame": FRAMES[int(a_tr.argmax())]})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(out / "compare_current.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cur_rows).to_csv(out / "current_top_checks.csv", index=False, encoding="utf-8-sig")
    print(cmp.groupby("group").mean(numeric_only=True).T.to_string())
    pd.DataFrame(comp).to_csv(out / "frame_compare.csv", index=False, encoding="utf-8-sig")
    # 6. 單篇解釋（只讀，不影響 S6）
    art, te_idx = [], np.flatnonzero(te)
    frame_arr = ax["frame"].to_numpy()
    for i in te_idx:
        for f in FRAMES:
            k = fi[f]
            if not P[i, k]:
                continue
            cols = np.flatnonzero(frame_arr == f)
            for rank, j in enumerate(cols[np.argsort(-np.abs(Z[i, cols]))][: min(3, len(cols))], 1):
                art.append({**{c: meta.iloc[i][c] for c in meta.columns}, "pred_frame": f, "rank": rank,
                            "axis_id": ax.at[j, "axis_id"], "z": Z[i, j],
                            "toward": ax.at[j, "right_used"] if Z[i, j] > 0 else ax.at[j, "left_used"],
                            "agrees_with_frame": bool(np.sign(Z[i, j]) == np.sign(E_tr[k, j]))})
    pd.DataFrame(art).to_csv(out / "article_axes.csv", index=False, encoding="utf-8-sig")
    info = {"axes_file": a.axes, "axes_in_file": int(len(pd.read_csv(a.axes))), "axes_used": int(len(ax)),
            "pole_words": len(words), "words_without_vector": int((~cov["has_vector"]).sum()),
            "articles_train": int(tr.sum()), "articles_test": int(te.sum()), "labels": "S4 LLM (L); faithfulness uses S6 pooled OOF (P)"}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
