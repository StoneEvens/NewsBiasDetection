"""框架之外的差異：同一個框架、同一個議題裡，不同媒體在語意軸上的差異（彥勳，2026-12-06）。

回答方法文件第 1 章「框架之外還有東西」：兩家媒體都被判為同一框架、報導同一議題時，microframe
是否還看得出它們切入角度的不同。說明與結果：docs/evaluation/logic_chain.md。

在 repo 根目錄執行（讀 output/ 的資料包與 output/s6 的 pooled 模型；分數矩陣約 760MB，記憶體約 2GB）：

    python -m steps.s8_analysis.yanxun.within_frame_axes

做法
    1. 框架判斷：與 chain_eval.py 相同（s6_source.py，--scope、--s6）。
    2. 每個「議題 x 框架」格子（議題只用兩模型一致的 CAP 主題，取最大的幾個議題），只看被判為該框架的文章，
       且只比較該格子裡至少 min_outlet 篇的媒體。
    3. 只看這個框架 |essence| 最大的 n_axes 條軸（與 S6 frame_essence_top20 同一排序；--ranking contribution
       改用貢獻 essence x 權重，見 chain_eval.py），標準化方式與模型相同
       （模型的 mu、sd）。每條軸算媒體之間的 eta 平方（媒體間變異占總變異的比例），
       並記下平均最高與最低的媒體與兩者的差（標準差單位）。
    4. 對照組：同一格子裡把媒體標籤隨機打亂，算同樣的 eta 平方最大值（重複 n_perm 次取平均），
       看實際的媒體差異是否大於隨機。

輸出 output/s8/yanxun/：
    e_within_frame_axes.csv   每個格子的每條軸：eta 平方、最高與最低的媒體、差
    e_within_frame_cells.csv  每個格子：篇數、媒體數、最大 eta 平方、隨機對照、最強的軸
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
COOK_N = 337


def eta2(z, groups):
    """z：篇數 x 軸；groups：每篇的媒體。回傳每條軸的 eta 平方。"""
    grand = z.mean(0)
    total = ((z - grand) ** 2).sum(0)
    between = np.zeros(z.shape[1])
    for g in np.unique(groups):
        m = groups == g
        between += m.sum() * (z[m].mean(0) - grand) ** 2
    return between / np.maximum(total, 1e-12)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="output")
    ap.add_argument("--out")
    ap.add_argument("--topics", type=int, default=6, help="取最大的幾個議題（不含無政策議題）")
    ap.add_argument("--n-axes", type=int, default=30, help="每個框架看前幾條軸")
    ap.add_argument("--ranking", choices=["essence", "contribution"], default="essence",
                    help="選軸的排序：|essence|（預設，與框架樣貌表一致）或貢獻 essence x 權重")
    ap.add_argument("--min-outlet", type=int, default=50, help="格子裡一家媒體至少幾篇才比較")
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--exclude", default="", help="排除的媒體，逗號分隔（例如 cna）")
    s6_source.add_args(ap)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "s8" / "yanxun"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    F = s6_source.load(root, a.s6, a.scope)
    m = F.model
    meta, P, E, W, mu, sd = F.meta, F.P.astype(bool), m.E, m.W, m.mu, m.sd
    if a.exclude:
        keep = ~meta["outlet"].isin(a.exclude.split(",")).to_numpy()
        meta, P = meta[keep].reset_index(drop=True), P[keep]
    axes = pd.read_csv(root / "s5/s5_axes_v1.csv", encoding="utf-8-sig")
    topics = [t for t in meta["topic"].value_counts().index if t != "無政策議題／其他"][: a.topics]

    B = np.load(root / "s5/s5_bias_v1.npy", mmap_mode="r")
    C = np.abs(E) if a.ranking == "essence" else E * W
    axis_rows, cell_rows = [], []
    for t in topics:
        in_t = (meta["topic"] == t).to_numpy()
        for k, f in enumerate(FRAMES):
            sel = np.flatnonzero(in_t & P[:, k])
            if not len(sel):
                continue
            outlets = meta["outlet"].to_numpy()[sel]
            vc = pd.Series(outlets).value_counts()
            ok = vc[vc >= a.min_outlet].index
            if len(ok) < 3:
                continue
            sel = sel[np.isin(outlets, ok)]
            outlets = meta["outlet"].to_numpy()[sel]
            cols = np.argsort(-C[k])[: a.n_axes]
            X = (np.asarray(B[meta["row"].to_numpy()[sel]][:, m.cols[cols]], dtype=np.float64) - mu[cols]) / sd[cols]
            e2 = eta2(X, outlets)
            perm = np.mean([eta2(X, rng.permutation(outlets)).max() for _ in range(a.n_perm)])
            means = pd.DataFrame(X).groupby(outlets).mean()
            for i, j in enumerate(cols):
                hi, lo = means[i].idxmax(), means[i].idxmin()
                aj = m.cols[j]
                axis_rows.append({"topic": t, "frame": f, "axis_id": axes.at[aj, "axis_id"],
                                  "frame_pole": axes.at[aj, "pole_pos"] if E[k, j] > 0 else axes.at[aj, "pole_neg"],
                                  "eta2": e2[i], "highest_outlet": hi, "lowest_outlet": lo,
                                  "gap_sd": means[i].max() - means[i].min(), "articles": len(sel)})
            b = int(np.argmax(e2))
            cell_rows.append({"topic": t, "frame": f, "articles": len(sel), "outlets": len(ok),
                              "max_eta2": e2.max(), "perm_max_eta2": perm, "ratio_to_perm": e2.max() / perm,
                              "top_axis": axes.at[m.cols[cols[b]], "axis_id"],
                              "highest_outlet": means[b].idxmax(), "lowest_outlet": means[b].idxmin(),
                              "gap_sd": means[b].max() - means[b].min()})
        print(f"{t}：完成")
    ax_df = pd.DataFrame(axis_rows).sort_values(["topic", "frame", "eta2"], ascending=[True, True, False])
    cell_df = pd.DataFrame(cell_rows).sort_values("max_eta2", ascending=False)
    ax_df.round(4).to_csv(out / "e_within_frame_axes.csv", index=False, encoding="utf-8-sig")
    cell_df.round(4).to_csv(out / "e_within_frame_cells.csv", index=False, encoding="utf-8-sig")
    print(cell_df.head(15).round(3).to_string(index=False))
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()
