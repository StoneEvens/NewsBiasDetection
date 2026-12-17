"""藍綠框架差異的 3 張圖（彥勳，2026-12-17；12/8 組會報告「藍綠差異圖表」分頁）。

讀 lean_analysis.py 的輸出，畫：
  圖 1  藍綠三分組 vs「中央社＋公視 vs 五家商業媒體」：各量的解釋比例（主要結果的資料夾）
  圖 2  差異最大的三個框架：七家媒體的比例（依 square.news 分數由藍排到綠）
  圖 3  lean_share 怎麼算：以 Policy 為例（只用 test 的資料夾）

    python -m steps.s8_analysis.yanxun.lean_figures --main output/s8/yanxun/new/lean --test output/s8/yanxun/new/lean_test \
        --out output/s8/yanxun/new/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["ctinews", "tvbs", "ettoday", "cna", "pts", "ltn", "setn"]          # square.news 分數由藍到綠
ZH = {"ctinews": "中天", "tvbs": "TVBS", "ettoday": "ETtoday", "cna": "中央社", "pts": "公視", "ltn": "自由", "setn": "三立"}
GROUP = {"ctinews": "blue", "tvbs": "blue", "ettoday": "mid", "cna": "mid", "pts": "mid", "ltn": "green", "setn": "green"}
COLOR = {"blue": "#2b5c9e", "mid": "#9a9a9a", "green": "#2e8b57"}
GROUP_ZH = {"blue": "偏藍", "mid": "中間", "green": "偏綠"}
MEASURES = [("frames_raw", "框架比例"), ("frames_topic_mix", "框架：議題組成"), ("frames_beyond_topic", "框架：議題組成之外"),
            ("topics", "議題比例"), ("axes_raw", "語意軸（原始）"), ("axes_within_topic", "語意軸（同議題內）"),
            ("within_frame_all", "語意軸（同框架同議題內）")]
FRAME_ZH = {"Policy_prescription_and_evaluation": "Policy 政策處方與評估", "Capacity_and_resources": "Capacity 能力與資源",
            "Public_opinion": "Public_opinion 輿論"}
ORANGE = "#d9822b"


def _font():
    for f in ("Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC"):
        if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def fig1(main: Path, out: Path):
    dec = pd.read_csv(main / "all" / "decomposition.csv").set_index("measure")
    rows = [(lab, dec.loc[m, "lean_share"], dec.loc[m, "public_wire_vs_commercial_share"]) for m, lab in MEASURES if m in dec.index]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, l, p) in zip(y, rows):
        ax.plot([min(l, p), max(l, p)], [yi, yi], color="#dddddd", lw=1, zorder=1)
        ax.scatter(l, yi, color="black", s=40, zorder=3)
        ax.scatter(p, yi, color=ORANGE, s=40, zorder=3)
        ax.text(l, yi + 0.22, f"{l:.2f}", ha="center", fontsize=9)
        ax.text(p, yi + 0.22, f"{p:.2f}", ha="center", fontsize=9, color=ORANGE)
    ax.axvline(1 / 3, color="black", ls="--", lw=1)
    ax.axvline(1 / 6, color=ORANGE, ls=":", lw=1.2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("解釋的媒體差異比例")
    ax.scatter([], [], color="black", label="藍綠三分組（隨機平均 0.333，虛線）")
    ax.scatter([], [], color=ORANGE, label="中央社＋公視 vs 五家商業媒體（隨機平均 0.167，點線）")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig1_lean_vs_public.png", dpi=200)
    plt.close(fig)


def fig2(main: Path, out: Path, frames=None):
    ov = pd.read_csv(main / "all" / "outlet_values_frames_raw.csv", index_col=0)
    if frames is None:
        ss = ((ov - ov.mean()) ** 2).sum().sort_values(ascending=False)
        frames = ss.index[:3].tolist()
    fig, axs = plt.subplots(1, len(frames), figsize=(11, 3.8), sharey=True)
    for ax, f in zip(axs, frames):
        v = ov.loc[ORDER, f]
        ax.bar(range(len(ORDER)), v, color=[COLOR[GROUP[o]] for o in ORDER])
        for i, x in enumerate(v):
            ax.text(i, x + 0.6, f"{x:.0f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(ORDER)), [ZH[o] for o in ORDER], rotation=45, fontsize=9)
        ax.set_title(FRAME_ZH.get(f, f), fontsize=11)
    axs[0].set_ylabel("判為有這個框架的文章比例（%）")
    from matplotlib.patches import Patch
    axs[-1].legend(handles=[Patch(color=COLOR[g], label=GROUP_ZH[g]) for g in ("blue", "mid", "green")],
                   frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig2_top_frames.png", dpi=200)
    plt.close(fig)
    return frames


def fig3(test: Path, out: Path, frame="Policy_prescription_and_evaluation"):
    ov = pd.read_csv(test / "all" / "outlet_values_frames_raw.csv", index_col=0)[frame]
    m = ov.mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = {"blue": 0, "mid": 1, "green": 2}
    info = {}
    for g in ("blue", "mid", "green"):
        outs = [o for o in ORDER if GROUP[o] == g]
        gm = ov.loc[outs].mean()
        info[g] = gm
        ax.plot([xs[g] - 0.3, xs[g] + 0.3], [gm, gm], color=COLOR[g], lw=3)
        ax.text(xs[g] - 0.33, gm, f"組平均 {gm:.2f}", va="center", ha="right", fontsize=9, color=COLOR[g])
        for i, o in enumerate(outs):
            dx = (i - (len(outs) - 1) / 2) * 0.18
            ax.scatter(xs[g] + dx, ov[o], color=COLOR[g], s=45, zorder=3)
            ax.text(xs[g] + dx, ov[o] + 0.9, f"{ZH[o]} {ov[o]:.1f}", ha="center", fontsize=9)
    ax.axhline(m, color="black", ls="--", lw=1)
    ax.text(2.62, m, f"7 家平均 {m:.2f}", va="bottom", ha="right", fontsize=9)
    ax.set_xticks([0, 1, 2], [GROUP_ZH[g] for g in ("blue", "mid", "green")])
    ax.set_xlim(-0.95, 2.7)
    ax.set_ylim(min(ov.min(), m) - 3, ov.max() + 4)
    ax.set_ylabel("Policy 比例（%）")
    sst = float(((ov - m) ** 2).sum())
    ssl = sum(len([o for o in ORDER if GROUP[o] == g]) * (info[g] - m) ** 2 for g in info)
    ax.set_title(f"SS_lean {ssl:.1f} ÷ SS_total {sst:.1f} = {ssl / sst:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig3_policy_example.png", dpi=200)
    plt.close(fig)
    return {"mean": m, "group": info, "sst": sst, "ssl": ssl, "values": ov.to_dict()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--main", required=True, help="主要結果的 lean_analysis 輸出資料夾")
    p.add_argument("--test", required=True, help="只用 test 的 lean_analysis 輸出資料夾（圖 3）")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _font()
    fig1(Path(a.main), out)
    fr = fig2(Path(a.main), out)
    info = fig3(Path(a.test), out)
    print("圖 2 的框架：", fr)
    print("圖 3：", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()})


if __name__ == "__main__":
    main()
