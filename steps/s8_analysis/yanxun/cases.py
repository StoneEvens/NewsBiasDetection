"""個案展示：同一議題、不同媒體的報導，各丟進單篇新聞分析 API（彥勳，2026-12-07）。

個案清單在 `resources/cases.csv`（議題、媒體、標題、網址；來源是組內整理的「News Collection」試算表）。
`cap_topic` 欄是彥勳依 S3 的 CAP 類別定義（steps/s3_topics/resources/cap/categories.json）替每個議題指定的主題，
只用來算 intensity 的同主題百分位；這些文章沒有經過 S3，沒有模型標的主題。
這些文章不在本機語料（S2 v2）裡，全文從原網頁抓（用新聞蒐集工具的 `twnews.http` 與 `twnews.extract`），
存在 output/，不進 repo。方法與數字的意思：docs/evaluation/single_article_method.md。

    python -m steps.s8_analysis.yanxun.cases            # 抓網頁（已抓過的不再抓）、分析、寫結果
    python -m steps.s8_analysis.yanxun.cases --offline  # 只用已抓的全文

輸出：
    output/s8/yanxun/cases/articles.jsonl.gz   抓下的標題與全文（不進 repo）
    output/s8/yanxun/cases/results.json        每篇 API 的完整回傳
    output/s8/yanxun/cases/articles.csv        每篇一列：判斷出的框架、最明顯的框架與它的 essence 軸
    output/s8/yanxun/cases/scores.csv          每篇 x 14 個框架：分數、門檻、分數減門檻、百分位、框架內立場與百分位
    output/s8/yanxun/cases/standout.csv        每篇 x 10 條最突出的軸：z、偏向、推動詞、涵蓋它的框架
    docs/evaluation/case_results.md            上面的結果整理成表（只有標題與數字，沒有全文）
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

from common.frames import FRAME_NAMES
from common.paths import REPO_ROOT, base_root
from steps.s8_analysis.yanxun.article_api import FRAME_ZH, ArticleAnalyzer

HERE = Path(__file__).resolve().parent
CASES = HERE / "resources" / "cases.csv"
DOC = REPO_ROOT / "docs" / "evaluation" / "case_results.md"
OUTLETS = ["三立", "聯合報", "TVBS", "中央社"]
SEP = "／"            # 框架名稱裡有頓號（合法性、合憲性與司法），清單用全形斜線分隔


def read_cases():
    with open(CASES, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch(cases, out_dir, offline=False):
    """url -> {title, text}；已抓過的讀檔，其餘抓網頁。"""
    store = out_dir / "articles.jsonl.gz"
    have = {}
    if store.exists():
        with gzip.open(store, "rt", encoding="utf-8") as f:
            have = {r["url"]: r for r in map(json.loads, f)}
    todo = [c["url"] for c in cases if c["url"] not in have]
    if todo and offline:
        raise SystemExit(f"{len(todo)} 篇還沒抓（去掉 --offline）")
    if todo:
        sys.path.insert(0, str(REPO_ROOT / "tools" / "news_collection"))
        from twnews.extract import extract
        from twnews.http import PoliteClient
        client = PoliteClient("Mozilla/5.0 (course research project; news framing)", delay=1.5)
        for u in todo:
            r = client.get(u)
            rec = extract(r.text, u) if r.ok else {}
            if not rec.get("text"):
                print(f"抓不到全文：{u}", file=sys.stderr)
                continue
            have[u] = {"url": u, "title": rec.get("title"), "text": rec["text"],
                       "published_at": str(rec.get("published_at") or "")}
        with gzip.open(store, "wt", encoding="utf-8") as f:
            for r in have.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return have


def fmt(frames):
    return SEP.join(FRAME_ZH[f] for f in frames) or "（無）"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--offline", action="store_true")
    p.add_argument("--model", default="pooled")
    p.add_argument("--s6", help="S6 資料夾（模型檔在 <s6>/models/），例如 output/s6_no_topic")
    p.add_argument("--context-data", help="ours_context：Plan D 版面的 NBD_DATA（見 article_api.py）")
    p.add_argument("--root", help="資料包資料夾（S5 詞分數），預設 NBD_DATA 或 output/")
    p.add_argument("--out", help="輸出資料夾，預設 <root>/s8/yanxun/cases")
    p.add_argument("--doc", help="結果文件，預設 docs/evaluation/case_results.md")
    a = p.parse_args(argv)

    root = Path(a.root) if a.root else base_root()
    out = Path(a.out) if a.out else root / "s8" / "yanxun" / "cases"
    out.mkdir(parents=True, exist_ok=True)
    store = root / "s8" / "yanxun" / "cases"                 # 全文只抓一次，各模型共用
    store.mkdir(parents=True, exist_ok=True)
    cases = read_cases()
    texts = fetch(cases, store, a.offline)
    an = ArticleAnalyzer(a.model, root=root, s6_dir=a.s6, context_data=a.context_data)
    frames = sorted(FRAME_NAMES)

    results, art_rows, score_rows, standout_rows = {}, [], [], []
    for c in cases:
        t = texts.get(c["url"])
        if not t:
            continue
        r = an.analyze(text=t["text"], title=t["title"] or c["title"], top_axes=5, top_words=3,
                       cap_topic=c.get("cap_topic") or None)
        results[c["url"]] = r
        top = r["frames"][0] if r["frames"][0]["present"] else None
        axes = top["explanation"]["axes"][:3] if top else []
        art_rows.append({
            "issue": c["issue"], "outlet": c["outlet"], "title": c["title"],
            "pred_frames": fmt(r["pred_frames"]), "n_frames": len(r["pred_frames"]),
            "top_frame": FRAME_ZH[top["frame"]] if top else "", "top_margin": top["margin"] if top else "",
            "top_percentile_among_frame": top["percentile_among_frame"] if top else "",
            "top_axes": "；".join(f'{x["left"]}｜{x["right"]} → {x["toward"]}（z {x["article_z"]:+.2f}，'
                                  f'{"同向" if x["agrees"] else "反向"}）' for x in axes),
            "top_agreement": top["explanation"]["agreement"] if top else "",
            "top_words": "、".join(w["word"] for w in axes[0]["words"]) if axes else "",
            "top_stance": top["stance"]["value"] if top else "",
            "top_stance_percentile": top["stance"]["percentile_among_frame"] if top else "",
            "intensity": r["intensity"]["value"], "intensity_percentile": r["intensity"]["percentile"],
            "intensity_percentile_top_frame": r["intensity"]["percentile_among_top_frame"],
            "cap_topic": (r["intensity"]["cap_topic"] or {}).get("label", ""),
            "intensity_percentile_cap": (r["intensity"]["cap_topic"] or {}).get("percentile", ""),
            "uncovered_standout": sum(x["uncovered"] for x in r["standout_axes"]),
            "vocabulary_words": r["tokens"]["vocabulary_words"], "url": c["url"]})
        for i, x in enumerate(r["standout_axes"], 1):
            standout_rows.append({"issue": c["issue"], "outlet": c["outlet"], "rank": i, "axis_id": x["axis_id"],
                                  "left": x["left"], "right": x["right"], "article_z": x["article_z"],
                                  "article_toward": x["article_toward"],
                                  "words": "、".join(w["word"] for w in x["words"]),
                                  "in_frames": SEP.join(FRAME_ZH[f] for f in x["in_frames"]),
                                  "uncovered": x["uncovered"], "url": c["url"]})
        by = {f["frame"]: f for f in r["frames"]}
        for f in frames:
            x = by[f]
            score_rows.append({"issue": c["issue"], "outlet": c["outlet"], "frame": f, "frame_zh": FRAME_ZH[f],
                               "score": x["score"], "cutoff": x["cutoff"], "margin": x["margin"],
                               "present": x["present"], "percentile": x["percentile"],
                               "percentile_among_frame": x["percentile_among_frame"],
                               "stance": x["stance"]["value"] if x["stance"] else None,
                               "stance_percentile_among_frame": x["stance"]["percentile_among_frame"] if x["stance"] else None,
                               "url": c["url"]})

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("articles.csv", art_rows), ("scores.csv", score_rows), ("standout.csv", standout_rows)):
        with open(out / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    doc = Path(a.doc) if a.doc else DOC
    write_doc(cases, results, art_rows, an, doc)
    print(f"{len(results)} 篇；結果在 {out}，整理在 {doc}")


def write_doc(cases, results, art_rows, an, doc=DOC):
    issues = list(dict.fromkeys(c["issue"] for c in cases))
    by_issue = {}
    for c in cases:
        if c["url"] in results:
            by_issue.setdefault(c["issue"], {})[c["outlet"]] = results[c["url"]]
    L = ["# 個案展示結果：同一議題、不同媒體",
         "",
         "由 `python -m steps.s8_analysis.yanxun.cases` 產生，不要手改。方法與每個數字的意思見 "
         "[single_article_method.md](single_article_method.md)。",
         "",
         f"模型：S6 `{an.model_name}`（{an.meta.get('labels')}，{an.meta.get('articles'):,} 篇，"
         f"門檻規則 `{an.meta.get('threshold')}`）。個案清單：`steps/s8_analysis/yanxun/resources/cases.csv`，"
         f"{len(results)} 篇、{len(issues)} 個議題。全文從原網頁抓，沒經過 S2 清理；聯合報不在訓練資料裡。",
         "",
         "## 1. 議題 x 媒體：判斷出的框架",
         "",
         "每格依「百分位（同框架文章中）」由高到低排；括號是這篇在有這個框架的訓練文章裡贏過多少比例。"
         "「共同」是四家都判出的框架，「獨有」是只有一家判出的框架。",
         "",
         "| 議題 | " + " | ".join(OUTLETS) + " | 共同 | 獨有 |",
         "|---" * (len(OUTLETS) + 3) + "|"]
    for i in issues:
        d = by_issue.get(i, {})
        cells, sets = [], {}
        for o in OUTLETS:
            if o not in d:
                cells.append("（沒有）")
                continue
            pres = [f for f in d[o]["frames"] if f["present"]]      # API 已依同框架百分位排好
            sets[o] = {f["frame"] for f in pres}
            cells.append("<br>".join(f'{FRAME_ZH[f["frame"]]}（{f["percentile_among_frame"]:.0%}）' for f in pres)
                         or "（無）")
        common = set.intersection(*sets.values()) if sets else set()
        only = [f"{FRAME_ZH[f]}（{o}）" for o, s in sets.items() for f in sorted(s)
                if sum(f in t for t in sets.values()) == 1]
        L.append(f"| {i} | " + " | ".join(cells) + f" | {fmt(sorted(common))} | {SEP.join(only)} |")
    L += ["", "## 2. 逐篇：最明顯的框架與它的 essence 軸", "",
          "「最明顯」= 同框架百分位最高的框架（第 1 節每格的第一個）。軸寫成「左｜右 → 框架偏向的一端（這篇的 z，是否同向）」；"
          "同向比例是前 5 條軸以 |essence| 加權；帶動的詞是第 1 條軸上把這篇推向框架那一端最多的詞。", "",
          "| 議題 | 媒體 | 標題 | 判斷出的框架 | 最明顯 | 前 3 條 essence 軸 | 同向比例 | 帶動的詞 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in art_rows:
        L.append(f'| {r["issue"]} | {r["outlet"]} | {r["title"]} | {r["pred_frames"]} | {r["top_frame"]} | '
                 f'{r["top_axes"]} | {r["top_agreement"]} | {r["top_words"]} |')
    pct = lambda x: "" if x in (None, "") else f"{x:.0%}"     # noqa: E731
    L += ["", "## 3. 逐篇：框架內立場與整體偏離強度", "",
          "「框架內立場」：每個判出的框架，前 5 條 essence 軸上 Σ e·z / Σ|e|，正值 = 比一般訓練文章更往框架典型的那一端；"
          "括號是在有這個框架的訓練文章中贏過多少比例。依同框架百分位排序（與第 1 節相同）。"
          "「強度」= 全部軸 z 的均方根；三個百分位分別和全部訓練文章、標籤有最明顯框架的訓練文章、"
          "同一 CAP 主題的訓練文章比（主題是 `cases.csv` 的 `cap_topic` 欄，人工指定）。", "",
          "| 議題 | 媒體 | 框架內立場 | 強度 | 百分位：全部 | 最明顯框架 | CAP 主題 |",
          "|---|---|---|---|---|---|---|"]
    for c in cases:
        r = results.get(c["url"])
        if not r:
            continue
        it = r["intensity"]
        st = "<br>".join(f'{FRAME_ZH[f["frame"]]} {f["stance"]["value"]:+.2f}（{pct(f["stance"]["percentile_among_frame"])}）'
                         for f in r["frames"] if f["present"] and f["stance"]) or "（無）"
        cap = it["cap_topic"] or {}
        L.append(f'| {c["issue"]} | {c["outlet"]} | {st} | {it["value"]:.2f} | {pct(it["percentile"])} | '
                 f'{(FRAME_ZH[it["top_frame"]] + " " + pct(it["percentile_among_top_frame"])) if it["top_frame"] else ""} | '
                 f'{cap.get("label") or ""} {pct(cap.get("percentile"))} |')
    L += ["", "## 4. 逐篇：框架外最突出的軸", "",
          "不限框架，這篇 |z| 最大的軸，這裡列前 5 條（完整 10 條在 `output/s8/yanxun/cases/standout.csv`）。"
          "格式「左｜右 → 這篇偏向的一端（z）：推動詞」；標 ★ 的軸不在任何框架的前 30 條 essence 軸裡（codebook 沒涵蓋的特色）。"
          "「未涵蓋」是前 10 條裡標 ★ 的條數。", "",
          "| 議題 | 媒體 | 最突出的 5 條軸 | 未涵蓋 |", "|---|---|---|---|"]
    for c in cases:
        r = results.get(c["url"])
        if not r:
            continue
        cells = "<br>".join(f'{"★" if x["uncovered"] else ""}{x["left"]}｜{x["right"]} → {x["article_toward"]}'
                            f'（{x["article_z"]:+.2f}）：{"、".join(w["word"] for w in x["words"])}'
                            for x in r["standout_axes"][:5])
        L.append(f'| {c["issue"]} | {c["outlet"]} | {cells} | {sum(x["uncovered"] for x in r["standout_axes"])} |')
    doc.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
