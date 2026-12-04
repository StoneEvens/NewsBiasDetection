"""S2 交付檔：把清理與斷詞的結果寫成協作規範的 s2_articles_v<版本>.jsonl（D-019）。

    python -m steps.s2_preprocess.run deliver

讀 output/<dataset>/s2/clean/ 與 output/<dataset>/s2/segment/，加上：
- article_id：媒體代碼_網址 SHA-1 前 10 碼（協作規範；之後所有步驟靠它對回文章）。
  管線內部的檔案仍用 doc_id（網址），兩者可用 article_id() 互換。
- camp、medium：resources/outlets.tsv。
- month：pub_day 的年月（台北時間）。
- dup_group：dedup.py，清理後全文的字元 5-gram Jaccard >= 0.8 且發布相隔 <= 3 天者同組，
  沒有重複的為 null。
- split：preprocess.split_method = month（預設，D-019）時依發布月份切，train 在前、valid 其次、test 最後，切點落在完整月份的邊界。
  preprocess.split_cuts 指定 valid 與 test 的起始月份；沒指定時，取文章累計比例最接近
  preprocess.split_ratios（70/20/10）的月份邊界。同一個 dup_group 的文章全部放進組內最早
  一篇所在的 split（切點附近的重複文章不會跨 split）。split_method = random 時以 seed 隨機抽成
  split_ratios 的比例，同組整組抽在一起（本機原型樣本只涵蓋 2026-01..2026-10，Plan C）；
  given 時沿用 S1 帶來的切分（Cook et al. 的 train、dev、test，dev 改稱 valid；Plan D）。
- 清理後全文或斷詞為空的文章不放進交付檔（契約不允許），篇數寫進說明檔。
契約檢查沒過就不寫檔；檔案已存在時不覆蓋（內容有改請升 preprocess.deliver_version）。
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd

from common.config import log, read_jsonl_gz
from common.contracts import validate
from common.io import write_jsonl, write_sidecar
from common.paths import data_path
from steps.s2_preprocess.dedup import dup_groups

SPLITS = ("train", "valid", "test")
RATIOS = (0.70, 0.20, 0.10)
HERE = Path(__file__).resolve().parent


def article_id(outlet: str, url: str) -> str:
    """媒體代碼_網址 SHA-1 前 10 碼，例如 ltn_3f2a9c01be。"""
    return f"{outlet}_{hashlib.sha1(url.encode('utf-8')).hexdigest()[:10]}"


def month_cuts(per_month: dict[str, int], ratios=RATIOS) -> tuple[str, str]:
    """(valid 的第一個月, test 的第一個月)：文章累計比例最接近 ratios 的月份邊界。"""
    months = sorted(per_month)
    total = sum(per_month.values())
    targets = (ratios[0] / sum(ratios), (ratios[0] + ratios[1]) / sum(ratios))
    bounds, cum = [], 0
    for m in months:
        bounds.append((cum / total, m))          # 這個月之前的文章比例
        cum += per_month[m]
    return tuple(min(bounds[1:], key=lambda b: abs(b[0] - t))[1] for t in targets)


def split_by_month(month: str, cuts: tuple[str, str]) -> str:
    return "train" if month < cuts[0] else "valid" if month < cuts[1] else "test"


def build(cfg) -> list[dict]:
    clean = {a["doc_id"]: a for a in read_jsonl_gz(cfg.step_dir("clean") / "articles.jsonl.gz")}
    tokens = {a["doc_id"]: a["tokens"] for a in read_jsonl_gz(cfg.step_dir("segment") / "articles.jsonl.gz")}
    pre = cfg.get("preprocess") or {}
    o = pd.read_csv(cfg.path(pre.get("outlets_file", HERE / "resources" / "outlets.tsv")), sep="\t",
                    comment="#").set_index("outlet")
    ids = sorted(d for d in clean if d in tokens and (clean[d].get("text") or "").strip() and tokens[d])
    build.dropped = len(clean) - len(ids)
    month = {d: str(clean[d]["pub_day"])[:7] for d in ids}

    dcfg = pre.get("dedup") or {}
    dup = dup_groups(({"doc_id": d, "pub_day": clean[d]["pub_day"], "text": clean[d]["text"]} for d in ids),
                     threshold=float(dcfg.get("threshold", 0.8)), max_days=int(dcfg.get("max_days", 3)),
                     shingle=int(dcfg.get("shingle", 5)), min_chars=int(dcfg.get("min_chars", 50)))

    ratios = tuple(pre.get("split_ratios") or RATIOS)
    method = str(pre.get("split_method", "month"))
    if method == "given":                         # cook: Cook et al.'s own split (Plan D); dev -> valid
        build.cuts, build.method, build.moved = None, method, 0
        given = {"train": "train", "dev": "valid", "valid": "valid", "test": "test"}
        split = {d: given[str(clean[d].get("split") or "")] for d in ids}
        return _rows(ids, clean, tokens, o, month, dup, split)
    if method == "random":                        # 本機原型樣本只有 10 個月，月份切不到 70/20/10
        build.cuts = None
        split = split_random(ids, dup, ratios, int(pre.get("seed", 42)))
        build.method, build.moved = method, 0
        return _rows(ids, clean, tokens, o, month, dup, split)
    if method != "month":
        raise ValueError(f"preprocess.split_method: month, random or given, not {method!r}")
    if pre.get("split_cuts"):
        cuts = tuple(str(x) for x in pre["split_cuts"])
    else:
        cuts = month_cuts(Counter(month.values()), ratios)
    build.cuts, build.method = cuts, method
    split = {d: split_by_month(month[d], cuts) for d in ids}
    group_split = {}                              # 每組放進組內最早一篇所在的 split
    for d in sorted(ids, key=lambda d: (clean[d]["pub_day"], d)):
        if dup[d]:
            group_split.setdefault(dup[d], split[d])
    build.moved = sum(1 for d in ids if dup[d] and split[d] != group_split[dup[d]])
    split = {d: group_split[dup[d]] if dup[d] else split[d] for d in ids}
    return _rows(ids, clean, tokens, o, month, dup, split)


def split_random(ids, dup, ratios=RATIOS, seed=42) -> dict[str, str]:
    """隨機切成 ratios 的比例；同一個 dup_group 整組抽在一起（不跨 split）。
    單位（整組或單篇）以 seed 打亂後依序填滿 train、valid，其餘為 test。"""
    import random
    units: dict[str, list[str]] = {}
    for d in sorted(ids):
        units.setdefault(dup[d] or d, []).append(d)
    order = sorted(units)
    random.Random(seed).shuffle(order)
    total = sum(ratios)
    bounds = (ratios[0] / total * len(ids), (ratios[0] + ratios[1]) / total * len(ids))
    split, done = {}, 0
    for u in order:
        s = "train" if done < bounds[0] else "valid" if done < bounds[1] else "test"
        for d in units[u]:
            split[d] = s
        done += len(units[u])
    return split


def _rows(ids, clean, tokens, o, month, dup, split) -> list[dict]:
    rows = []
    for d in ids:
        a = clean[d]
        rows.append({
            "article_id": article_id(a["outlet"], d), "url": d, "outlet": a["outlet"],
            "camp": str(o.at[a["outlet"], "camp"]), "medium": str(o.at[a["outlet"], "medium"]),
            "pub_day": str(a["pub_day"]), "month": month[d],
            "section_raw": a.get("section") or None, "title": a.get("title") or "",
            "text": a["text"], "n_chars": int(a["n_chars"]),
            "tokens": tokens[d], "dup_group": dup[d], "split": split[d]})
    return rows


def run_deliver(cfg):
    pre = cfg.get("preprocess") or {}
    version = int(pre.get("deliver_version", 1))
    rows = build(cfg)
    errs = validate("s2_articles", rows)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s2", "articles", version)
    n = write_jsonl(out, rows)
    by_split = Counter(r["split"] for r in rows)
    n_dup = sum(r["dup_group"] is not None for r in rows)
    how = {"month": "time, whole months", "random": "random (seeded), whole dup_groups",
           "given": "the dataset's own split (dev -> valid)"}[build.method]
    write_sidecar(out, params={"deliver_version": version, "split": how, "split_method": build.method,
                               "split_cuts": list(build.cuts) if build.cuts else None, "seed": pre.get("seed", 42), "split_ratios": list(pre.get("split_ratios") or RATIOS),
                               "dedup": pre.get("dedup") or {}, "exclude_outlets": pre.get("exclude_outlets") or []},
                  n_rows=n, checks=['common.contracts.validate("s2_articles") 全部通過'],
                  known_issues=[f"清理後全文或斷詞為空、未放進交付檔：{build.dropped} 篇",
                                "split 篇數：" + "、".join(f"{s} {by_split[s]}" for s in SPLITS),
                                f"在 dup_group 中的文章：{n_dup} 篇；因同組放同一 split 而移動的：{build.moved} 篇"])
    log.info("Wrote %d articles to %s (cuts %s; %s; moved %d for dup_group)", n, out, build.cuts,
             dict(by_split), build.moved)
    return out
