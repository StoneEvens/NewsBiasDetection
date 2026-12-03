"""S4 交付檔：s4_frames_llm_v<版本>.jsonl（D-022），由 llm_labels 的投票結果組成。

    python -m steps.s4_frames.run deliver

讀 output/s4/llm_labels/vote_ours.csv（每篇每個框架：投票判定 0/1 與各模型的平均強度）
與最新的 s2_articles（網址 -> article_id），每篇一列：
- frames：投票判定使用的框架中，平均強度最高的至多 3 個（框架名稱，common.frames.FRAME_NAMES；
  強度相同時依 FRAME_KEYS 的順序）。
- frames_all：投票判定使用的全部框架，依平均強度由高到低。
- votes、agreement：協作規範與契約只規定型別、沒有定義，暫為 null（D-022）。
任一模型沒有答案的文章（投票為空）不放進交付檔，篇數寫進說明檔。
契約檢查沒過就不寫檔；檔案已存在時不覆蓋（內容有改請升 llm_labels.deliver_version）。
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from common.config import log
from common.contracts import validate
from common.frames import FRAME_NAMES, MAX_FRAMES_PER_ARTICLE
from common.io import write_jsonl, write_sidecar
from common.paths import data_path


def build_rows(vote: pd.DataFrame, id_of: dict[str, str]) -> tuple[list[dict], int]:
    """vote: vote_ours.csv（doc_id、每個框架的 0/1、mean_<框架>）。回傳 (rows, 沒有投票的篇數)。"""
    order = {f: i for i, f in enumerate(FRAME_NAMES)}
    present = vote[list(FRAME_NAMES)].to_numpy(dtype=float)
    mean = vote[[f"mean_{f}" for f in FRAME_NAMES]].to_numpy(dtype=float)
    ok = ~np.isnan(present).any(axis=1)
    rows = []
    for i in np.flatnonzero(ok):
        used = [f for j, f in enumerate(FRAME_NAMES) if present[i, j] == 1]
        used.sort(key=lambda f: (-mean[i, order[f]], order[f]))
        rows.append({"article_id": id_of[vote["doc_id"].iat[i]], "frames": used[:MAX_FRAMES_PER_ARTICLE],
                     "frames_all": used, "votes": None, "agreement": None})
    return rows, int((~ok).sum())


def run_deliver(cfg):
    from steps.s2_preprocess import load_articles

    version = int((cfg.get("llm_labels") or {}).get("deliver_version", 1))
    vote = pd.read_csv(cfg.step_dir("llm_labels") / "vote_ours.csv", encoding="utf-8-sig")
    id_of = {a["url"]: a["article_id"] for a in load_articles()}
    missing = set(vote["doc_id"]) - set(id_of)
    if missing:
        raise RuntimeError(f"{len(missing)} articles of vote_ours.csv are not in s2_articles (e.g. {sorted(missing)[:2]})")
    rows, no_vote = build_rows(vote, id_of)
    errs = validate("s4_frames_llm", rows)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s4", "frames_llm", version)
    n = write_jsonl(out, rows)
    n_all = Counter(len(r["frames_all"]) for r in rows)
    share = Counter(f for r in rows for f in r["frames_all"])
    write_sidecar(out, params={"version": version, "source": "output/s4/llm_labels/vote_ours.csv",
                               "frames": f"top {MAX_FRAMES_PER_ARTICLE} by mean strength (names)",
                               "frames_all": "every frame the vote marks present", "votes": "null (undefined)",
                               "agreement": "null (undefined)"},
                  n_rows=n, checks=['common.contracts.validate("s4_frames_llm") 全部通過'],
                  known_issues=[f"任一模型沒有答案、未放進交付檔：{no_vote} 篇",
                                f"frames_all 超過 {MAX_FRAMES_PER_ARTICLE} 個框架的文章：{sum(v for k, v in n_all.items() if k > MAX_FRAMES_PER_ARTICLE)} 篇；沒有框架的文章：{n_all[0]} 篇",
                                "各框架篇數（frames_all）：" + "、".join(f"{k} {v}" for k, v in share.most_common())])
    log.info("Wrote %d rows to %s (%d without a vote left out)", n, out, no_vote)
    return out
