"""S3 交付檔：s3_topics_v<版本>.jsonl（D-020），由 cap.py 的兩個模型的答案組成。

    python -m steps.s3_topics.run deliver

每篇 s2_articles（最新版）一列：
- cap_code_<模型鍵>：cap.models 兩個模型各自的 CAP 主要議題代碼（整數；答案無效為 null）。
  模型鍵來自 config（Plan C，取代 D-020 的 cap_code_gpt、cap_code_gemma），讀取用 common.models。
  哪個模型是 gpt、哪個是 gemma 由 cap.deliver 的 gpt、gemma 指定（cap.models 的 key）。
- cap_code：兩者一致時的代碼，不一致或任一無效為 null。
- cap_label：cap_code 的中文名稱（例如 能源），cap_code 為 null 時為 null。
- agree：兩個模型給出相同且有效的代碼。
- in_scope：一律 true。研究範圍為全部主題（D-007），不再只挑特定主題。
- analysis_value：null（暫不使用）。
代碼 0 不是 CAP 類別，是另加的「無政策議題／其他」。

另寫 output/<dataset>/s3/topics.csv 給 S4（llm_labels）分組統計用：set=ours、doc_id（網址）、outlet、
topic（cap_code）、group（cap_label，null 時為 other）。
契約檢查（s3_topics 與 check_against_s2）沒過就不寫檔；檔案已存在時不覆蓋（內容有改請升
cap.deliver_version）。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from common.config import log
from common.contracts import check_against_s2, validate
from common.io import write_jsonl, write_sidecar
from common.models import CAP_PREFIX, config_keys
from common.paths import data_path
from steps.s3_topics.cap import HERE, label_names, load_categories


def read_labels(path: Path) -> dict[str, int | None]:
    """article_id -> code (int) or None when the answer was invalid. A later line wins."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[d["article_id"]] = int(d["labels"][0]) if d["valid"] and d["labels"] else None
    return out


def build_rows(s2_rows, labels: dict[str, dict], names: dict[int, str]) -> list[dict]:
    """labels: {model key: {article_id: code or None}} for the two models, in config order."""
    (k1, a1), (k2, a2) = labels.items()
    rows = []
    for a in s2_rows:
        g, m = a1.get(a["article_id"]), a2.get(a["article_id"])
        agree = g is not None and g == m
        code = g if agree else None
        rows.append({"article_id": a["article_id"], CAP_PREFIX + k1: g, CAP_PREFIX + k2: m,
                     "cap_code": code, "cap_label": names[code] if code is not None else None,
                     "agree": agree, "in_scope": True, "analysis_value": None})
    return rows


def run_deliver(cfg):
    from steps.s2_preprocess import load_articles

    c = cfg.get("cap") or {}
    d = c.get("deliver") or {}
    version = int(d.get("version", 1))
    names = label_names(load_categories(cfg.path(c.get("categories_file", HERE / "resources" / "cap" / "categories.json"))))
    cap_dir = cfg.step_dir("topics") / "cap"
    keys = config_keys(c, "cap")
    labels = {k: read_labels(cap_dir / f"labels_{k}.jsonl") for k in keys}
    s2 = load_articles()
    rows = build_rows(s2, labels, names)
    missing = sum(1 for r in rows if any(r["article_id"] not in v for v in labels.values()))
    if missing:
        raise RuntimeError(f"{missing} articles of s2_articles have no answer from one of the models; "
                           "run 'python -m steps.s3_topics.run cap' first")
    errs = validate("s3_topics", rows) + check_against_s2(rows, s2)
    if errs:
        raise RuntimeError("契約檢查未通過，未寫檔：\n  - " + "\n  - ".join(errs))
    out = data_path("s3", "topics", version)
    n = write_jsonl(out, rows)

    url = {a["article_id"]: a for a in s2}
    pd.DataFrame([{"set": "ours", "doc_id": url[r["article_id"]]["url"], "outlet": url[r["article_id"]]["outlet"],
                   "topic": "" if r["cap_code"] is None else r["cap_code"], "group": r["cap_label"] or "other"}
                  for r in rows]).to_csv(cfg.step_dir("topics") / "topics.csv", index=False, encoding="utf-8-sig")

    n_agree = sum(r["agree"] for r in rows)
    inv = tuple(sum(r[CAP_PREFIX + k] is None for r in rows) for k in keys)
    by = Counter(r["cap_label"] for r in rows if r["cap_label"])
    model_of = {m["key"]: m.get("model") for m in c.get("models") or []}
    write_sidecar(out, params={"version": version, "model_keys": {k: model_of[k] for k in keys},
                               "categories_file": str(c.get("categories_file", "")), "in_scope": "all true (D-007)",
                               "analysis_value": "null"},
                  n_rows=n, checks=['common.contracts.validate("s3_topics") 全部通過',
                                    "common.contracts.check_against_s2 與最新 s2_articles 一一對應"],
                  known_issues=[f"兩模型一致：{n_agree} 篇（{n_agree / n:.1%}），其餘 cap_code 為 null",
                                "答案無效：" + "、".join(f"{k} {v} 篇" for k, v in zip(keys, inv)),
                                "代碼 0 不是 CAP 類別（另加的無政策議題／其他）",
                                "一致者的分布：" + "、".join(f"{k} {v}" for k, v in by.most_common())])
    log.info("Wrote %d rows to %s (agree %d = %.1f%%; invalid %s)", n, out, n_agree,
             100 * n_agree / n, dict(zip(keys, inv)))
    return out
