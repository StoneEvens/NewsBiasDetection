"""每個交付檔的必要欄位與交付前檢查，對應協作規範第 3 節。

這裡是 I/O 規格的程式版本：規範文件改了，這裡要一起改，反過來也一樣。
改必要欄位前先在 decisions/ 開一份決策紀錄並在群組說，因為下游的程式依賴它。

可以多加欄位，但不能少、不能改名或改型別。
S5 之後只列「依賴鍵」，儲存格式定案後由負責人補上檢查。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

from common.frames import FRAME_NAMES, MAX_FRAMES_PER_ARTICLE

OUTLETS = {"ltn", "setn", "udn", "ctinews", "cna", "pts", "ettoday", "tvbs"}
SPLITS = {"train", "valid", "test"}


@dataclass
class Contract:
    name: str
    fields: dict[str, tuple]          # 欄位 -> 允許的 Python 型別（含 type(None) 代表可為 null）
    checks: list[Callable[[list[dict]], list[str]]] = field(default_factory=list)
    note: str = ""


STR, INT, FLOAT, BOOL, LIST, DICT, NULL = str, int, float, bool, list, dict, type(None)


# ---------- 交付前檢查（回傳錯誤訊息清單，空清單代表通過） ----------

def unique_ids(rows):
    dup = [k for k, v in Counter(r["article_id"] for r in rows).items() if v > 1]
    return [f"article_id 重複 {len(dup)} 個，例如 {dup[:3]}"] if dup else []


def nonempty_text(rows):
    bad = [r["article_id"] for r in rows if not r.get("text") or not r.get("tokens")]
    return [f"text 或 tokens 為空 {len(bad)} 篇，例如 {bad[:3]}"] if bad else []


def known_outlets(rows):
    bad = {r["outlet"] for r in rows} - OUTLETS
    return [f"未知的 outlet：{sorted(bad)}"] if bad else []


def dup_group_single_split(rows):
    seen = defaultdict(set)
    for r in rows:
        if r.get("dup_group") is not None:
            seen[r["dup_group"]].add(r["split"])
    bad = [g for g, s in seen.items() if len(s) > 1]
    return [f"dup_group 跨 split {len(bad)} 組，例如 {bad[:3]}"] if bad else []


def split_values(rows):
    bad = {r["split"] for r in rows} - SPLITS
    return [f"split 只能是 train、valid、test，出現 {sorted(bad)}"] if bad else []


def split_ratio(rows, target=(0.70, 0.20, 0.10), tol=0.02):   # D-019：依時間切 70/20/10
    n = len(rows) or 1
    c = Counter(r["split"] for r in rows)
    errs = []
    for s, t in zip(("train", "valid", "test"), target):
        got = c[s] / n
        if abs(got - t) > tol:
            errs.append(f"{s} 比例 {got:.3f}，目標 {t:.2f}±{tol}")
    return errs


def model_fields(rows):   # Plan C：兩個模型的 cap_code_<key>，key 來自 config（common.models）
    from common.models import CAP_PREFIX, N_MODELS, topic_keys
    if not rows:
        return []
    keys = topic_keys(rows[0])
    errs = []
    if len(keys) != N_MODELS:
        errs.append(f"應有 {N_MODELS} 個 {CAP_PREFIX}<模型鍵> 欄位，第 1 列有 {keys}")
    bad_keys = [r["article_id"] for r in rows if topic_keys(r) != keys]
    if bad_keys:
        errs.append(f"{CAP_PREFIX}<模型鍵> 欄位與第 1 列不同 {len(bad_keys)} 篇，例如 {bad_keys[:3]}")
    bad = [r["article_id"] for r in rows for k in keys
           if CAP_PREFIX + k in r and not (r[CAP_PREFIX + k] is None
                                           or (isinstance(r[CAP_PREFIX + k], int) and not isinstance(r[CAP_PREFIX + k], bool)))]
    if bad:
        errs.append(f"{CAP_PREFIX}<模型鍵> 應為整數或 null，{len(bad)} 篇不是，例如 {bad[:3]}")
    return errs


def vote_models(rows):   # Plan C：votes 的鍵是 config 的兩個模型鍵，每篇相同；強度 0–3
    from common.models import N_MODELS
    rows_v = [r for r in rows if r.get("votes") is not None]
    if not rows_v:
        return []
    keys = sorted(rows_v[0]["votes"])
    errs = []
    if len(keys) != N_MODELS:
        errs.append(f"votes 應有 {N_MODELS} 個模型鍵，第 1 列有 {keys}")
    bad = [r["article_id"] for r in rows_v if sorted(r["votes"]) != keys]
    if bad:
        errs.append(f"votes 的模型鍵與第 1 列不同 {len(bad)} 篇，例如 {bad[:3]}")
    names = set(FRAME_NAMES)
    bad = [r["article_id"] for r in rows_v for v in r["votes"].values()
           if not isinstance(v, dict) or set(v) != names
           or any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= 3 for x in v.values())]
    if bad:
        errs.append(f"votes 應為 14 個框架各自的強度 0–3，{len(bad)} 篇不是，例如 {bad[:3]}")
    return errs


def _frame_ok(c):
    """框架用名稱（common.frames.FRAME_NAMES，D-005、D-022）；舊的代碼 1–15 仍接受。"""
    if isinstance(c, str):
        return c in FRAME_NAMES
    return isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= 15


def frame_codes_valid(key, max_frames=MAX_FRAMES_PER_ARTICLE):
    def check(rows, limit=True):
        """limit=False：不檢查框架個數（Cook et al. 的標注者可標超過 3 個，Plan D）。"""
        errs = []
        for r in rows:
            codes = r[key]
            if any(not _frame_ok(c) for c in codes):
                errs.append(f"{r['article_id']} 的 {key} 有不認得的框架（名稱或 1–15 代碼）：{codes}")
            elif limit and max_frames is not None and len(codes) > max_frames:
                errs.append(f"{r['article_id']} 的 {key} 超過 {max_frames} 個")
        return errs[:20]
    check.__name__ = f"frame_codes_valid({key})"
    check.has_limit = max_frames is not None
    return check


def gold_two_annotators(rows):
    per = defaultdict(set)
    for r in rows:
        per[r["article_id"]].add(r["annotator"])
    bad = [a for a, s in per.items() if len(s) < 2]
    return [f"少於 2 位標注者的文章 {len(bad)} 篇，例如 {bad[:3]}"] if bad else []


def gold_final_consistent(rows):
    per = defaultdict(set)
    for r in rows:
        per[r["article_id"]].add(tuple(r["final_frames"]))
    bad = [a for a, s in per.items() if len(s) > 1]
    return [f"同一篇 final_frames 不一致 {len(bad)} 篇，例如 {bad[:3]}"] if bad else []


# ---------- 各交付檔的契約 ----------

CONTRACTS: dict[str, Contract] = {
    "s2_articles": Contract(
        "s2_articles",
        {
            "article_id": (STR,), "url": (STR,), "outlet": (STR,), "camp": (STR,),
            "medium": (STR,), "pub_day": (STR,), "month": (STR,),
            "section_raw": (STR, NULL), "title": (STR,), "text": (STR,), "n_chars": (INT,),
            "tokens": (LIST,), "dup_group": (STR, NULL), "split": (STR,),
        },
        [unique_ids, nonempty_text, known_outlets, split_values, dup_group_single_split,
         split_ratio],
    ),
    "s3_topics": Contract(
        "s3_topics",
        {
            "article_id": (STR,),
            "cap_code": (INT, NULL), "cap_label": (STR, NULL), "agree": (BOOL,),
            "in_scope": (BOOL,), "analysis_value": (INT, NULL),
        },
        [unique_ids, model_fields],
        note="另有兩個模型各自的 cap_code_<模型鍵>（鍵來自 config 的 cap.models，見 common.models）；"
             "另需與 s2_articles 一一對應：用 check_against_s2()。",
    ),
    "s4_frames_llm": Contract(
        "s4_frames_llm",
        # D-022：frames = 強度最高的至多 3 個框架（名稱），frames_all = 所有判定使用的框架；
        # votes = 各投票模型對 14 個框架的強度（0–3），鍵為模型鍵（Plan C），agreement 尚未定義，暫為 null。
        {"article_id": (STR,), "frames": (LIST,), "frames_all": (LIST,), "votes": (DICT, NULL),
         "agreement": (FLOAT, INT, NULL)},
        [unique_ids, frame_codes_valid("frames"), frame_codes_valid("frames_all", max_frames=None), vote_models],
        note="votes 的鍵是 config 的 cap.models 兩個模型鍵（S4 與 S3 同模型，D-021、D-024；common.models）。",
    ),
    "s4_gold": Contract(
        "s4_gold",
        {"article_id": (STR,), "annotator": (STR,), "frames": (LIST,), "final_frames": (LIST,)},
        [frame_codes_valid("frames"), frame_codes_valid("final_frames"), gold_two_annotators,
         gold_final_consistent],
    ),
    # S5 語意軸定義是小表，可用 CSV；文章分數格式待定，只規定依賴鍵。
    "s5_axes": Contract(
        "s5_axes",
        {"axis_id": (STR, INT), "pole_neg": (STR,), "pole_pos": (STR,), "source": (STR,),
         "included": (BOOL,)},
        note="文章分數依賴鍵：article_id、axis_id、feature（bias 或 intensity）、value。"
             "詞層級（Plan C）：s5_vocabulary_v<N>.txt（一行一詞）與 s5_word_scores_v<N>.npy（詞 × 軸，"
             "列 = 詞彙順序、欄 = s5_axes 順序），讀取用 steps.s5_microframe.load_words()。",
    ),
    "s7_metrics": Contract(
        "s7_metrics",
        {"node": (STR,), "metric": (STR,), "value": (FLOAT, INT, NULL),
         "threshold": (FLOAT, INT, NULL), "passed": (BOOL, NULL), "n": (INT, NULL),
         "note": (STR, NULL)},
    ),
}

# 下游直接使用、定案後不能改名的欄位（協作規範「前後依賴欄位一覽」）。
DEPENDENCY_KEYS = {
    "article_id": "S2 產生，所有步驟使用",
    "split": "S2 產生，S4、S6、S7 使用",
    "cap_code": "S3 產生，S4、S5、S8 使用",
    "in_scope": "S3 產生，S4、S5、S8 使用",
    "frame_code": "Policy Frames Codebook，S4、S6、S7、S8 使用",
    "axis_id": "S5 產生，S6、S7、S8 使用",
    "feature": "S5 產生（bias 或 intensity），S6、S7 使用",
    "axes_version": "S5 產生，S6、S7 使用",
    "profile_version": "S6 產生，S7、S8 使用",
    "model_version": "S6 產生，S7、S8 使用",
}


def check_fields(contract: Contract, rows: list[dict]) -> list[str]:
    errs = []
    for i, r in enumerate(rows):
        for f, types in contract.fields.items():
            if f not in r:
                errs.append(f"第 {i + 1} 列缺少欄位 {f}")
            elif not isinstance(r[f], types) or (BOOL not in types and isinstance(r[f], bool)):
                errs.append(f"第 {i + 1} 列 {f} 型別是 {type(r[f]).__name__}，"
                            f"應為 {'/'.join(t.__name__ for t in types)}")
        if len(errs) >= 20:
            errs.append("（錯誤過多，只列前 20 筆）")
            break
    return errs


# 只適用於我們的新聞（news）的檢查：Cook et al. 的資料是別的媒體，用他們自己的切分（Plan D，決定 4 Dec）；
# 每篇至多 3 個框架也只限 news（Cook 的標注者可標更多，s4_gold 照原樣保存）。
NEWS_ONLY = {"known_outlets", "split_ratio"}


def validate(name: str, rows: list[dict], dataset: str | None = None) -> list[str]:
    """回傳所有錯誤；空清單代表可以交付。dataset：news 或 cook，None = 這次執行的資料集。"""
    from common.paths import current_dataset
    dataset = dataset or current_dataset()
    contract = CONTRACTS[name]
    errs = check_fields(contract, rows)
    if errs:
        return errs  # 欄位不對時後面的檢查沒意義
    for chk in contract.checks:
        if dataset != "news" and getattr(chk, "__name__", "") in NEWS_ONLY:
            continue
        if dataset != "news" and getattr(chk, "has_limit", False):
            errs += chk(rows, limit=False)
            continue
        errs += chk(rows)
    return errs


def check_against_s2(rows: list[dict], s2_rows: list[dict]) -> list[str]:
    """下游檔與 s2_articles 的 article_id 必須一一對應（S3 的交付前檢查）。"""
    a, b = {r["article_id"] for r in rows}, {r["article_id"] for r in s2_rows}
    errs = []
    if a - b:
        errs.append(f"有 {len(a - b)} 個 article_id 不在 s2_articles")
    if b - a:
        errs.append(f"s2_articles 有 {len(b - a)} 篇沒有對應列")
    return errs
