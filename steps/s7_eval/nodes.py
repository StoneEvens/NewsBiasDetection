"""評估節點 E1–E6c（方法定稿第 7 節）。

設計原則：評估放在流程裡，不是最後才檢查。每個步驟的負責人在交付前自己跑對應節點，
結果寫進 s7_metrics 格式，在週一主會一起看。

每個節點是一個函式：輸入該步驟的交付資料（用各步驟 __init__.py 的 load 函式讀），
回傳 list[Metric]。衡量方式目前是候選，建幃定案後在函式內實作，
簽名與回傳格式不要改，其他人的腳本才不會壞。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass


@dataclass
class Metric:
    """s7_metrics 的一列。"""
    node: str                 # E1、E2、E3、E4、E5、E6a、E6b、E6c
    metric: str               # 指標名稱，例如 kappa、f1_macro、dup_rate
    value: float | None
    threshold: float | None = None
    passed: bool | None = None
    n: int | None = None
    note: str | None = None

    def row(self) -> dict:
        return asdict(self)


def _judge(value, threshold, higher_is_better=True):
    if value is None or threshold is None:
        return None
    return value >= threshold if higher_is_better else value <= threshold


# ---------------------------------------------------------------- E1 資料可用（S2，棨翔／士瑋）
def e1_data_usable(articles: list[dict]) -> list[Metric]:
    """資料乾淨、各媒體篇數足夠。已實作可直接算的部分；人工抽查殘留雜訊待補。"""
    n = len(articles)
    dup = sum(1 for a in articles if a.get("dup_group") is not None)
    per_outlet = Counter(a["outlet"] for a in articles)
    out = [Metric("E1", "dup_rate", dup / n if n else None, n=n,
                  note="屬於任一 dup_group 的文章比例")]
    out += [Metric("E1", f"n_articles_{o}", c, n=c) for o, c in sorted(per_outlet.items())]
    # TODO（建幃定案）：抽查殘留雜訊（廣告、署名、圖說）的比例與門檻
    return out


# ---------------------------------------------------------------- E2 主題分類可信（S3，士瑋）
def e2_topic_reliable(topics: list[dict], human_sample: list[dict] | None = None) -> list[Metric]:
    """與 evaluation_v2.s3_eval 對齊：雙模型 nominal alpha、全樣本共識率與計數。

    不使用已合併的 agree/cap_code 欄位代替兩模型標籤。
    human_sample 保留為可選的額外人工比較，不影響上述六個指標。
    """
    from steps.s7_eval.e2_checks import s3_eval
    out = e2_metrics(s3_eval(topics))
    if human_sample:
        final = {t["article_id"]: t["cap_code"] for t in topics}
        hits = [final.get(h["article_id"]) == h["cap_code"] for h in human_sample]
        out.append(Metric("E2", "human_agreement", sum(hits) / len(hits), n=len(hits)))
    return out


def e2_metrics(result) -> list[Metric]:
    overall = [Metric("E2", name, result[name],
                      n=result["valid_count"] if name == "alpha" else result["total"],
                      note=result["interpretation"] if name == "alpha" else
                      "與 evaluation_v2 一致；共識率分母包含缺值文章；一致性不等於分類正確率")
               for name in ("total", "valid_count", "missing_count", "consensus_count", "consensus_rate", "alpha")]
    return overall + [
        Metric("E2", f"alpha_topic_{code}", topic["alpha"], n=topic["n"], note=topic["name"])
        for code, topic in result["per_topic"].items()
    ] + [
        Metric("E2", f"agreement_rate_topic_{code}", topic["agreement_rate"], n=topic["n"], note=topic["name"])
        for code, topic in result["per_topic"].items()
    ]


# ---------------------------------------------------------------- E3 框架標注可信（S4）
def e3_frames_reliable(frames_llm: list[dict], gold: list[dict]) -> list[Metric]:
    """E3 雙模型一致性。人工 gold 比較由另一項評估處理。"""
    if gold is not None:
        raise NotImplementedError("E3 目前實作雙模型一致性，人工 gold 比較尚未接線")
    from steps.s7_eval.e3_checks import frame_agreement
    return e3_metrics(frame_agreement(frames_llm))


def e3_metrics(result) -> list[Metric]:
    overall = result["overall"]
    return [
        Metric("E3", "alpha", overall["alpha"], n=overall["n"],
               note="nominal α，合併全部文章 × 框架配對"),
        *(Metric("E3", f"alpha_{frame}", values["alpha"], n=values["n"])
          for frame, values in result["per_frame"].items()),
    ]


def e3_strength_metrics(result) -> list[Metric]:
    summaries = [("", result["overall"]),
                 *[(f"_{frame}", summary) for frame, summary in result["per_frame"].items()]]
    return [
        Metric("E3", f"{method}{suffix}", summary[method], n=summary["n"])
        for suffix, summary in summaries
        for method in ("ordinal_alpha", "linear_weighted_kappa", "exact_agreement_rate", "within_one_rate")
    ]


# ---------------------------------------------------------------- E4 語意軸品質（S5）
def evaluate_e4(axes, scores):
    """保留完整診斷結果，供 CLI 寫 JSON；與節點共用同一次計算邏輯。"""
    from steps.s7_eval.e4_checks import e4
    return e4(scores["values"], scores["article_ids"], axes,
              scores.get("expected_article_ids"), feature="bias")


def e4_axes_quality(axes, scores, frames_llm) -> list[Metric]:
    """診斷 S5 分數可用性與冗餘，不宣稱已驗證框架語意覆蓋或人工合理性。

    scores 是 S7 adapter 提供的 values、article_ids、expected_article_ids mapping。
    保留 frames_llm 參數以相容公開簽名；此診斷不使用框架標籤。
    """
    result = evaluate_e4(axes, scores)
    return [Metric(**row) for row in result["metrics"]]


# ---------------------------------------------------------------- E5 框架輪廓具代表性（S6）
def e5_profiles_representative(profiles, bootstrap_profiles=None) -> list[Metric]:
    """每個框架的輪廓穩定、彼此可區分、人看了合理。候選：重抽樣穩定度、框架間距離。"""
    raise NotImplementedError("建幃定案衡量方式後實作")


# ---------------------------------------------------------------- E6a 測試集表現（S6，建幃）
def e6a_test_performance(predictions: list[dict], labels: list[dict],
                         split: str = "valid") -> list[Metric]:
    """在沒看過的文章上標得準。調參數時用 split="valid"；split="test" 只在最終評估跑一次。"""
    raise NotImplementedError("建幃定案衡量方式後實作")


# ---------------------------------------------------------------- E6b 文章層級可解釋性（S6，建幃）
def e6b_explanations(predictions, contributions) -> list[Metric]:
    """解釋合理，且模型確實依賴這些語意軸。候選：Plausibility、Faithfulness、貢獻加總等於分數。"""
    raise NotImplementedError("建幃定案衡量方式後實作")


def evaluate_topic_control(data):
    """完整回傳格式與 evaluation_v2.topic_control 相同，額外來源資訊留在 sidecar。"""
    from steps.s7_eval.topic_control_checks import topic_control
    return topic_control(**{key: data[key] for key in (
        "base_scores", "tc_scores", "real", "topics", "base_pred", "tc_pred")},
        frame_names=data.get("frame_names"), min_per_class=data.get("min_per_class", 5))


def topic_control_metrics(result):
    """將彙整及逐框架指標轉成 S7 Metric，不丟棄完整 JSON。"""
    out = []
    for group in ("baseline", "topic_controlled", "delta", "label_reference"):
        for key, value in result[group].items():
            if key not in ("total", "per_frame_f1"):
                out.append(Metric("E6c", f"{group}.{key}", value, n=result["total"],
                                  note="與 evaluation_v2 相同；delta=控制後減原始，未設定成功門檻"))
    for row in result["per_frame"]:
        for group in ("baseline", "topic_controlled", "delta"):
            for key, value in row[group].items():
                out.append(Metric("E6c", f"{group}.{key}.{row['frame']}", value,
                                  n=result["total"], note="逐框架指標；未定義保留 null"))
    for key in ("within_topic_valid_groups", "within_topic_excluded_groups"):
        out.append(Metric("E6c", key, result[key], n=result["total"]))
    return out


def e6c_topic_control(data) -> list[Metric]:
    return topic_control_metrics(evaluate_topic_control(data))


# 保留舊 Python 函式名稱供既有 import 使用，CLI／Metric 統一使用 E6c。
e6a_topic_control = e6c_topic_control


NODES = {
    "E1": e1_data_usable, "E2": e2_topic_reliable, "E3": e3_frames_reliable,
    "E4": e4_axes_quality, "E5": e5_profiles_representative,
    "E6a": e6a_test_performance, "E6b": e6b_explanations,
    "E6c": e6c_topic_control,
}
