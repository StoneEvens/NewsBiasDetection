"""評估節點 E1–E6b（方法定稿第 7 節）。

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
    node: str                 # E1、E2、E3、E4、E5、E6a、E6b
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
    """依 CAP codebook 分類準確。human_sample：人工抽樣標注，每列 article_id、cap_code。"""
    n = len(topics)
    agree = sum(1 for t in topics if t["agree"])
    out = [Metric("E2", "model_agreement", agree / n if n else None, n=n,
                  note="GPT 與 Gemma 主要議題代碼一致的比例")]
    if human_sample:
        final = {t["article_id"]: t["cap_code"] for t in topics}
        hits = [final.get(h["article_id"]) == h["cap_code"] for h in human_sample]
        out.append(Metric("E2", "human_agreement", sum(hits) / len(hits), n=len(hits)))
    # TODO（建幃定案）：門檻
    return out


# ---------------------------------------------------------------- E3 框架標注可信（S4）
def e3_frames_reliable(frames_llm: list[dict], gold: list[dict]) -> list[Metric]:
    """AI 標注接近人工，且不被主題帶著走。候選：與 gold 的一致性、同主題不同框架案例的表現。"""
    raise NotImplementedError("建幃定案衡量方式後實作")


# ---------------------------------------------------------------- E4 語意軸品質（S5）
def e4_axes_quality(axes, scores, frames_llm) -> list[Metric]:
    """語意軸覆蓋各框架、彼此不重複，且比隨機軸更好解釋。候選：區分軸數、軸間相關、隨機詞對軸比較。"""
    raise NotImplementedError("建幃定案衡量方式後實作")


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


NODES = {
    "E1": e1_data_usable, "E2": e2_topic_reliable, "E3": e3_frames_reliable,
    "E4": e4_axes_quality, "E5": e5_profiles_representative,
    "E6a": e6a_test_performance, "E6b": e6b_explanations,
}
