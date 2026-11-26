"""E6a 補充：Evaluation 完整版 V3 的 Experiment 4（Topic Effect Control）。

只評估已取得的兩模型輸出，不訓練 Option 2、不調 threshold、不讀寫檔案。
"""
import math
from collections import defaultdict

from .e6a_checks import f1


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _difference(controlled, baseline):
    return controlled - baseline if controlled is not None and baseline is not None else None


def _topic_r2(values, topic_groups):
    """含截距的 Topic dummy OLS，擬合值等於各 Topic 內平均。"""
    overall_mean = sum(values) / len(values)
    sst = math.fsum((v - overall_mean) ** 2 for v in values)
    if sst == 0:
        return None

    sse = 0.0
    for indices in topic_groups.values():
        group_mean = sum(values[i] for i in indices) / len(indices)
        sse += math.fsum((values[i] - group_mean) ** 2 for i in indices)
    return 1 - sse / sst


def _auc(real, scores):
    """以平均名次計算 ROC-AUC；同分算半次，單一類別回傳 None。"""
    positive = sum(real)
    negative = len(real) - positive
    if positive == 0 or negative == 0:
        return None

    ordered = sorted(zip(scores, real))
    rank_sum = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        average_rank = (start + 1 + end) / 2
        rank_sum += average_rank * sum(y for _, y in ordered[start:end])
        start = end
    return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def topic_control(base_scores, tc_scores, real, topics, base_pred, tc_pred,
       min_per_class=5, frame_names=None):
    """比較未控制 Topic 的原始模型與 Topic-controlled（Option 2）模型。

    base_scores、tc_scores：N×K 連續分數；正式實驗 K=14。
    real：N×K 二元參考標籤；base_pred、tc_pred：各模型依凍結門檻產生的 N×K 0/1。
    topics：N 個單一主題，沿用 Stone 的 groups 或事先決定的 topic 層級。
    min_per_class：Within-topic 每個 Topic×Frame 正負例各需幾篇，預設 5。
    frame_names：可選，K 個框架名稱；建議使用 Stone 的 frames，保留原欄序。

    所有輸入必須是相同文章、相同列序、相同框架欄序；函式不負責依 ID 對齊。
    正式成績應使用相同 held-out test；若傳 valid／OOF，結果也只代表該批資料。
    """
    total = len(real)
    if total == 0:
        raise ValueError("Topic Control 至少需要一篇文章")
    if type(min_per_class) is not int or min_per_class < 1:
        raise ValueError("min_per_class 必須是正整數")

    frame_count = len(real[0])
    if frame_count == 0:
        raise ValueError("至少需要一個框架欄位")
    matrices = {
        "base_scores": base_scores, "tc_scores": tc_scores,
        "real": real, "base_pred": base_pred, "tc_pred": tc_pred,
    }
    for name, matrix in matrices.items():
        if len(matrix) != total or any(len(row) != frame_count for row in matrix):
            raise ValueError(f"{name} 必須與 real 具有相同的 N×K 維度")

    for name, matrix in (("real", real), ("base_pred", base_pred), ("tc_pred", tc_pred)):
        if any(v not in (0, 1) for row in matrix for v in row):
            raise ValueError(f"{name} 只能包含 0/1，不接受缺值")
    real = [[int(v) for v in row] for row in real]
    base_pred = [[int(v) for v in row] for row in base_pred]
    tc_pred = [[int(v) for v in row] for row in tc_pred]

    converted_scores = []
    for name, matrix in (("base_scores", base_scores), ("tc_scores", tc_scores)):
        try:
            values = [[float(v) for v in row] for row in matrix]
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} 必須包含有限數值") from error
        if any(not math.isfinite(v) for row in values for v in row):
            raise ValueError(f"{name} 含 NaN/Infinity；請先確認 Stone 模型的 ok 與有效框架，不可將缺值當 0")
        converted_scores.append(values)
    base_scores, tc_scores = converted_scores

    if len(topics) != total:
        raise ValueError("topics 的數量必須等於文章數")
    topic_groups = defaultdict(list)
    for i, topic in enumerate(topics):
        if not isinstance(topic, (str, int)) or isinstance(topic, bool) or str(topic).strip() == "":
            raise ValueError("topics 必須是非空字串或整數主題代碼，不接受缺值")
        topic_groups[topic].append(i)

    names = list(frame_names) if frame_names is not None else [f"frame_{k + 1}" for k in range(frame_count)]
    if len(names) != frame_count or any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != frame_count:
        raise ValueError("frame_names 必須是 K 個不重複的非空字串，順序與矩陣一致")

    print("E6a Topic Control：原始模型 F1")
    base_f1 = f1(base_pred, real)
    print("\nE6a Topic Control：Topic-controlled 模型 F1")
    tc_f1 = f1(tc_pred, real)

    per_frame = []
    within_topic = []
    excluded = []
    for k, frame in enumerate(names):
        y = [row[k] for row in real]
        base = [row[k] for row in base_scores]
        tc = [row[k] for row in tc_scores]
        base_r2 = _topic_r2(base, topic_groups)
        tc_r2 = _topic_r2(tc, topic_groups)
        base_auc = _auc(y, base)
        tc_auc = _auc(y, tc)
        per_frame.append({
            "frame_index": k + 1, "frame": frame, "positive": sum(y), "negative": total - sum(y),
            "label_topic_r2": _topic_r2(y, topic_groups),
            "baseline": {"topic_r2": base_r2, "roc_auc": base_auc, "f1": base_f1["per_frame_f1"][k]},
            "topic_controlled": {"topic_r2": tc_r2, "roc_auc": tc_auc, "f1": tc_f1["per_frame_f1"][k]},
            "delta": {"topic_r2": _difference(tc_r2, base_r2), "roc_auc": _difference(tc_auc, base_auc),
                      "f1": tc_f1["per_frame_f1"][k] - base_f1["per_frame_f1"][k]},
        })

        # 兩模型共用同一批 Topic×Frame 群組，不各自挑選可算的群組。
        for topic, indices in topic_groups.items():
            group_y = [y[i] for i in indices]
            positive = sum(group_y)
            negative = len(group_y) - positive
            row = {"topic": topic, "frame_index": k + 1, "frame": frame,
                   "positive": positive, "negative": negative}
            if min(positive, negative) < min_per_class:
                row["reason"] = "正例或負例未達 min_per_class"
                excluded.append(row)
                continue
            row["baseline_auc"] = _auc(group_y, [base[i] for i in indices])
            row["topic_controlled_auc"] = _auc(group_y, [tc[i] for i in indices])
            row["delta_auc"] = row["topic_controlled_auc"] - row["baseline_auc"]
            within_topic.append(row)

    summaries = {}
    for name, f1_result, auc_key in (("baseline", base_f1, "baseline_auc"),
                                     ("topic_controlled", tc_f1, "topic_controlled_auc")):
        r2_values = [r[name]["topic_r2"] for r in per_frame]
        auc_values = [r[name]["roc_auc"] for r in per_frame]
        summaries[name] = {
            **f1_result,
            # 文件定義為全部 K 框架的平均：若有常數分數，不暗中改分母。
            "mean_topic_r2": _mean(r2_values) if all(v is not None for v in r2_values) else None,
            "mean_defined_topic_r2": _mean(r2_values),
            "r2_defined_frames": sum(v is not None for v in r2_values),
            "mean_roc_auc": _mean(auc_values),
            "auc_defined_frames": sum(v is not None for v in auc_values),
            "within_topic_auc": _mean([r[auc_key] for r in within_topic]),
        }
    delta = {key: _difference(summaries["topic_controlled"][key], summaries["baseline"][key])
             for key in ("mean_topic_r2", "mean_roc_auc", "micro_f1", "macro_f1", "within_topic_auc")}
    label_r2 = [r["label_topic_r2"] for r in per_frame]

    print("\nE6a：Topic Control 比較（差值 = Topic-controlled - Baseline）")
    for key in delta:
        print(f"{key}：Baseline={summaries['baseline'][key]}，Topic-controlled={summaries['topic_controlled'][key]}，差值={delta[key]}")
    print(f"Within-topic 有效群組：{len(within_topic)}；排除群組：{len(excluded)}")

    return {
        "total": total, "frame_count": frame_count, "frame_names": names,
        "baseline": summaries["baseline"], "topic_controlled": summaries["topic_controlled"], "delta": delta,
        "label_reference": {
            "mean_topic_r2": _mean(label_r2) if all(v is not None for v in label_r2) else None,
            "mean_defined_topic_r2": _mean(label_r2), "r2_defined_frames": sum(v is not None for v in label_r2),
        },
        "per_frame": per_frame, "within_topic": within_topic,
        "within_topic_valid_groups": len(within_topic), "within_topic_excluded_groups": len(excluded),
        "excluded_groups": excluded, "min_per_class": min_per_class,
        "notes": [
            "依 Evaluation 完整版 V3 Experiment 4；這裡 Baseline 是未控制 Topic 的原始模型，不是 GPT-4o/SemEval。",
            "Topic R² 是同批資料的含截距 OLS 描述統計，不是因果解釋比例或跨樣本預測 R²。",
            "AUC 沒有正負兩類時為 None；R² 遇常數值為 None；F1 直接沿用 eval_e6a.f1 的零分母規則。",
            "Mean Topic R² 有任一未定義框架時為 None，另列有效框架平均與數量；AUC 依文件平均可計算框架。",
            "僅降低 R² 不足以判定成功；須同時判讀 AUC、F1 與 Within-topic AUC，未擅訂通過門檻。",
            "pred 須由 train/valid 已決定並凍結的門檻產生；函式不會在 test 調門檻。",
            "沒有訓練 Option 2；選做 paired bootstrap CI 尚未實作；不包含 TOPK、T3 或 Plausibility。",
        ],
    }
