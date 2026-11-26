"""研究方法 E6a：多標籤框架分類的 F1 評估。"""


def f1(pred, real):
    """計算多標籤 Micro-F1、Macro-F1 與各框架 F1。

    pred、real：已對齊的二維 0/1 清單。
    每列是一篇文章，每欄是一個框架；兩份資料的文章與框架順序必須相同。
    正式資料預期有 14 欄；函式依實際欄數計算，方便小樣本檢查。
    輸入必須是已決定的二元標籤，不是連續分數或框架代碼清單。
    """
    total = len(real)

    if len(pred) != total:
        raise ValueError("pred 與 real 的文章數必須相同")

    # Cook et al. (2025), arXiv v1 表 5，中文測試集的文獻參考值。
    # https://arxiv.org/html/2503.04439v1#S7.T5
    print("原論文 Baseline（中文 Micro-F1，文獻參考值）")
    print("GPT-4o zero-shot：0.560 ± 0.004")
    print("SemEval 訓練的 XLM-RoBERTa-base：0.584 ± 0.016")
    print("注意：這些不是本次重跑結果；不同測試集不能直接比較優劣。")
    print()

    if total == 0:
        print("F1 評估：資料為空，無法計算")
        return {
            "total": 0,
            "micro_f1": None,
            "macro_f1": None,
            "per_frame_f1": [],
        }

    frame_count = len(real[0])
    if frame_count == 0:
        raise ValueError("至少需要一個框架欄位")

    for predicted, actual in zip(pred, real):
        if len(predicted) != frame_count or len(actual) != frame_count:
            raise ValueError("每篇文章的 pred 與 real 必須具有相同的框架欄數")
        if any(value not in (0, 1) for value in predicted):
            raise ValueError("pred 只能包含 0 或 1，缺值不能當作 0")
        if any(value not in (0, 1) for value in actual):
            raise ValueError("real 只能包含 0 或 1，缺值不能當作 0")

    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_frame_f1 = []

    # 各框架分別計算 TP、FP、FN 與 F1。
    for frame in range(frame_count):
        tp = sum(p[frame] == 1 and r[frame] == 1 for p, r in zip(pred, real))
        fp = sum(p[frame] == 1 and r[frame] == 0 for p, r in zip(pred, real))
        fn = sum(p[frame] == 0 and r[frame] == 1 for p, r in zip(pred, real))

        denominator = 2 * tp + fp + fn
        frame_f1 = 2 * tp / denominator if denominator else 0.0
        per_frame_f1.append(frame_f1)

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Micro：先加總所有框架的 TP、FP、FN，再算一次 F1。
    denominator = 2 * total_tp + total_fp + total_fn
    micro_f1 = 2 * total_tp / denominator if denominator else 0.0

    # Macro：各框架 F1 的平均，包含本批沒有正例的框架。
    macro_f1 = sum(per_frame_f1) / frame_count

    print("多標籤框架 F1 評估")
    print(f"總篇數：{total}")
    print(f"框架數：{frame_count}")
    print(f"Micro-F1：{micro_f1:.4f}")
    print(f"Macro-F1：{macro_f1:.4f}")
    for frame, value in enumerate(per_frame_f1, 1):
        print(f"第 {frame} 欄框架 F1：{value:.4f}")

    return {
        "total": total,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "per_frame_f1": per_frame_f1,
    }
