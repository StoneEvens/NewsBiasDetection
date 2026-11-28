"""讀取已對齊的原始／Topic-controlled 模型輸出，不訓練或選門檻。"""
import json
from pathlib import Path

from common.paths import data_path, latest_version


def load_inputs(path=None, min_per_class=None):
    if path is None:
        path = data_path("s6", "topic_control", latest_version("s6", "topic_control", "json"), "json")
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Topic Control 輸入必須是 JSON object")
    required = ("base_scores", "tc_scores", "real", "topics", "base_pred", "tc_pred", "frame_names", "article_ids")
    for key in required:
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Topic Control 缺少 list 欄位 {key}")
    ids = data["article_ids"]
    if (len(ids) != len(data["real"]) or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("article_ids 必須與 real 列數相同，且為唯一的非空字串")
    if min_per_class is not None:
        data["min_per_class"] = min_per_class
    return (data,), path
