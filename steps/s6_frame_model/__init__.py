"""S6 框架樣貌與判斷

負責人：棨翔
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations



from steps.s6_frame_model.frames import run_compare, run_frames
from steps.s6_frame_model.predict import load_predictions as _load_predictions
from steps.s6_frame_model.predict import predict as _predict
from steps.s6_frame_model.predict import run_predict

# 結果在 output/<dataset>/s6/：models/<名稱>.npz + .json（只用 train 學，Plan F）、frame_profiles、evaluation；
# 判斷結果（step 9，Plan F）：s6_predictions_v<版本>.jsonl 與 s6_contributions_v<版本>.jsonl（各有 .md 說明檔）。


def load_profiles(profile_version: int | None = None):
    """框架樣貌：frame_code × axis_id × feature -> value、weight。"""
    raise NotImplementedError("S6 定案後實作")


def load_predictions(model_version: str | None = None, dataset: str | None = None) -> list[dict]:
    """判斷結果：article_id、split、score_source、scores、probabilities、pred_frames、threshold、
    model_version、profile_version。model_version：只要這個模型的（None = 最新一版交付檔的全部）。"""
    return _load_predictions(model_version=model_version, dataset=dataset)


def predict(microframe=None, dataset: str | None = None, tokens=None, model: str | None = None) -> dict:
    """全組共用介面：輸入一篇文章的 microframe，輸出 scores、probabilities、pred_frames、contribution。

    microframe：{"bias": {axis_id: 分數}, "intensity": {...}}（只有 bias 時也可直接給 {axis_id: 分數}）。
    contribution：{框架: {"<feature>:<axis_id>": 貢獻}}，每個有 essence 的框架；同一篇、同一框架的貢獻
    加總等於該框架分數（E6b 會檢查）。模型是 S6 的最終模型（news：ours；cook：cook_coders）。
    model="ours_context"（Plan G：字詞權重與修飾詞）時改給 tokens（S2 的斷詞結果），不用 microframe。
    """
    return _predict(microframe, dataset=dataset, tokens=tokens, model=model)


__all__ = ["run_frames", "run_compare", "run_predict", "load_profiles", "load_predictions", "predict"]
