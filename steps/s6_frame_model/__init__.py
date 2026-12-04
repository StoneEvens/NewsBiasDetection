"""S6 框架樣貌與判斷

負責人：棨翔
公開介面：其他步驟只能 import 這個檔案列出的函式，不要 import 本資料夾的其他模組。
"""
from __future__ import annotations



from steps.s6_frame_model.frames import run_compare, run_frames

# 樣貌、判斷結果、解釋的儲存格式待定案（協作規範 S6 待定案問題）。
# 原型的結果在 output/<dataset>/s6/（models/*.npz、frame_profiles、evaluation），
# 下面三個介面在下一步（原型的 step 9：全部文章的框架分數）實作。


def load_profiles(profile_version: int | None = None):
    """框架樣貌：frame_code × axis_id × feature -> value、weight。"""
    raise NotImplementedError("S6 定案後實作")


def load_predictions(model_version: int | None = None) -> list[dict]:
    """判斷結果：article_id、split、scores、pred_frames、threshold、model_version、profile_version。"""
    raise NotImplementedError("S6 定案後實作")


def predict(microframe):
    """全組共用介面：輸入一篇文章的 microframe，輸出 scores、pred_frames、contribution。

    contribution：每個框架 × 每條軸 × feature 的貢獻；同一篇、同一框架的貢獻加總
    必須等於該框架分數（E6b 會檢查）。參數與回傳的資料結構由負責人定案後補上。
    """
    raise NotImplementedError("S6 定案後實作")


__all__ = ["run_frames", "run_compare", "load_profiles", "load_predictions", "predict"]
