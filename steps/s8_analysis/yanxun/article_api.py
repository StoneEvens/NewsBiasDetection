"""單篇新聞分析 API（彥勳，2026-12-07）：輸入一篇新聞，輸出 microframe 分數、14 個框架的判斷與 essence 解釋。

流程與 S2、S5、S6 原型相同，只是一次一篇：

    文字 --CKIP 斷詞（S2 的 segment_cached、tidy_tokens）--> 詞
         --news 的詞彙表與詞分數、語料平均（S5 的 bias_intensity）--> 1,023 條軸的 bias
         --S6 模型（models/<名稱>.npz：mu、sd、weights、cutoff）--> 14 個框架分數與有無
         --essence（框架層級解釋，12/6 會議）--> 每個框架最強的軸，以及這篇在軸上的位置與帶動的詞

S6 的 `predict()` 公開介面還沒實作，這裡直接讀 S6 存下的模型檔（只讀檔案，不 import S6 內部模組）；
`predict()` 完成後改用公開介面。權重只用來判斷有無框架，不拿來解讀（12/6 會議）；
解釋只用 essence：「有這個框架的文章平均在這條軸上偏哪一端」，以及這篇文章是否也偏那一端。

用法（repo 根目錄）：

    python -m steps.s8_analysis.yanxun.article_api --file 新聞.txt          # 印出 JSON
    python -m steps.s8_analysis.yanxun.article_api --text "……" --top 5
    python -m steps.s8_analysis.yanxun.article_api --serve --port 8000     # HTTP API（需要 fastapi、uvicorn）

HTTP：POST /analyze，JSON {"text": "...", "title": "...", "tokens": [...], "top_axes": 10}
（text 與 tokens 擇一；給 tokens 就不斷詞）；GET /health、GET /frames。

在 Python 裡：

    from steps.s8_analysis.yanxun.article_api import ArticleAnalyzer
    result = ArticleAnalyzer().analyze(text="……")

需要的檔案（NBD_DATA，沒設定時是 repo 的 output/；也接受 output/news/ 底下的 Plan D 版面）：
    s5/embed/vocabulary.txt、s5/score/word_scores.npy、s5/score/corpus_mean.npy、s5/score/axes.csv
    （或 S5 交付檔 s5_vocabulary、s5_word_scores，S5 的 load_words()）
    s6/models/<模型>.npz 與 .json（預設 pooled：Cook 人工標籤加我們的 LLM 標籤，論證鏈評估用的同一個）

ours_context（S6 Plan G：字詞權重與修飾詞，12/16 起的最終模型；2026-12-17 加）：`--s6 <S6 資料夾>`
指定模型檔所在，`--context-data <Plan D 版面的 NBD_DATA>` 給 S6 公開介面 `predict(tokens=..., model="ours_context")`
讀 S5 詞層級檔與模型。分數與有無直接用 S6 的 predict()；解釋的軸位置用模型的讀法（字詞權重加權後的標準分數），
帶動的詞依 exp(omega) x 次數加權（不含修飾詞的調整）；百分位用模型留下的 20% 訓練文章（held_scores）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config
from common.frames import CODE_OF, FRAME_KEYS, FRAMES as FRAME_LABELS
from common.paths import REPO_ROOT, base_root
from steps.s2_preprocess import segment_cached, tidy_tokens
from steps.s5_microframe import bias_intensity

DEFAULT_MODEL = "pooled"
MIN_WORDS = 30          # S5 的 min_words_per_article：少於這麼多詞彙表內的詞，分數不穩，回傳時標 warning
FRAME_ZH = {
    "Economic": "經濟", "Capacity_and_resources": "能力與資源", "Morality": "道德",
    "Fairness_and_equality": "公平與平等", "Legality_Constitutionality_and_jurisprudence": "合法性、合憲性與司法",
    "Policy_prescription_and_evaluation": "政策處方與評估", "Crime_and_punishment": "犯罪與懲罰",
    "Security_and_defense": "安全與國防", "Health_and_safety": "健康與安全", "Quality_of_life": "生活品質",
    "Cultural_identity": "文化認同", "Public_opinion": "輿論", "Political": "政治",
    "External_regulation_and_reputation": "外部規範與聲譽",
}


def _find(root: Path, *parts: str) -> Path | None:
    """root/<parts> 或 root/news/<parts>（共用資料包是平的，Plan D 是每個資料集一個資料夾）。"""
    for base in (root, root / "news"):
        p = base.joinpath(*parts)
        if p.exists():
            return p
    return None


def _r(x, n=4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


class ArticleAnalyzer:
    """載入一次（詞分數約 660MB，用 mmap 開啟，只讀文章用到的列），之後每篇幾十毫秒（不含斷詞）。"""

    def __init__(self, model: str = DEFAULT_MODEL, root: str | Path | None = None, device: int | None = None,
                 s6_dir: str | Path | None = None, context_data: str | Path | None = None):
        self.root = Path(root) if root else base_root()
        self.model_name = model
        self.device = device
        self.s6_dir = Path(s6_dir) if s6_dir else None
        self.context_data = Path(context_data) if context_data else None
        self._load_s5()
        self._load_model(model)

    # ------------------------------------------------------------------ 載入 ----
    def _load_s5(self):
        vocab_p, ws_p = _find(self.root, "s5", "embed", "vocabulary.txt"), _find(self.root, "s5", "score", "word_scores.npy")
        mu_p, axes_p = _find(self.root, "s5", "score", "corpus_mean.npy"), _find(self.root, "s5", "score", "axes.csv")
        if not all((vocab_p, ws_p, mu_p, axes_p)):
            raise FileNotFoundError(
                f"{self.root} 裡找不到 S5 的 vocabulary.txt、word_scores.npy、corpus_mean.npy、axes.csv；確認 NBD_DATA")
        self.vocab = vocab_p.read_text(encoding="utf-8").split("\n")[:-1]
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.word_scores = np.load(ws_p, mmap_mode="r")
        self.corpus_mean = np.load(mu_p).astype(np.float64)
        self.axes = pd.read_csv(axes_p, dtype=str, encoding="utf-8-sig").fillna("")
        if self.word_scores.shape != (len(self.vocab), len(self.axes)) or len(self.corpus_mean) != len(self.axes):
            raise ValueError("S5 的詞彙表、詞分數、語料平均與軸數不一致")
        self.axis_col = {a: j for j, a in enumerate(self.axes["axis_id"])}
        info = _find(self.root, "s5", "score", "info.json")
        self.s5_info = json.loads(info.read_text(encoding="utf-8")) if info else {}

    def _load_model(self, name):
        if self.s6_dir:
            npz, meta = self.s6_dir / "models" / f"{name}.npz", self.s6_dir / "models" / f"{name}.json"
            npz, meta = (npz if npz.exists() else None), (meta if meta.exists() else None)
        else:
            npz, meta = _find(self.root, "s6", "models", f"{name}.npz"), _find(self.root, "s6", "models", f"{name}.json")
        if not npz or not meta:
            raise FileNotFoundError(f"{self.root} 裡找不到 S6 模型 s6/models/{name}.npz 與 .json")
        m = np.load(npz)
        self.meta = json.loads(meta.read_text(encoding="utf-8"))
        self.frames = list(self.meta["frames"])
        feats = self.meta["features"]
        if any(not f.startswith("bias:") for f in feats):
            raise ValueError(f"模型 {name} 用了 bias 以外的特徵；這個 API 只支援 features: bias")
        try:
            self.feat_cols = np.array([self.axis_col[f.split(":", 1)[1]] for f in feats])
        except KeyError as e:
            raise ValueError(f"模型 {name} 的軸 {e} 不在 S5 的軸表裡（軸表版本不同？）") from None
        self.feat_axes = [f.split(":", 1)[1] for f in feats]
        self.mu, self.sd = m["mu"].astype(np.float64), m["sd"].astype(np.float64)
        self.essence, self.weights = m["essence"].astype(np.float64), m["weights"].astype(np.float64)
        self.ok, self.cutoff, self.share = m["ok"].astype(bool), m["cutoff"].astype(np.float64), m["share"]
        self.context = "omega" in m.files
        if self.context:                     # ours_context：只有留下的 20% 訓練文章的分數是誠實的
            self.omega = m["omega"].astype(np.float64)
            self.train_scores, self.train_labels = m["held_scores"], m["held_labels"].astype(bool)
            if self.context_data is None:
                raise ValueError("ours_context 要給 context_data（Plan D 版面的 NBD_DATA，S6 predict() 讀模型與 S5 詞層級檔）")
        else:
            self.train_scores, self.train_labels = m["train_scores"], m["train_labels"].astype(bool)
        self._mu_f = self.corpus_mean[self.feat_cols]
        self._ax = self.axes.iloc[self.feat_cols].reset_index(drop=True)

    @cached_property
    def _seg_cfg(self):
        cfg = load_config(REPO_ROOT / "config.yaml")
        s = dict(cfg.get("segmentation") or {})
        if self.device is not None:
            s["device"] = self.device
        elif s.get("backend", "ckip") == "ckip":
            try:
                import torch
                s["device"] = 0 if torch.cuda.is_available() else -1
            except ImportError:
                s["device"] = -1
        return s

    @cached_property
    def _segmenter(self):
        """CKIP 只載入一次（S2 的 segment_cached 沒給 segmenter 時每次重建）。"""
        if self._seg_cfg.get("backend", "ckip") != "ckip":
            return None
        from ckip_transformers.nlp import CkipWordSegmenter
        name = self._seg_cfg.get("model", "bert-base")
        ws = CkipWordSegmenter(device=int(self._seg_cfg["device"]), model=name)
        safe = min(int(ws.tokenizer.model_max_length) - 3, 509)
        return lambda texts: ws(texts, batch_size=8, max_length=safe, use_delim=True, show_progress=False)

    # ------------------------------------------------------------------ 計算 ----
    def segment(self, text: str) -> list[str]:
        """CKIP 斷詞，結果快取在 <NBD_DATA>/s8/yanxun/segment_cache/（同一篇第二次不再斷）。"""
        cache = self.root / "s8" / "yanxun" / "segment_cache"
        keys, got, _, _ = segment_cached([text], self._seg_cfg, cache, self._segmenter)
        return tidy_tokens(got[keys[0]])[0]

    def microframe(self, tokens: list[str]):
        """(bias, 詞彙表內的詞與次數)。bias 是 1,023 條軸（S5 的軸順序），用 news 的語料平均（與 cook 同一尺度）。"""
        from collections import Counter
        import scipy.sparse as sp
        c = Counter(self.index[w] for w in tokens if w in self.index)
        if not c:
            raise ValueError("文章沒有任何詞在 S5 的詞彙表裡，無法計算分數")
        rows = np.array(sorted(c))
        counts = np.array([c[i] for i in rows], dtype=np.float64)
        S = np.asarray(self.word_scores[rows], dtype=np.float64)            # 只讀這篇用到的詞
        F = sp.csr_matrix(counts[None, :])
        B, I, _ = bias_intensity(F, S, mu=self.corpus_mean)
        return B[0].astype(np.float64), I[0].astype(np.float64), rows, counts, S

    def analyze(self, text: str | None = None, title: str | None = None, tokens: list[str] | None = None,
                top_axes: int = 10, top_words: int = 5) -> dict:
        if tokens is None:
            if not text or not text.strip():
                raise ValueError("要給 text 或 tokens")
            # S2 只斷內文（preprocess.include_title: false）；給了標題就放在前面一行，與 S4、Cook 相同
            tokens = self.segment(f"{title}\n{text}" if title else text)
        bias, intensity, rows, counts, S = self.microframe(tokens)
        n_vocab = int(counts.sum())

        x = bias[self.feat_cols]
        z = (x - self.mu) / self.sd
        score = self.weights @ z
        score[~self.ok] = np.nan
        with np.errstate(invalid="ignore"):
            present = (score >= self.cutoff) & np.isfinite(score)
        attn = None
        if self.context:
            z, score, present = self._context_scores(tokens)
            attn = np.exp(self.omega[rows])          # 字詞權重（每個詞彙詞 exp(omega)，文章內再正規化）

        frames = []
        for k, f in enumerate(self.frames):
            ts = self.train_scores[:, k]
            ts = ts[np.isfinite(ts)]
            pct = float((ts < score[k]).mean()) if np.isfinite(score[k]) and len(ts) else None
            pos = ts[self.train_labels[np.isfinite(self.train_scores[:, k]), k]]
            frames.append({
                "frame": f, "code": CODE_OF.get(f), "name_en": FRAME_LABELS.get(CODE_OF.get(f)),
                "name_zh": FRAME_ZH.get(f), "present": bool(present[k]), "score": _r(score[k]),
                "cutoff": _r(self.cutoff[k]), "margin": _r(score[k] - self.cutoff[k]),
                "percentile": _r(pct, 3),     # 這篇分數高於多少比例的訓練文章（out-of-fold 分數）
                "percentile_among_frame": _r(float((pos < score[k]).mean()), 3) if len(pos) and np.isfinite(score[k]) else None,
                "base_rate": _r(self.share[k]),
                "explanation": self._explain(k, z, rows, counts, S, top_axes, top_words, attn) if self.ok[k] else None,
            })
        # 各框架的分數尺度不同，分數減門檻不能跨框架比；排序用「在有這個框架的訓練文章中贏過多少比例」
        order = sorted(range(len(frames)), key=lambda k: (
            not frames[k]["present"], -(frames[k]["percentile_among_frame"] or 0), -(frames[k]["percentile"] or 0)))
        frames = [frames[k] for k in order]

        warnings = []
        if n_vocab < MIN_WORDS:
            warnings.append(f"詞彙表內的詞只有 {n_vocab} 個，少於 S5 收文章的門檻 {MIN_WORDS}，分數不穩")
        if present.sum() == 0:
            warnings.append("沒有框架超過門檻（訓練資料中約四分之一的無政策議題文章也是如此）")
        return {
            "model": {"name": self.model_name, "version": getattr(self, "model_version", None),
                      "labels": self.meta.get("labels"), "articles": self.meta.get("articles"),
                      "threshold": self.meta.get("threshold"), "essence": self.meta.get("essence"),
                      "axes": len(self.feat_cols), "axes_file_md5": self.s5_info.get("axis_file_md5")},
            "tokens": {"words": len(tokens), "vocabulary_words": n_vocab, "distinct_vocabulary_words": int(len(rows))},
            "pred_frames": [f["frame"] for f in frames if f["present"]],
            "frames": frames,
            "warnings": warnings,
            "note": "框架有無由權重判斷（S6 原型的門檻 share）；解釋只用 essence：有這個框架的文章平均偏向的一端，"
                    "以及這篇在同一條軸上的標準分數。essence 描述框架，不是模型判斷這篇的依據（12/6 會議）。",
        }

    def _context_scores(self, tokens):
        """ours_context：S6 公開介面 predict() 的分數與有無；讀法 z（字詞權重加權後的標準分數）由逐軸貢獻還原
        （貢獻 = z_j x weights[k, j]，對所有框架做最小平方）。"""
        from steps.s6_frame_model import predict as s6_predict
        old = os.environ.get("NBD_DATA")
        os.environ["NBD_DATA"] = str(self.context_data)
        try:
            r = s6_predict(tokens=list(tokens), model="ours_context", dataset="news")
        finally:
            if old is None:
                os.environ.pop("NBD_DATA", None)
            else:
                os.environ["NBD_DATA"] = old
        self.model_version = r["model_version"]
        names = [f"bias:{a}" for a in self.feat_axes]
        C = np.array([[r["contribution"][f][n] for n in names] if f in r["contribution"] else np.zeros(len(names))
                      for f in self.frames])
        W = self.weights
        z = (C * W).sum(0) / np.maximum((W ** 2).sum(0), 1e-300)
        score = np.array([r["scores"][f] if r["scores"][f] is not None else np.nan for f in self.frames], dtype=float)
        present = np.array([f in r["pred_frames"] for f in self.frames])
        return z, score, present

    def _explain(self, k, z, rows, counts, S, top_axes, top_words, attn=None):
        """依 |essence| 取這個框架最強的軸；每條軸給 essence 偏向的一端、這篇的 z、是否同向，以及這篇裡把分數推向那一端最多的詞。
        attn（ours_context 的字詞權重）有給時，每個詞的推力依 exp(omega) x 次數加權。"""
        e = self.essence[k]
        idx = np.argsort(-np.abs(e))[:top_axes]
        wc = counts * attn if attn is not None else counts
        n = wc.sum()
        out, agree_w = [], []
        for j in idx:
            a = self._ax.iloc[j]
            col = self.feat_cols[j]
            toward_right = e[j] > 0
            # 每個詞對 bias 偏離語料平均的貢獻：f(w) (s(w,a) - mu_a) / n，取往 essence 方向推的詞
            d = wc * (S[:, col] - self._mu_f[j]) / n
            d = d if toward_right else -d
            best = np.argsort(-d)[:top_words]
            words = [{"word": self.vocab[rows[i]], "count": int(counts[i]), "push": _r(d[i], 5)} for i in best if d[i] > 0]
            same = bool(np.sign(z[j]) == np.sign(e[j])) if z[j] != 0 else False
            agree_w.append(abs(e[j]) * (1 if same else -1))
            out.append({
                "axis_id": self.feat_axes[j], "left": a["left"], "right": a["right"],
                "toward": a["right"] if toward_right else a["left"],
                "essence": _r(e[j]),                    # 有框架與沒框架文章的標準化平均差
                "article_z": _r(z[j], 3),               # 這篇在這條軸上的標準分數（相對訓練文章）
                "article_toward": a["right"] if z[j] > 0 else a["left"],
                "agrees": same,
                "words": words,
            })
        agreement = float(np.sum([w for w in agree_w if w > 0]) / np.sum(np.abs(agree_w))) if agree_w else None
        return {"axes": out, "agreement": _r(agreement, 3)}   # 前幾條軸中與框架同向的比例（以 |essence| 加權）

    def frame_table(self, top_axes: int = 10) -> list[dict]:
        """每個框架的 essence 前幾條軸（與 S6 的 frame_essence_top20 同一排序），給前端畫說明。"""
        out = []
        for k, f in enumerate(self.frames):
            idx = np.argsort(-np.abs(self.essence[k]))[:top_axes] if self.ok[k] else []
            out.append({"frame": f, "code": CODE_OF.get(f), "name_zh": FRAME_ZH.get(f), "cutoff": _r(self.cutoff[k]),
                        "base_rate": _r(self.share[k]),
                        "axes": [{"axis_id": self.feat_axes[j], "left": self._ax.iloc[j]["left"],
                                  "right": self._ax.iloc[j]["right"],
                                  "toward": self._ax.iloc[j]["right" if self.essence[k, j] > 0 else "left"],
                                  "essence": _r(self.essence[k, j])} for j in idx]})
        return out


# ------------------------------------------------------------------------ HTTP ----
def _request_model():
    """HTTP 請求的格式（放在模組層級：本檔有 from __future__ import annotations，FastAPI 要解析得到型別）。"""
    from pydantic import BaseModel, Field

    class Req(BaseModel):
        text: str | None = Field(None, description="新聞內文")
        title: str | None = Field(None, description="標題（選填，放在內文前一行一起斷詞）")
        tokens: list[str] | None = Field(None, description="已斷好的詞（給了就不斷詞）")
        top_axes: int = Field(10, ge=1, le=50)
        top_words: int = Field(5, ge=0, le=20)

    return Req


def create_app(analyzer: ArticleAnalyzer | None = None):
    from fastapi import FastAPI, HTTPException

    Req = _request_model()
    app = FastAPI(title="NewsBiasDetection 單篇新聞框架分析", version="0.1")
    state = {"a": analyzer}

    def get():
        if state["a"] is None:
            state["a"] = ArticleAnalyzer(os.environ.get("NBD_S6_MODEL", DEFAULT_MODEL))
        return state["a"]

    @app.get("/health")
    def health():
        a = get()
        return {"ok": True, "model": a.model_name, "axes": len(a.feat_cols), "frames": len(a.frames)}

    @app.get("/frames")
    def frames(top_axes: int = 10):
        return get().frame_table(top_axes)

    def analyze(r):
        try:
            return get().analyze(r.text, r.title, r.tokens, r.top_axes, r.top_words)
        except ValueError as e:
            raise HTTPException(422, str(e))

    analyze.__annotations__ = {"r": Req}           # 真正的型別，不是字串
    app.post("/analyze")(analyze)
    return app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--text")
    g.add_argument("--file", help="UTF-8 文字檔：內文（第一行可用 --title-first-line 當標題）")
    g.add_argument("--serve", action="store_true")
    p.add_argument("--title")
    p.add_argument("--title-first-line", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL, help="s6/models/ 底下的模型名稱（pooled、cook_coders、ours、ours_context）")
    p.add_argument("--s6", help="S6 資料夾（模型檔在 <s6>/models/）；預設在 NBD_DATA 找 s6/")
    p.add_argument("--context-data", help="ours_context：Plan D 版面的 NBD_DATA（news/s5 詞層級檔、news/s6/models）")
    p.add_argument("--top", type=int, default=10, help="每個框架列幾條 essence 軸")
    p.add_argument("--device", type=int, help="CKIP 用的 GPU；-1 = CPU（預設有 CUDA 用 0，沒有用 CPU）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    analyzer = ArticleAnalyzer(a.model, device=a.device, s6_dir=a.s6, context_data=a.context_data)
    if a.serve:
        import uvicorn
        uvicorn.run(create_app(analyzer), host=a.host, port=a.port)
        return
    text, title = a.text, a.title
    if a.file:
        text = Path(a.file).read_text(encoding="utf-8")
        if a.title_first_line:
            title, _, text = text.partition("\n")
    if text is None:
        text = sys.stdin.read()
    json.dump(analyzer.analyze(text, title, top_axes=a.top), sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
