"""單篇新聞分析 API（彥勳，2026-12-07）：輸入一篇新聞，輸出 microframe 分數、14 個框架的判斷與 essence 解釋。

流程與 S2、S5、S6 原型相同，只是一次一篇：

    文字 --CKIP 斷詞（S2 的 segment_cached、tidy_tokens）--> 詞
         --news 的詞彙表與詞分數、語料平均（S5 的 bias_intensity）--> 1,023 條軸的 bias
         --S6 模型（models/<名稱>.npz：mu、sd、weights、cutoff）--> 14 個框架分數與有無
         --essence（框架層級解釋，12/6 會議）--> 每個框架最強的軸，以及這篇在軸上的位置與帶動的詞
         --訓練文章的 z（參考分布）--> 框架內立場 stance、整體偏離強度 intensity、框架外最突出的軸 standout_axes

S6 的 `predict()` 公開介面還沒實作，這裡直接讀 S6 存下的模型檔（只讀檔案，不 import S6 內部模組）；
`predict()` 完成後改用公開介面。權重只用來判斷有無框架，不拿來解讀（12/6 會議）；
解釋只用 essence：「有這個框架的文章平均在這條軸上偏哪一端」，以及這篇文章是否也偏那一端。

用法（repo 根目錄）：

    python -m steps.s8_analysis.yanxun.article_api --file 新聞.txt          # 印出 JSON
    python -m steps.s8_analysis.yanxun.article_api --text "……" --top 5
    python -m steps.s8_analysis.yanxun.article_api --serve --port 8000     # HTTP API（需要 fastapi、uvicorn）

HTTP：POST /analyze，JSON {"text": "...", "title": "...", "tokens": [...], "top_axes": 10, "cap_topic": "12"}
（text 與 tokens 擇一；給 tokens 就不斷詞；cap_topic 選填，CAP 代碼或 S3 的中文名稱）；GET /health、GET /frames。

在 Python 裡：

    from steps.s8_analysis.yanxun.article_api import ArticleAnalyzer
    result = ArticleAnalyzer().analyze(text="……")

需要的檔案（NBD_DATA，沒設定時是 repo 的 output/；也接受 output/news/ 底下的 Plan D 版面）：
    s5/embed/vocabulary.txt、s5/score/word_scores.npy、s5/score/corpus_mean.npy、s5/score/axes.csv
    （或 S5 交付檔 s5_vocabulary、s5_word_scores，S5 的 load_words()）
    s6/models/<模型>.npz 與 .json（預設 pooled：Cook 人工標籤加我們的 LLM 標籤，論證鏈評估用的同一個）
    百分位的參考分布（只有 stance、intensity 的百分位需要，缺了只少百分位）：s5/s5_bias_v1.npy、s5_axes_v1.csv、
    s5_score_rows_v1.csv、s4/s4_frames_llm_v2.jsonl、s4/cook/bias.npy 與 axes.csv、s3/s3_topics_v1.jsonl；
    第一次算完存在 <NBD_DATA>/s8/yanxun/reference/<模型>.npz（約 25MB），之後直接讀。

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
STANCE_AXES = 5         # 框架內立場用每個框架 |essence| 最大的幾條軸
COVER_AXES = 30         # 「框架涵蓋的軸」= 每個框架 |essence| 前 30 條
STANDOUT_AXES = 10      # 框架外最突出的軸：|z| 最大的幾條
STANDOUT_WORDS = 3
REF_VERSION = 1         # 參考分布快取的格式版本；算法改了就加一，舊快取自動重算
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
        # 每個框架 |essence| 最大的 STANCE_AXES 條（立場用）與 COVER_AXES 條（突出軸的 in_frames 用）
        order = np.argsort(-np.abs(self.essence), axis=1, kind="stable")
        self.stance_idx = order[:, :STANCE_AXES]
        self.cover = [set(order[k, :COVER_AXES].tolist()) if self.ok[k] else set() for k in range(len(self.frames))]

    def stance_of(self, Z):
        """框架內立場：每個框架前 STANCE_AXES 條 essence 軸上，Σ e·z / Σ|e|。Z 是 (文章數, 軸數) 或一篇 (軸數,)。
        |e|·sign(e)·z = e·z，所以是以 |essence| 加權、往框架那一端為正的 z 平均。"""
        Z = np.atleast_2d(Z)
        out = np.full((Z.shape[0], len(self.frames)), np.nan)
        for k in range(len(self.frames)):
            if not self.ok[k]:
                continue
            idx = self.stance_idx[k]
            e = self.essence[k, idx]
            out[:, k] = Z[:, idx] @ e / np.abs(e).sum()
        return out

    @staticmethod
    def intensity_of(Z):
        """整體偏離強度：全部軸 z 的均方根 sqrt(mean z²)。"""
        Z = np.atleast_2d(Z)
        return np.sqrt(np.mean(Z ** 2, axis=1))

    # ------------------------------------------------------------ 參考分布 ----
    @cached_property
    def reference(self) -> dict | None:
        """訓練文章（與 S6 模型同一批、同一列順序）的 stance、intensity、標籤與 CAP 主題。
        讀快取 <root>/s8/yanxun/reference/<模型>.npz；沒有或過期就從分數矩陣重算（約 1 分鐘、峰值約 1.5GB）。
        找不到分數矩陣或對不上模型時回傳 None（百分位給 None，並加 warning）。"""
        cache = self.root / "s8" / "yanxun" / "reference" / f"{self.model_name}.npz"
        fp = self._ref_fingerprint()
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            if z["fingerprint"].tolist() == fp:
                return {k: z[k] for k in z.files}
        if self.context:
            self._ref_error = ("ours_context 的參考分布要先用 steps.s8_analysis.yanxun.context_reference 算好"
                               f"（找不到或過期：{cache}）")
            return None
        try:
            ref = self._build_reference()
        except (FileNotFoundError, ValueError) as e:
            self._ref_error = str(e)
            return None
        ref["fingerprint"] = np.array(fp)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **ref)
        return ref

    def _ref_fingerprint(self):
        return [float(REF_VERSION), float(STANCE_AXES), float(len(self.train_labels)), float(self.mu.sum()),
                float(self.sd.sum()), float(np.abs(self.essence).sum())]

    def _build_reference(self):
        """訓練文章的 bias（Cook 337 篇在前、我們的文章在後，與 S8 chain_eval 相同的對齊方式），
        核對：我們文章的 LLM 標籤要與模型的 train_labels 逐列相同，全部文章 bias 的平均與標準差要等於模型的 mu、sd。"""
        need = {"ours": ("s5", "s5_bias_v1.npy"), "ours_axes": ("s5", "s5_axes_v1.csv"),
                "rows": ("s5", "s5_score_rows_v1.csv"), "labels": ("s4", "s4_frames_llm_v2.jsonl"),
                "cook": ("s4", "cook", "bias.npy"), "cook_axes": ("s4", "cook", "axes.csv")}
        p = {k: _find(self.root, *v) for k, v in need.items()}
        miss = [k for k, v in p.items() if v is None]
        if miss:
            raise FileNotFoundError("參考分布缺檔案：" + "、".join("/".join(need[k]) for k in miss))
        rows = pd.read_csv(p["rows"], dtype={"article_id": str}, encoding="utf-8-sig")
        lab = {}
        with open(p["labels"], encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("frames_all") is not None:
                    lab[r["article_id"]] = set(r["frames_all"])
        keep = rows["article_id"].isin(lab).to_numpy()
        ids = rows["article_id"][keep].tolist()
        n_cook = len(self.train_labels) - len(ids)
        Bo = np.load(p["ours"], mmap_mode="r")
        Bc = np.load(p["cook"], mmap_mode="r")
        if Bc.shape[0] != n_cook or Bo.shape[0] != len(rows):
            raise ValueError(f"參考分布對不上模型：Cook {Bc.shape[0]} 篇、有標籤的文章 {len(ids)} 篇，"
                             f"模型 {len(self.train_labels)} 篇")
        Y = np.array([[f in lab[a] for f in self.frames] for a in ids], dtype=bool)
        if not (Y == self.train_labels[n_cook:]).all():
            raise ValueError("參考分布對不上模型：我們文章的標籤與模型的 train_labels 不同列")

        def cols(axes_path):
            ax = pd.read_csv(axes_path, dtype=str, encoding="utf-8-sig")["axis_id"].tolist()
            pos = {a: j for j, a in enumerate(ax)}
            return np.array([pos[a] for a in self.feat_axes])
        co, cc = cols(p["ours_axes"]), cols(p["cook_axes"])
        keep_rows = np.flatnonzero(keep)
        n = len(self.train_labels)
        stance, inten = np.empty((n, len(self.frames))), np.empty(n)
        s1, s2 = np.zeros(len(self.mu)), np.zeros(len(self.mu))
        def chunks():                                     # Cook 在前，我們的文章每次 2 萬篇（避免一次 1.5GB）
            yield 0, np.asarray(Bc, dtype=np.float64)[:, cc]
            for i in range(0, len(keep_rows), 20000):
                yield n_cook + i, np.asarray(Bo[keep_rows[i:i + 20000]], dtype=np.float64)[:, co]
        for start, X in chunks():
            s1 += X.sum(0)
            s2 += (X ** 2).sum(0)
            Z = (X - self.mu) / self.sd
            stance[start:start + len(X)] = self.stance_of(Z)
            inten[start:start + len(X)] = self.intensity_of(Z)
        mean = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
        if np.abs(mean - self.mu).max() > 1e-6 or np.abs(sd / self.sd - 1).max() > 1e-3:
            raise ValueError("參考分布對不上模型：訓練文章 bias 的平均或標準差與模型的 mu、sd 不同")
        cap = np.full(n, -1, dtype=np.int16)
        tp = _find(self.root, "s3", "s3_topics_v1.jsonl")
        names = {}
        if tp:
            code = {}
            with open(tp, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r.get("cap_code") is not None:          # 只用兩模型一致的主題（與 chain_eval 相同）
                        code[r["article_id"]] = int(r["cap_code"])
                        names[int(r["cap_code"])] = r.get("cap_label") or ""
            cap[n_cook:] = [code.get(a, -1) for a in ids]
        codes = sorted(names)
        return {"stance": stance.astype(np.float32), "intensity": inten.astype(np.float32),
                "labels": self.train_labels.copy(), "cap": cap, "n_cook": np.array(n_cook),
                "cap_codes": np.array(codes, dtype=np.int16), "cap_names": np.array([names[c] for c in codes], dtype=str)}

    def resolve_cap(self, cap_topic):
        """CAP 主題：代碼（12、"12"）或 S3 的中文名稱（"法律與犯罪"）-> (代碼, 名稱)；認不得就 ValueError。"""
        ref = self.reference
        names = dict(zip(ref["cap_codes"].tolist(), ref["cap_names"].tolist())) if ref is not None else {}
        t = str(cap_topic).strip()
        if t.lstrip("-").isdigit() and (int(t) in names or not names):
            return int(t), names.get(int(t))
        for c, nm in names.items():
            if nm == t:
                return c, nm
        raise ValueError(f"認不得的 CAP 主題 {cap_topic!r}；可用：" + "、".join(f"{c} {n}" for c, n in names.items()))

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
                top_axes: int = 10, top_words: int = 5, cap_topic: int | str | None = None) -> dict:
        if tokens is None:
            if not text or not text.strip():
                raise ValueError("要給 text 或 tokens")
            # S2 只斷內文（preprocess.include_title: false）；給了標題就放在前面一行，與 S4、Cook 相同
            tokens = self.segment(f"{title}\n{text}" if title else text)
        cap = self.resolve_cap(cap_topic) if cap_topic not in (None, "") else None
        bias, _, rows, counts, S = self.microframe(tokens)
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

        ref = self.reference
        st = self.stance_of(z)[0]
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
                "stance": self._stance(k, z, st[k], ref) if self.ok[k] else None,
            })
        # 各框架的分數尺度不同，分數減門檻不能跨框架比；排序用「在有這個框架的訓練文章中贏過多少比例」
        order = sorted(range(len(frames)), key=lambda k: (
            not frames[k]["present"], -(frames[k]["percentile_among_frame"] or 0), -(frames[k]["percentile"] or 0)))
        frames = [frames[k] for k in order]

        warnings = []
        if ref is None:
            warnings.append("沒有訓練文章的參考分布，stance 與 intensity 的百分位是 None（"
                            + getattr(self, "_ref_error", "原因不明") + "）")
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
            "intensity": self._intensity(z, frames[0]["frame"] if frames[0]["present"] else None, cap, ref),
            "standout_axes": self._standout(z, rows, counts, S, attn),
            "warnings": warnings,
            "note": "框架有無由權重判斷（S6 原型的門檻 share）；解釋只用 essence：有這個框架的文章平均偏向的一端，"
                    "以及這篇在同一條軸上的標準分數。essence 描述框架，不是模型判斷這篇的依據（12/6 會議）。"
                    "stance = 框架前 5 條 essence 軸上 Σ e·z / Σ|e|（>0 比一般訓練文章更往框架典型的一端）；"
                    "intensity = 全部軸 z 的均方根；standout_axes = |z| 最大的 10 條軸，in_frames 是前 30 條 essence 軸含它的框架。",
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

    def _push_words(self, j, toward_right, rows, counts, S, top_words, attn=None):
        """在軸 j（模型特徵的位置）上把這篇往 toward_right 那一端推最多的詞；push = f(w) (s(w,a) - μ_a) / n。
        attn（ours_context 的字詞權重 exp(omega)）有給時，f(w) 換成 exp(omega) x 次數（不含修飾詞的調整）。"""
        wc = counts * attn if attn is not None else counts
        d = wc * (S[:, self.feat_cols[j]] - self._mu_f[j]) / wc.sum()
        d = d if toward_right else -d
        best = np.argsort(-d)[:top_words]
        return [{"word": self.vocab[rows[i]], "count": int(counts[i]), "push": _r(d[i], 5)} for i in best if d[i] > 0]

    @staticmethod
    def _pct(ref_vals, x):
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        return _r(float((ref_vals < x).mean()), 3) if len(ref_vals) and np.isfinite(x) else None

    def _stance(self, k, z, s_k, ref):
        """框架內立場：前 STANCE_AXES 條 essence 軸上 Σ e·z / Σ|e|；>0 = 比一般訓練文章更往框架典型的那一端。"""
        idx, e = self.stance_idx[k], self.essence[k, self.stance_idx[k]]
        tot = np.abs(e).sum()
        axes = []
        for j, ej in zip(idx, e):
            a = self._ax.iloc[j]
            axes.append({"axis_id": self.feat_axes[j], "left": a["left"], "right": a["right"],
                         "toward": a["right"] if ej > 0 else a["left"], "essence": _r(ej), "article_z": _r(z[j], 3),
                         "article_toward": a["right"] if z[j] > 0 else a["left"],
                         "term": _r(ej * z[j] / tot)})       # 這條軸對 stance 的貢獻；各軸加總 = value
        pos = None if ref is None else ref["stance"][ref["labels"][:, k].astype(bool), k]
        return {"value": _r(s_k, 3),
                "percentile_among_frame": None if pos is None else self._pct(pos.astype(np.float64), s_k),
                "reference_articles": None if pos is None else int(len(pos)),
                "axes": axes}

    def _intensity(self, z, top_frame, cap, ref):
        """整體偏離強度 sqrt(mean z²)，與全部訓練文章、最明顯框架的訓練文章、指定 CAP 主題的訓練文章比。"""
        val = float(self.intensity_of(z)[0])
        out = {"value": _r(val, 3), "percentile": None, "top_frame": top_frame, "percentile_among_top_frame": None,
               "reference_top_frame_articles": None, "cap_topic": None}
        if ref is not None:
            I = ref["intensity"].astype(np.float64)
            out["percentile"] = self._pct(I, val)
            if top_frame is not None:
                sel = ref["labels"][:, self.frames.index(top_frame)].astype(bool)
                out["percentile_among_top_frame"], out["reference_top_frame_articles"] = self._pct(I[sel], val), int(sel.sum())
        if cap is not None:
            c = {"code": cap[0], "label": cap[1], "percentile": None, "reference_articles": None}
            if ref is not None:
                sel = ref["cap"] == cap[0]
                c["percentile"], c["reference_articles"] = self._pct(I[sel], val), int(sel.sum())
            out["cap_topic"] = c
        return out

    def _standout(self, z, rows, counts, S, attn=None):
        """不限框架，|z| 最大的 STANDOUT_AXES 條軸；in_frames = 哪些框架的前 COVER_AXES 條 essence 軸有它。"""
        out = []
        for j in np.argsort(-np.abs(z), kind="stable")[:STANDOUT_AXES]:
            a = self._ax.iloc[j]
            right = bool(z[j] > 0)
            inf = [f for k, f in enumerate(self.frames) if j in self.cover[k]]
            out.append({"axis_id": self.feat_axes[j], "left": a["left"], "right": a["right"], "article_z": _r(z[j], 3),
                        "article_toward": a["right"] if right else a["left"],
                        "words": self._push_words(j, right, rows, counts, S, STANDOUT_WORDS, attn),
                        "in_frames": inf, "uncovered": not inf})
        return out

    def _explain(self, k, z, rows, counts, S, top_axes, top_words, attn=None):
        """依 |essence| 取這個框架最強的軸；每條軸給 essence 偏向的一端、這篇的 z、是否同向，以及這篇裡把分數推向那一端最多的詞。
        attn（ours_context 的字詞權重）有給時，每個詞的推力依 exp(omega) x 次數加權。"""
        e = self.essence[k]
        idx = np.argsort(-np.abs(e))[:top_axes]
        out, agree_w = [], []
        for j in idx:
            a = self._ax.iloc[j]
            toward_right = e[j] > 0
            # 每個詞對 bias 偏離語料平均的貢獻：f(w) (s(w,a) - mu_a) / n，取往 essence 方向推的詞
            words = self._push_words(j, toward_right, rows, counts, S, top_words, attn)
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
        cap_topic: str | None = Field(None, description="CAP 主題（選填）：代碼或 S3 的中文名稱，例如 12 或 法律與犯罪")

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
            return get().analyze(r.text, r.title, r.tokens, r.top_axes, r.top_words, r.cap_topic)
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
    p.add_argument("--cap-topic", help="CAP 主題（選填）：代碼或 S3 的中文名稱；給了 intensity 會多一個同主題的百分位")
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
    json.dump(analyzer.analyze(text, title, top_axes=a.top, cap_topic=a.cap_topic), sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
