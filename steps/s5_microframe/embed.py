"""S5 (embed) (python run.py embed): vocabulary, word vectors and axis vectors.

Part A (vocab.py) builds the vocabulary and the article x word counts. Part B, here,
turns every vocabulary word and every axis pole word into a vector with the embedding model
(Qwen/Qwen3-Embedding-4B in bfloat16), and builds the axis vectors:

    axis vector = mean(vectors of the right pole's synonyms) - mean(vectors of the left pole's),
                  scaled to length 1
so a positive score in S5 (score) means "closer to the right pole".

Vectors are cached per model in output/<dataset>/s5/embed/vectors/<model>/ (strings.txt + vectors.npy);
only strings not yet in the cache are embedded, so new articles or a stopword change cost
seconds, and the model is not even loaded when nothing is missing.

Settings (config.yaml, section embedding): backend (sentence_transformers | fake, the latter
fixed random vectors for the tests), model, dtype (bfloat16 | float16 | float32), quantization
(none | 8bit), device, batch_size, max_length.

Output (output/<dataset>/s5/embed/), besides part A's files:
    axes.csv, axis_vectors.npy   the axes in use and their unit vectors (rows match)
    axis_words.csv               per axis: how similar the two poles are, and the 10 vocabulary
                                 words furthest toward each end (to judge what an axis measures)
"""
import hashlib

import numpy as np
import pandas as pd

from .axes import load_axes, pole_words
from common.config import log

SAVE_EVERY = 20000


def model_slug(name):
    return str(name).replace("/", "__").replace("\\", "__").replace(":", "_")


class FakeEmbedder:
    """Fixed random unit vectors from a hash of the string: tests the pipeline without a GPU."""

    def __init__(self, dim=64):
        self.dim = dim

    def encode(self, texts):
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.md5(t.encode("utf-8")).digest()[:4], "little")
            v = np.random.default_rng(seed).standard_normal(self.dim)
            out[i] = v / np.linalg.norm(v)
        return out


class STEmbedder:
    """sentence-transformers model (Qwen3-Embedding) on the GPU."""

    def __init__(self, e):
        import inspect

        import torch
        from sentence_transformers import SentenceTransformer
        import transformers
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[e.get("dtype", "bfloat16")]
        # transformers 4.56 renamed torch_dtype to dtype; newer versions ignore the old name and
        # load float32 (16 GB for the 4B model), which can run out of memory while loading
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        model_kwargs, kwargs = {dtype_arg: dtype}, {}
        if e.get("quantization", "none") == "8bit":
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["device_map"] = "auto"
        else:
            device = e.get("device", "cuda")
            kwargs["device"] = device
            try:                                 # load the weights straight onto the GPU
                import accelerate  # noqa: F401
                model_kwargs["device_map"] = device
            except ImportError:
                pass
        log.info("transformers %s, torch %s; weights in %s%s", transformers.__version__,
                 torch.__version__, e.get("dtype", "bfloat16"),
                 ", loaded straight onto the GPU" if "device_map" in model_kwargs else "")
        # newer sentence-transformers renamed tokenizer_kwargs to processor_kwargs
        arg = ("processor_kwargs" if "processor_kwargs" in
               inspect.signature(SentenceTransformer.__init__).parameters else "tokenizer_kwargs")
        kwargs[arg] = {"padding_side": "left"}
        log.info("Loading %s (%s) ...", e["model"], e.get("dtype", "bfloat16"))
        self.model = SentenceTransformer(e["model"], model_kwargs=model_kwargs, **kwargs)
        self.model.max_seq_length = int(e.get("max_length", 32))
        self.batch_size = int(e.get("batch_size", 128))

    def encode(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


class VectorStore:
    """string -> unit vector, cached on disk per model and settings."""

    def __init__(self, cfg, embedder=None, dataset=None):
        """dataset: whose cache (default the run's; other datasets read news's, Plan D)."""
        self.e = cfg.get("embedding") or {}
        backend = self.e.get("backend", "sentence_transformers")
        name = "fake" if backend == "fake" else \
            f"{self.e.get('model', 'Qwen/Qwen3-Embedding-4B')}_{self.e.get('dtype', 'bfloat16')}" + \
            ("_8bit" if self.e.get("quantization", "none") == "8bit" else "")
        self.dir = cfg.step_dir("embed", dataset=dataset) / "vectors" / model_slug(name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.strings, self.vectors = [], None
        if (self.dir / "vectors.npy").exists():
            self.strings = (self.dir / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1]
            self.vectors = np.load(self.dir / "vectors.npy")
        self.index = {s: i for i, s in enumerate(self.strings)}
        self._embedder = embedder
        self.backend = backend

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = FakeEmbedder() if self.backend == "fake" else STEmbedder(self.e)
        return self._embedder

    def _save(self):
        np.save(self.dir / "vectors.npy", self.vectors)
        (self.dir / "strings.txt").write_text("\n".join(self.strings) + "\n", encoding="utf-8")

    def ensure(self, strings, what):
        """Embed the strings not yet cached; returns how many were new."""
        missing = sorted({s for s in strings if s not in self.index})
        if not missing:
            log.info("%s: all %d already in the cache", what, len(set(strings)))
            return 0
        log.info("%s: %d to embed", what, len(missing))
        emb = self._get_embedder()
        step, done = 1024, 0
        for i in range(0, len(missing), step):
            batch = missing[i:i + step]
            v = emb.encode(batch).astype(np.float16)
            self.vectors = v if self.vectors is None else np.concatenate([self.vectors, v])
            for s in batch:
                self.index[s] = len(self.strings)
                self.strings.append(s)
            done += len(batch)
            if done % SAVE_EVERY < step or i + step >= len(missing):
                self._save()
                log.info("  embedded %d/%d", done, len(missing))
        return len(missing)

    def get(self, strings):
        """Unit vectors (float32), one row per string."""
        V = self.vectors[[self.index[s] for s in strings]].astype(np.float32)
        n = np.linalg.norm(V, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return V / n


def axis_vectors(store, axes):
    """Unit axis vectors (right pole minus left pole, synonyms averaged), and the cosine
    similarity of the two poles' mean vectors."""
    vecs, sims = [], []
    for _, a in axes.iterrows():
        left = store.get(pole_words(a["left"])).mean(axis=0)
        right = store.get(pole_words(a["right"])).mean(axis=0)
        v = right - left
        n = np.linalg.norm(v)
        vecs.append(v / n if n > 0 else v)
        sims.append(float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right))))
    return np.vstack(vecs).astype(np.float32), sims


def axis_words(axes, A, vocab, W, sims, k=10):
    """Per axis: the k vocabulary words furthest toward each pole (projection on the axis)."""
    P = W @ A.T                                      # words x axes
    rows = []
    for j, a in axes.reset_index(drop=True).iterrows():
        order = np.argsort(P[:, j])
        rows.append({"axis_id": a["axis_id"], "left": a["left"], "right": a["right"],
                     "pole_similarity": round(sims[j], 3),
                     "words_toward_left": " ".join(vocab[i] for i in order[:k]),
                     "words_toward_right": " ".join(vocab[i] for i in order[::-1][:k])})
    return pd.DataFrame(rows)


def run_embed_from(cfg, base="news"):
    """Another dataset (cook, Plan D) uses the base dataset's vocabulary, word scores and corpus
    mean, so both are on one scale: no embedding here. Counts this dataset's words with the base
    vocabulary (articles with fewer than min_words_per_article vocabulary words are left out) and
    copies the base's vocabulary and axes."""
    import shutil
    from .vocab import count_with_vocabulary
    src = cfg.step_dir("embed", dataset=base)
    for f in ("vocabulary.txt", "axes.csv", "axis_vectors.npy"):
        if not (src / f).exists():
            raise RuntimeError(f"{src / f} is missing: run the {base} dataset's S5 first")
    out = cfg.step_dir("embed")
    for f in ("vocabulary.txt", "axes.csv", "axis_vectors.npy"):
        shutil.copyfile(src / f, out / f)
    vocab = (src / "vocabulary.txt").read_text(encoding="utf-8").split("\n")[:-1]
    docs = count_with_vocabulary(cfg, vocab)
    log.info("%s: %d articles counted with %s's vocabulary (%d words)", cfg.dataset, len(docs), base, len(vocab))
    return {"words_embedded": 0, "vocabulary": len(vocab), "axes": None}


def run_embed(cfg, embedder=None):
    """Returns {"words_embedded": n, "vocabulary": n, "axes": n}. `embedder` is for tests."""
    if cfg.dataset != "news":
        return run_embed_from(cfg)
    from .vocab import run_vocabulary
    vocab, _ = run_vocabulary(cfg)
    axes = load_axes(cfg.path((cfg.get("axes") or {}).get("file", "steps/s5_microframe/resources/axes/axes_zh.csv")))
    poles = sorted({w for col in ("left", "right") for s in axes[col] for w in pole_words(s)})

    store = VectorStore(cfg, embedder)
    new = store.ensure(poles, "Axis pole words") + store.ensure(vocab, "Vocabulary words")
    A, sims = axis_vectors(store, axes)
    out = cfg.step_dir("embed")
    np.save(out / "axis_vectors.npy", A)
    axes.to_csv(out / "axes.csv", index=False, encoding="utf-8-sig")
    axis_words(axes, A, vocab, store.get(vocab), sims).to_csv(out / "axis_words.csv", index=False,
                                                              encoding="utf-8-sig")
    log.info("%d axes from %s; pole similarity median %.2f (range %.2f to %.2f)", len(axes),
             (cfg.get("axes") or {}).get("file"), float(np.median(sims)), min(sims), max(sims))
    log.info("Vector cache: %d strings in %s", len(store.strings), store.dir)
    return {"words_embedded": new, "vocabulary": len(vocab), "axes": len(axes)}


def load_vectors(cfg, strings, dataset="news"):
    """Vectors for the given strings from the cache (S5 (score); S6's baselines). The vectors live
    in news's cache: the other datasets use news's vocabulary (Plan D)."""
    store = VectorStore(cfg, dataset=dataset)
    missing = [s for s in strings if s not in store.index]
    if missing:
        raise RuntimeError(f"{len(missing)} words have no vector yet; run 'python run.py embed'.")
    return store.get(strings)
