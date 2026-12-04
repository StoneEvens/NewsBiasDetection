"""The two models behind S3's topics and S4's frame votes, named by the keys in the config.

The two models are declared once, in config.yaml's cap.models, each with a short key (S4 votes with
the same two, D-021). The deliverables name fields after those keys, so the same code works
with any two models (Plan C, decided 3 Dec; replaces the fixed gpt / gemma names of D-020, D-022):
    s3_topics       cap_code_<key> for each of the two models
    s4_frames_llm   votes = {<key>: {frame: strength}, ...}
Readers get the keys from the file with the functions below, never by writing a model's name.
"""
from __future__ import annotations

CAP_PREFIX = "cap_code_"
N_MODELS = 2


def config_keys(section: dict, name: str) -> list[str]:
    """The keys of the voting models in a config section (models[].key), in order; exactly two."""
    models = [m for m in section.get("models") or [] if not isinstance(m, dict) or m.get("vote", True)]
    keys = [m.get("key") if isinstance(m, dict) else None for m in models]
    if None in keys or not all(isinstance(k, str) and k.isidentifier() for k in keys):
        raise ValueError(f"{name}.models: every voting model needs a key (letters, digits, _), e.g. "
                         "{key: qwen, model: ...}")
    if len(keys) != N_MODELS or len(set(keys)) != N_MODELS:
        raise ValueError(f"{name}.models: exactly {N_MODELS} voting models with different keys, got {keys}")
    return keys


def topic_keys(row: dict) -> list[str]:
    """The model keys of an s3_topics row, from its cap_code_<key> fields (file order)."""
    return [f[len(CAP_PREFIX):] for f in row if f.startswith(CAP_PREFIX)]


def topic_codes(row: dict) -> list[int | None]:
    """The two models' codes of an s3_topics row, in key order."""
    return [row[CAP_PREFIX + k] for k in topic_keys(row)]


def vote_keys(row: dict) -> list[str]:
    """The model keys of an s4_frames_llm row (its votes), or [] when votes is null."""
    return list(row.get("votes") or {})
