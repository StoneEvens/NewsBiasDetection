"""S3 (cap) (python -m steps.s3_topics.run cap): CAP major topic of every article, by two models (D-019).

Each model in `cap.models` reads the article's title and the first `max_chars` characters of
the cleaned text (s2_articles) and answers one CAP major topic code (Comparative Agendas
Project codebook, major topics only; resources/cap/categories.json). Code 0 is not a CAP
topic: it is added for news with no policy or public issue (sport, entertainment, weather,
celebrity, everyday accidents).

The models are served by vLLM (OpenAI-compatible /v1/chat/completions):
    gpt-oss-20b       reasoning_effort low
    gemma-4-31B-it    QAT w4a16, thinking off (chat_template_kwargs enable_thinking false)
Answers must be JSON {"labels": ["<code>"]}; the last such object in the answer is used.

Output (output/s3/cap/): labels_<key>.jsonl per model, one line per article
    {"article_id", "labels": [...], "valid": bool, "raw": "<answer>"}
Lines are appended as answers arrive; a rerun asks only for articles not in the file.
s3_topics is built from these files by deliver.py.

Settings (config.yaml, section cap): categories_file, max_chars, concurrency, timeout,
models: [{key, model, base_url, reasoning}] (reasoning: low | medium | high | none).
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.config import log

HERE = Path(__file__).resolve().parent


def load_categories(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg["codes"] = [c["name"] for c in cfg["categories"]]
    return cfg


def label_names(cats: dict) -> dict[int, str]:
    """code -> Chinese name, e.g. 8 -> 能源, 0 -> 無政策議題／其他."""
    return {int(c["name"]): c["definition"].split("：")[0].split(" ")[0].split("（")[0]
            for c in cats["categories"]}


def system_prompt(cats: dict) -> str:
    return ("你是新聞內容分析的標注員。請閱讀一篇台灣新聞，依照下列類別定義判斷它屬於哪個類別。\n\n"
            + "\n".join(f"- {c['name']}：{c['definition']}" for c in cats["categories"])
            + ("\n\n" + cats["instructions"] if cats.get("instructions") else "")
            + "\n\n只能選擇一個最符合的類別。"
            + '\n只輸出 JSON，格式為 {"labels": ["類別名稱", ...]}，類別名稱必須與上面完全相同，不要輸出其他文字。')


def parse(raw: str, codes: list[str]) -> tuple[list[str], bool]:
    """The last {...} with "labels" in the answer; valid = exactly one known code."""
    found = re.findall(r"\{[^{}]*\"labels\"[^{}]*\}", raw or "")
    try:
        labels = json.loads(found[-1])["labels"] if found else None
    except (json.JSONDecodeError, KeyError, TypeError):
        labels = None
    if not isinstance(labels, list):
        return [], False
    labels = [x for x in labels if isinstance(x, str)]
    return labels, len(labels) == 1 and labels[0] in codes


def ask(session, m: dict, system: str, user: str, timeout: float) -> str:
    extra = ({"chat_template_kwargs": {"enable_thinking": False}} if m.get("reasoning", "low") == "none"
             else {"reasoning_effort": m.get("reasoning", "low")})
    body = {"model": m["model"], "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **extra}
    for attempt in range(3):
        try:
            r = session.post(f"{m['base_url'].rstrip('/')}/chat/completions", json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"].get("content") or ""
        except Exception as e:                       # transient server errors: retry, then record
            err = f"ERROR: {e}"
            time.sleep(2 * (attempt + 1))
    return err


def run_cap(cfg, limit=None):
    import requests

    from steps.s2_preprocess import load_articles

    c = cfg.get("cap") or {}
    cats = load_categories(cfg.path(c.get("categories_file", HERE / "resources" / "cap" / "categories.json")))
    system = system_prompt(cats)
    max_chars, timeout = int(c.get("max_chars", 3000)), float(c.get("timeout", 300))
    arts = [a for a in load_articles() if a["text"]]
    out_dir = cfg.step_dir("topics") / "cap"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in c.get("models") or []:
        path = out_dir / f"labels_{m['key']}.jsonl"
        done = set()
        if path.exists():
            for line in path.open(encoding="utf-8"):
                try:
                    done.add(json.loads(line)["article_id"])
                except json.JSONDecodeError:
                    pass
        todo = [a for a in arts if a["article_id"] not in done][:limit]
        log.info("%s (%s): %d articles to classify, %d already done", m["key"], m["model"], len(todo), len(done))
        if not todo:
            continue
        lock, session, start, n = threading.Lock(), requests.Session(), time.time(), [0, 0]
        with path.open("a", encoding="utf-8") as fh:
            def one(a):
                raw = ask(session, m, system, f"標題：{a['title']}\n\n內文：\n{a['text'][:max_chars]}", timeout)
                labels, ok = parse(raw, cats["codes"])
                with lock:
                    fh.write(json.dumps({"article_id": a["article_id"], "labels": labels, "valid": ok,
                                         "raw": raw}, ensure_ascii=False) + "\n")
                    fh.flush()
                    n[0] += 1
                    n[1] += not ok
                    if n[0] % 1000 == 0 or n[0] == len(todo):
                        rate = n[0] / (time.time() - start)
                        log.info("%s: %d/%d (%.2f articles/s, invalid %d)", m["key"], n[0], len(todo), rate, n[1])
            with ThreadPoolExecutor(int(c.get("concurrency", 48))) as ex:
                list(ex.map(one, todo))
