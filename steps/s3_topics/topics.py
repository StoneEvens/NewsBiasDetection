"""S3 (topics) (python run.py topics): one topic per article, for our articles and the Cook et al. ones.

Frames go with topics (crime stories carry the Crime frame), so steps 8-10 need each article's
topic to keep a frame signature from learning the topic instead of the framing. S6 (frames) learns
from the Cook articles and step 9 applies the result to ours, so both sets get topics from
ONE shared list (steps/s3_topics/resources/topics/topics.tsv), assigned the same way. The list has 20 atomic
topics (one plain subject each, so the model rarely hesitates or makes one up); its third column
puts each topic in one of 12 groups for analysis (labelling fine and grouping later is free,
splitting later would need relabelling):

  A local language model (LM Studio's server on this PC, OpenAI-style API) reads the title and
  the first `chars` characters of the cleaned text (steps 2 and 6) and answers with one topic
  from the list (nothing else, so answers are short), temperature 0, thinking off. Up to
  `concurrency` articles are asked at once, so the GPU does not wait between answers. Topics are by subject, not
  place; the list's descriptions carry the tie-break rules (politics / cross_strait /
  international).

Answers are cached per article under a fingerprint of the model and the exact prompt, so a
rerun (or an interrupted run) only asks for what is new or changed. `merge` in the settings
maps topics onto others afterwards (e.g. cross_strait: politics) without asking again.

Settings (config.yaml, section topics): file, section_map_file, base_url, model (as LM Studio
lists it; may be left empty when only one chat model is loaded), api, concurrency,
context_length, chars, max_tokens, think, timeout, merge, check_per_topic, backend (lmstudio |
fake, the latter for the tests).

Output (output/<dataset>/s3/):
    topics.csv             per article: set (ours, cook), doc_id, outlet, section, topic (after
                           merge), group (the topic's group, topics.tsv's third column),
                           topic_model (the model's own answer), scored (in S5 (embed)'s or S4 (cook)'s
                           scored articles). Input for steps 8-10
    summary.csv, summary_groups.csv          articles per topic / group and set
    frames_by_topic.csv, frames_by_group.csv Cook articles: frame x topic / group counts
    section_agreement.csv  ours: section x group counts, expected group, agreement
    check_sample.csv       check_per_topic articles per topic and set to check by hand (kept,
                           with your marks, when the step runs again)
    failures.csv           articles the model could not label (rerun to retry)
    cache/answers.jsonl.gz stored answers
    info.json              model, list file and checksum, counts, agreement
"""
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd

from common.text import PLACEHOLDER
from common.config import log, read_jsonl_gz, write_jsonl_gz

SYSTEM = ("你是新聞主題分類助理。只根據文章談論的事件或議題判斷主題，"
          "不要評論文章立場，也不要判斷真假。只輸出 JSON。")
SAVE_EVERY = 10
STAGGER = 0.3            # seconds between the first parallel requests
RETRY_WAIT = (10, 30)     # seconds before the 2nd and 3rd attempt at one article


# ------------------------------------------------------------------------------ lists ----
def _topic_lines(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [x.strip() for x in line.split("\t")]
        if len(parts) < 2:
            raise ValueError(f"{path}: expected 'topic<TAB>description<TAB>group', got {line!r}")
        yield parts


def load_topics(path):
    """topic <TAB> description <TAB> group lines -> [(topic, description)] (what the model sees)."""
    topics = [(p[0], p[1]) for p in _topic_lines(path)]
    if len({t for t, _ in topics}) != len(topics):
        raise ValueError(f"{path}: a topic id appears twice")
    if not topics:
        raise ValueError(f"{path}: no topics")
    return topics


def load_groups(path):
    """{topic: group}; a topic without a group column is its own group."""
    return {p[0]: (p[2] if len(p) > 2 and p[2] else p[0]) for p in _topic_lines(path)}


def load_section_map(path):
    """section <TAB> topic <TAB> kind (subject | place) -> {section: (topic, kind)}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            parts = [x.strip() for x in line.split("\t")]
            out[parts[0]] = (parts[1], parts[2] if len(parts) > 2 else "subject")
    return out


# ------------------------------------------------------------------------------ model ----
def schema(ids):
    return {"type": "json_schema", "json_schema": {"name": "topic_label", "strict": True, "schema": {
        "type": "object", "additionalProperties": False,
        "properties": {"topic": {"type": "string", "enum": ids}},
        "required": ["topic"]}}}


def prompt(topics, title, text, chars):
    lst = "\n".join(f"- {t}: {d}" for t, d in topics)
    body = re.sub(r"\s+", " ", (text or "").replace(PLACEHOLDER, "")).strip()[:chars]
    title = re.sub(r"\s+", " ", (title or "").replace(PLACEHOLDER, "")).strip()
    return (f"請從下列主題中選出這篇新聞最主要的主題（topic）。依文章談論的議題判斷，不依發生地點。"
            f"\n\n主題：\n{lst}\n\n標題：{title}\n內文開頭：{body}")


def parse(content, ids):
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", content, flags=re.S)
    if not m:
        raise ValueError(f"no JSON in answer: {content[:120]!r}")
    d = json.loads(m.group(0))
    topic = resolve(d.get("topic"), ids)
    if topic is None:
        raise ValueError(f"unknown topic {d.get('topic')!r}")
    return {"topic": topic}


def resolve(answer, ids):
    """A topic id, or the one id an abbreviated answer clearly means ("education" ->
    culture_religion_education: a part of exactly one id). None when unclear."""
    a = str(answer or "").strip().lower()
    if a in ids:
        return a
    hits = [i for i in ids if a and (a in i.split("_") or i.startswith(a))]
    return hits[0] if len(hits) == 1 else None


FORMAT = '\n\n只輸出一個 JSON 物件，不要其他文字，格式：{"topic": "主題代碼"}'


class LMStudio:
    """A chat model served by LM Studio.

    api: native (default) uses LM Studio's own /api/v1/chat, where every request says
    reasoning "off": thinking stays off even when LM Studio reloads the model with its default
    settings (presets can't be chosen through the API). The answer format is asked for in the
    prompt and checked by parse(). api: openai uses /v1/chat/completions with the answer
    restricted to the list by a JSON schema, but thinking then follows the loaded model's
    settings (/no_think is added as a hint)."""
    system, fmt, section = SYSTEM, FORMAT, "topics"
    send_reasoning = True
    response_format = staticmethod(schema)

    def __init__(self, t, system=SYSTEM, fmt=FORMAT, response_format=None, section="topics"):
        """system, fmt (added after every prompt), response_format (ids -> the openai API's answer
        schema) and section (named in messages) let other steps reuse this client (the old step 8b)."""
        import requests
        self.system, self.fmt, self.section = system, fmt, section
        self.response_format = schema if response_format is None else response_format
        self.requests = requests
        self.base = str(t.get("base_url", "http://localhost:1234/v1")).rstrip("/")
        self.max_tokens = int(t.get("max_tokens", 2000))
        self.think = bool(t.get("think", False))
        self.timeout = float(t.get("timeout", 120))
        self.api = str(t.get("api", "native"))
        cl = t.get("context_length")
        self.context_length = int(cl) if cl else None
        self.stats = []          # LM Studio's speed numbers per answer (native API)
        # off when the config says so (models with no thinking switch, e.g. GLM-Z1, which LM Studio
        # warns about on every request), or once the model rejects the setting
        self.send_reasoning = bool(t.get("send_reasoning", True))
        # openai API only: sent as is when set (gpt-oss on vLLM: low | medium | high; D-021)
        self.reasoning_effort = t.get("reasoning_effort")
        if self.api not in ("native", "openai"):
            raise ValueError(f"{section}.api must be native or openai")
        self.root = self.base[:-3] if self.base.endswith("/v1") else self.base
        try:
            r = requests.get(f"{self.base}/models", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(f"Cannot reach LM Studio at {self.base} ({e}). Load the model and start "
                               "its local server (Developer tab -> Start Server).") from e
        chat = [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
        want = str(t.get("model") or "").strip()
        if want:
            if chat and want not in chat:
                raise RuntimeError(f"LM Studio does not list the model {want!r}; it lists: {', '.join(chat)}")
            self.model = want
        elif len(chat) == 1:
            self.model = chat[0]
        else:
            raise RuntimeError(f"Set {section}.model in config.yaml to one of the models LM Studio lists: "
                               + (", ".join(chat) or "(none loaded)"))
        log.info("Language model: %s at %s (%s API%s)", self.model, self.base, self.api,
                 ", thinking off in every request" if self.api == "native" and not self.think else "")

    def __call__(self, user, ids):
        return self._native(user) if self.api == "native" else self._openai(user, ids)

    def _native(self, user):
        body = {"model": self.model, "system_prompt": self.system, "input": user + self.fmt,
                "temperature": 0, "max_output_tokens": self.max_tokens, "store": False}
        if self.send_reasoning:
            body["reasoning"] = "on" if self.think else "off"
        if self.context_length:
            body["context_length"] = self.context_length
        r = self.requests.post(f"{self.root}/api/v1/chat", json=body, timeout=self.timeout)
        if r.status_code == 400 and self.send_reasoning and "reason" in r.text.lower():
            # models without a thinking mode (e.g. some Gemma builds) reject the setting
            log.warning("%s does not accept the thinking setting; asking without it from now on", self.model)
            self.send_reasoning = False
            return self._native(user)
        if r.status_code == 404:
            raise RuntimeError("LM Studio has no /api/v1/chat (it needs version 0.4 or newer); update it, "
                               f"or set {self.section}.api to openai")
        if r.status_code >= 400:
            raise RuntimeError(f"LM Studio answered HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        if isinstance(data.get("stats"), dict):
            self.stats.append(data["stats"])
        items = data.get("output") or []
        content = "".join(i.get("content") or "" for i in items if i.get("type") == "message")
        if not content.strip() and any(i.get("type") == "reasoning" for i in items):
            raise ValueError(f"the model only thought and gave no answer (raise {self.section}.max_tokens)")
        return content

    def _openai(self, user, ids):
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": user + ("" if self.think else "\n/no_think")}]}
        if self.response_format:
            body["response_format"] = self.response_format(ids)
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if not self.think:   # servers that pass template options on switch thinking off this way
            body["chat_template_kwargs"] = {"enable_thinking": False}
        r = self.requests.post(f"{self.base}/chat/completions", json=body, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"LM Studio answered HTTP {r.status_code}: {r.text[:200]}")
        choice = r.json()["choices"][0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if not content.strip() and (msg.get("reasoning_content") or msg.get("reasoning")):
            raise ValueError("the model used all its tokens thinking and gave no answer; switch thinking "
                             f"off for this model in LM Studio (or raise {self.section}.max_tokens)")
        if choice.get("finish_reason") == "length" and "{" not in content:
            raise ValueError(f"answer cut off at max_tokens ({self.max_tokens}): {content[:80]!r}")
        return content


class FakeModel:
    """For the tests: answers with the first topic whose id appears in the prompt's title line."""
    model = "fake"

    def __init__(self, t=None):
        self.calls = 0

    def __call__(self, user, ids):
        self.calls += 1
        title = user.split("標題：", 1)[1].split("\n", 1)[0]
        topic = next((t for t in ids if t in title), "other")
        if "FAIL" in title:
            return "not json"
        return json.dumps({"topic": topic})


def fingerprint(model, user):
    return hashlib.sha1(f"{model}\n{user}".encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------- data ----
def gather(cfg):
    """Both article sets: [{set, doc_id, outlet, section, title, text, scored}]."""
    src = cfg.step_dir("clean") / "articles.jsonl.gz"
    cook_src = cfg.step_dir("cook") / "articles.jsonl.gz"
    for f, step in ((src, "clean"), (cook_src, "cook")):
        if not f.exists():
            raise RuntimeError(f"{f} is missing. Run 'python run.py {step}' first.")
    scored_ours, scored_cook = set(), set()
    if (cfg.step_dir("embed") / "docs.csv").exists():
        scored_ours = set(pd.read_csv(cfg.step_dir("embed") / "docs.csv", encoding="utf-8-sig")["doc_id"])
    if (cfg.step_dir("cook") / "docs.csv").exists():
        scored_cook = set(pd.read_csv(cfg.step_dir("cook") / "docs.csv", encoding="utf-8-sig")["doc_id"])
    rows = [{"set": "ours", "doc_id": a["doc_id"], "outlet": a["outlet"], "section": a.get("section") or "",
             "title": a.get("title") or "", "text": a.get("text") or "", "scored": a["doc_id"] in scored_ours}
            for a in read_jsonl_gz(src)]
    rows += [{"set": "cook", "doc_id": a["doc_id"], "outlet": a["outlet"], "section": "",
              "title": a.get("title") or "", "text": a.get("text") or "", "scored": a["doc_id"] in scored_cook}
             for a in read_jsonl_gz(cook_src)]
    return rows


ENGINE_DOWN = ("Engine protocol", "fetch failed", "Model does not exist", "Connection refused",
               "ConnectionError", "Max retries exceeded", "not loaded")
RECOVERY_POLL = 10       # seconds between checks while LM Studio's engine is down
RECOVERY_LIMIT = 600     # give up after this many seconds of the engine being down


class Gate:
    """Shared by the workers: when LM Studio's engine crashes (every open request fails at once,
    then "Model does not exist" while it reloads), ONE worker probes every RECOVERY_POLL seconds
    with its own article while the others wait, instead of all of them using up their retries
    on a model that is not there. When the probe gets an answer, everyone continues."""

    def __init__(self):
        import threading
        self.open = threading.Event()
        self.open.set()
        self.lock = threading.Lock()
        self.outages = 0
        self.down_seconds = 0.0


def engine_down(err):
    text = f"{type(err).__name__}: {err}"
    return any(m in text for m in ENGINE_DOWN)


def _ask_one(ask, user, ids, gate=None, parse_fn=None):
    """One article, with retries. Returns (answer or None, last error, log lines)."""
    parse_fn = parse_fn or parse
    err, notes = None, []
    attempt = 0
    while attempt <= len(RETRY_WAIT):
        made_up = isinstance(err, ValueError) and str(err).startswith("unknown topic")
        if attempt and not made_up:
            time.sleep(RETRY_WAIT[attempt - 1])
        u = user
        if made_up:
            # the model made up a topic: ask again, naming the mistake and the allowed ids
            # (only this retry differs; the cache key stays the article's prompt)
            u += (f"\n\n注意：上一次回答的 topic {str(err)[len('unknown topic '):]} 不是有效代碼。"
                  f"topic 只能是下列代碼之一，必須完全照抄：{', '.join(ids)}")
        if gate is not None:
            gate.open.wait()
        t1 = time.time()
        try:
            return parse_fn(ask(u, ids), ids), None, notes
        except Exception as e:  # network trouble or an unusable answer: try again
            err = e
            if gate is not None and engine_down(e):
                answer, err2 = _recover(ask, u, ids, gate, e, parse_fn)
                if answer is not None:
                    return answer, None, notes
                if err2 is None:          # another worker saw it through: try again, no attempt used
                    continue
                err = err2
            notes.append(f"attempt {attempt + 1}, {time.time() - t1:.0f} s: {str(err)[:160]}")
        attempt += 1
    return None, err, notes


def _recover(ask, user, ids, gate, first_err, parse_fn=None):
    """The engine is down. The first worker to notice probes until it answers; others wait.
    Returns (answer, None) for the prober, (None, None) for a waiter once the engine is back,
    (None, error) when the engine stayed down for RECOVERY_LIMIT seconds."""
    with gate.lock:
        prober = gate.open.is_set()
        if prober:
            gate.open.clear()
            gate.outages += 1
            log.warning("LM Studio's engine stopped (%s). Pausing all requests; checking every %d s until "
                        "the model answers again (LM Studio reloads it by itself)", str(first_err)[:120],
                        RECOVERY_POLL)
    if not prober:
        gate.open.wait()
        return None, None
    t0, err = time.time(), first_err
    parse_fn = parse_fn or parse
    try:
        while time.time() - t0 < RECOVERY_LIMIT:
            time.sleep(RECOVERY_POLL)
            try:
                answer = parse_fn(ask(user, ids), ids)
                log.info("LM Studio answers again after %.0f s; continuing", time.time() - t0)
                return answer, None
            except Exception as e:
                err = e
                if not engine_down(e):      # the engine is back; this answer was just unusable
                    log.info("LM Studio answers again after %.0f s; continuing", time.time() - t0)
                    return None, e
        log.error("LM Studio's engine stayed down for %d s; giving up on the waiting articles", RECOVERY_LIMIT)
        return None, err
    finally:
        gate.down_seconds += time.time() - t0
        gate.open.set()


def _speed(stats):
    if not stats:
        return ""
    recent = stats[-50:]
    def avg(k):
        v = [x[k] for x in recent if isinstance(x.get(k), (int, float))]
        return sum(v) / len(v) if v else float("nan")
    loads = sum(1 for x in stats if x.get("model_load_time_seconds"))
    return (f"; LM Studio: {avg('tokens_per_second'):.0f} tokens/s, first token after "
            f"{avg('time_to_first_token_seconds'):.2f} s" + (f", model (re)loaded {loads}x" if loads else ""))


def label_all(rows, topics, model_name, ask, cache_dir, chars, limit=None, failures_file=None,
              concurrency=1, users=None, parse_fn=None):
    """Ask for every article not in the cache (at most `limit`), up to `concurrency` at once.
    Returns (answers by doc index, failures). Every failure is logged at once with its reason.
    `users` (one prompt per row) and `parse_fn` let other steps reuse this (the old step 8b); `topics`
    then only gives the ids passed to parse_fn."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    ids = [t for t, _ in topics]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfile = cache_dir / "answers.jsonl.gz"
    cache = {r["key"]: r["answer"] for r in read_jsonl_gz(cfile)} if cfile.exists() else {}
    if users is None:
        users = [prompt(topics, r["title"], r["text"], chars) for r in rows]
    keys = [fingerprint(model_name, u) for u in users]
    seen = set()
    todo = [i for i, k in enumerate(keys)            # identical prompts are asked once
            if k not in cache and not (k in seen or seen.add(k))]
    log.info("%d articles: %d answers reused from the cache, %d to ask %s (%d at a time)", len(rows),
             sum(k in cache for k in keys), len(todo), model_name, concurrency)
    if limit:
        todo = todo[:int(limit)]
        log.info("Asking only the first %d (--limit)", len(todo))
    failures, t0, ok, n = [], time.time(), 0, 0
    stats = getattr(ask, "stats", [])
    # A rolling pool: `concurrency` requests are always open. The moment one answer arrives, that
    # worker sends the next article; nothing waits for the others. The first requests start a
    # little apart so they don't keep starting and ending together. `busy` adds up the seconds
    # requests were open, so busy / elapsed = how many were open on average.
    import threading
    lock, busy, open_now = threading.Lock(), [0.0], [0]

    def tracked(user, ids_):
        with lock:
            open_now[0] += 1
        t1 = time.time()
        try:
            return ask(user, ids_)
        finally:
            with lock:
                open_now[0] -= 1
                busy[0] += time.time() - t1

    conc = max(1, int(concurrency))
    gate = Gate()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futures = {}
        for k, i in enumerate(todo):
            futures[pool.submit(_ask_one, tracked, users[i], ids, gate, parse_fn)] = i
            if 0 < k + 1 < conc:
                time.sleep(STAGGER)
        for fut in as_completed(futures):
            i = futures[fut]
            n += 1
            answer, err, notes = fut.result()
            for note in notes:
                log.warning("Article %s failed (%s)", rows[i]["doc_id"], note)
            if answer is not None:
                cache[keys[i]] = answer
                ok += 1
            else:
                failures.append({"set": rows[i]["set"], "doc_id": rows[i]["doc_id"], "title": rows[i]["title"],
                                 "error": str(err)[:300]})
                if failures_file is not None:
                    pd.DataFrame(failures).to_csv(failures_file, index=False, encoding="utf-8-sig")
                if n >= 5 and ok == 0:
                    for f in futures:
                        f.cancel()
                    write_jsonl_gz(cfile, ({"key": k, "answer": v} for k, v in cache.items()))
                    raise RuntimeError(f"The first {n} articles all failed; last reason: {str(err)[:200]}")
            if n == 1:
                log.info("First answer after %.1f s: %s", time.time() - t0, answer)
            if n % SAVE_EVERY == 0 or n == len(todo):
                write_jsonl_gz(cfile, ({"key": k, "answer": v} for k, v in cache.items()))
            if n % (SAVE_EVERY * 5) == 0 or n == len(todo) or n in (1, 10):
                rate = (time.time() - t0) / n
                log.info("Labelled %d/%d, %d failed (%.2f s per article, about %.0f min left; %.1f of %d "
                         "requests open on average%s)", n, len(todo), len(failures), rate,
                         rate * (len(todo) - n) / 60, busy[0] / max(time.time() - t0, 1e-9), conc, _speed(stats))
    if gate.outages:
        log.warning("LM Studio's engine stopped %d time(s) during the run (%.0f s paused in all)",
                    gate.outages, gate.down_seconds)
    return [cache.get(k) for k in keys], failures


# ------------------------------------------------------------------------------- step ----
def run_topics(cfg, model=None, limit=None):
    """Returns the topics table. `model` is for tests; `limit` asks at most that many new
    articles (a quick trial: python run.py topics --limit 5)."""
    t = cfg.get("topics") or {}
    topics_file = cfg.path(t.get("file", "steps/s3_topics/resources/topics/topics.tsv"))
    topics = load_topics(topics_file)
    ids = [x for x, _ in topics]
    groups = load_groups(topics_file)
    gnames = list(dict.fromkeys(groups[i] for i in ids))
    merge = {str(k): str(v) for k, v in (t.get("merge") or {}).items()}
    for k, v in merge.items():
        if k not in ids or v not in ids:
            raise ValueError(f"topics.merge: {k} -> {v} names a topic not in {topics_file.name}")
    rows = gather(cfg)
    if model is None:
        model = FakeModel() if t.get("backend") == "fake" else LMStudio(t)
    out = cfg.step_dir("topics")
    answers, failures = label_all(rows, topics, model.model, model, out / "cache", int(t.get("chars", 800)),
                                  limit=limit, failures_file=out / "failures.csv",
                                  concurrency=int(t.get("concurrency", 3)))

    recs = []
    for r, a in zip(rows, answers):
        own = a["topic"] if a else ""
        recs.append({"set": r["set"], "doc_id": r["doc_id"], "outlet": r["outlet"], "section": r["section"],
                     "topic": merge.get(own, own), "group": groups.get(merge.get(own, own), ""),
                     "topic_model": own, "scored": r["scored"],
                     "title": r["title"]})
    df = pd.DataFrame(recs)
    df.drop(columns=["title"]).to_csv(out / "topics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(failures, columns=["set", "doc_id", "title", "error"]).to_csv(
        out / "failures.csv", index=False, encoding="utf-8-sig")
    final = [i for i in ids if i not in merge]
    lab = df[df["topic"] != ""]

    def per_set(col, order, name):
        tab = pd.crosstab(lab[col], lab["set"]).reindex(order, fill_value=0)
        for s_ in [c for c in ("cook", "ours") if c in tab.columns]:
            tab[f"{s_}_share"] = (tab[s_] / tab[s_].sum()).round(3)
        if col == "topic":
            tab.insert(0, "group", [groups[x] for x in tab.index])
        tab.index.name = col
        tab.reset_index().to_csv(out / name, index=False, encoding="utf-8-sig")
        return tab
    summary = per_set("topic", final, "summary.csv")
    gsummary = per_set("group", [g for g in gnames if any(groups[x] == g for x in final)], "summary_groups.csv")

    # Cook: frame x topic and frame x group
    cook_docs = cfg.step_dir("cook") / "labels.csv"
    if cook_docs.exists():
        labels = pd.read_csv(cook_docs, encoding="utf-8-sig")
        frames = [c for c in labels.columns if c != "doc_id"]
        m = labels.merge(lab[lab["set"] == "cook"][["doc_id", "topic", "group"]], on="doc_id")
        for col, order, name in (("topic", final, "frames_by_topic.csv"), ("group", gnames, "frames_by_group.csv")):
            fb = m.groupby(col)[frames].sum().T
            fb = fb.reindex(columns=[c for c in order if c in fb.columns])
            fb.insert(0, "all", fb.sum(axis=1))
            fb.loc["articles"] = [len(m)] + [int((m[col] == c).sum()) for c in fb.columns[1:]]
            fb.index.name = "frame"
            fb.reset_index().to_csv(out / name, index=False, encoding="utf-8-sig")

    # Ours: agreement with the sections that name a topic, judged on GROUPS (section_map.tsv
    # names groups). Only SUBJECT sections (健康, 體育, 財經 ...) count toward the agreement:
    # place sections (國際, 大陸, 兩岸) hold every subject from that place, and topics are by
    # subject, so they are shown but not scored.
    smap = load_section_map(cfg.path(t.get("section_map_file", "steps/s3_topics/resources/topics/section_map.tsv")))
    ours = lab[lab["set"] == "ours"].copy()
    ours["expected"] = ours["section"].map(lambda s: smap[s][0] if s in smap else "")
    ours["kind"] = ours["section"].map(lambda s: smap[s][1] if s in smap else "")
    mapped = ours[ours["expected"] != ""]
    chk = mapped[mapped["kind"] == "subject"]
    agree = float((chk["group"] == chk["expected"]).mean()) if len(chk) else float("nan")
    sa = pd.crosstab(mapped["section"], mapped["group"])
    sa.insert(0, "kind", [smap[s][1] for s in sa.index])
    sa.insert(1, "expected", [smap[s][0] for s in sa.index])
    sa.insert(2, "articles", sa.drop(columns=["kind", "expected"]).sum(axis=1))
    sa.insert(3, "agreement", [round(float(sa.loc[s, sa.loc[s, "expected"]]) / sa.loc[s, "articles"], 3)
                               if sa.loc[s, "expected"] in sa.columns else 0.0 for s in sa.index])
    sa.sort_values(["kind", "expected"], ascending=[False, True]).reset_index().to_csv(
        out / "section_agreement.csv", index=False, encoding="utf-8-sig")
    by_expected = {e: round(float((g["group"] == e).mean()), 3) for e, g in chk.groupby("expected")}
    confusion = {}
    if "cross_strait" in gnames and "politics" in gnames and not merge.get("cross_strait"):
        cs = mapped[mapped["expected"] == "cross_strait"]
        po = mapped[mapped["expected"] == "politics"]
        confusion = {"cross_strait_sections_labelled_politics": round(float((cs["group"] == "politics").mean()), 3)
                     if len(cs) else None,
                     "politics_sections_labelled_cross_strait": round(float((po["group"] == "cross_strait").mean()), 3)
                     if len(po) else None}

    # Hand-check sample. If check_sample.csv already holds marks, the same articles are kept,
    # judged by GROUP: a mark stays where the new label is in the same group as the one you
    # checked, a row whose new label is what your better_topic said becomes correct, and other
    # rows whose group changed are cleared and flagged. Topics with fewer than check_per_topic
    # rows (new atomic topics) are topped up with new rows (label_changed = new). The previous
    # file is kept as check_sample_previous.csv.
    n = int(t.get("check_per_topic", 10))
    by_id = {(r["set"], r["doc_id"]): r for r in rows}
    cols = ["set", "topic", "group", "doc_id", "outlet", "section", "title", "text_start", "correct",
            "better_topic"]

    def fresh(frame):
        f = frame.copy()
        f["text_start"] = [re.sub(r"\s+", " ", by_id[(s_, d)]["text"].replace(PLACEHOLDER, ""))[:300]
                           for s_, d in zip(f["set"], f["doc_id"])]
        f["correct"] = ""
        f["better_topic"] = ""
        return f[cols]

    def group_of(x):
        x = str(x or "").strip().lower()
        if x in groups:
            return groups[x]
        if x in gnames:
            return x
        r = resolve(x, ids)
        return groups[r] if r else (resolve(x, gnames) or "")

    spath = out / "check_sample.csv"
    old = pd.read_csv(spath, dtype=str, keep_default_na=False, encoding="utf-8-sig") if spath.exists() else None
    carried = None
    if old is not None and "correct" in old.columns and (old["correct"].str.strip() != "").any():
        import shutil
        shutil.copyfile(spath, out / "check_sample_previous.csv")
        now = lab.set_index(["set", "doc_id"])[["topic", "group"]]
        smp = old.drop(columns=[c for c in ("short_label", "second_topic", "confidence", "label_changed",
                                            "previous_topic", "group") if c in old.columns])
        smp["previous_topic"] = smp["topic"]
        key = list(zip(smp["set"], smp["doc_id"]))
        smp["topic"] = [now.loc[k, "topic"] if k in now.index else "" for k in key]
        smp["group"] = [now.loc[k, "group"] if k in now.index else "" for k in key]
        changed = smp["group"] != smp["previous_topic"].map(group_of)
        bt = smp["better_topic"].str.strip().str.lower()
        fixed = changed & (bt != "") & ((bt == smp["topic"]) | (bt.map(group_of) == smp["group"]))
        smp.loc[fixed, "correct"] = "y"
        smp.loc[fixed, "better_topic"] = ""
        smp.loc[changed & ~fixed, ["correct", "better_topic"]] = ""
        smp["label_changed"] = ["yes" if c else "" for c in changed]
        carried = int(changed.sum())
        have = smp.groupby(["set", "topic"]).size()
        pool = lab[~lab.set_index(["set", "doc_id"]).index.isin(key)].sample(frac=1, random_state=42)
        add = [g.head(max(0, n - int(have.get(k, 0)))) for k, g in pool.groupby(["set", "topic"])]
        add = fresh(pd.concat(add)) if add else pd.DataFrame(columns=cols)
        add["previous_topic"] = ""
        add["label_changed"] = "new"
        smp = pd.concat([smp[cols + ["previous_topic", "label_changed"]], add], ignore_index=True) \
            .sort_values(["set", "group", "topic"], kind="stable")
        log.info("check_sample.csv: %d checked articles kept, %d changed group (%d now match your better_topic, "
                 "the rest need a new look), %d new rows for topics with fewer than %d; previous file saved as "
                 "check_sample_previous.csv", len(key), carried, int(fixed.sum()), len(add), n)
    else:
        smp = fresh(lab.sample(frac=1, random_state=42).groupby(["set", "topic"]).head(n)
                    .sort_values(["set", "group", "topic"]))
    smp.to_csv(spath, index=False, encoding="utf-8-sig")

    info = {"model": model.model, "topics_file": str(topics_file.relative_to(cfg.base_dir))
            if topics_file.is_relative_to(cfg.base_dir) else str(topics_file),
            "topics_file_md5": hashlib.md5(topics_file.read_bytes()).hexdigest(),
            "chars": int(t.get("chars", 800)), "merge": merge,
            "articles": {s: int((df["set"] == s).sum()) for s in ("ours", "cook")},
            "concurrency": int(t.get("concurrency", 3)), "check_labels_changed": carried,
            "failed": len(failures), "section_agreement": round(agree, 3),
            "section_agreement_by_group": by_expected, "section_articles_checked": int(len(chk)),
            "place_section_articles_shown": int(len(mapped) - len(chk)),
            **confusion}
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")

    for s in ("ours", "cook"):
        log.info("%s by group: %s", s, ", ".join(f"{k} {v}" for k, v in gsummary[s].items()) if s in gsummary else "-")
    log.info("Agreement with outlet subject sections: %.1f%% of %d articles", 100 * agree, len(chk))
    if confusion:
        log.info("Cross-strait sections labelled politics: %s; politics sections labelled cross_strait: %s",
                 confusion["cross_strait_sections_labelled_politics"],
                 confusion["politics_sections_labelled_cross_strait"])
    if failures:
        log.warning("%d articles could not be labelled (failures.csv); run the step again to retry them",
                    len(failures))
    log.info("Saved topics to %s", out)
    return df
