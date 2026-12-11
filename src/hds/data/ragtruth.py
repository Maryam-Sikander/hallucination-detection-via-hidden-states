"""RAGTruth (Niu et al., ACL 2024): RAG responses with human-marked hallucinated spans.

Files (github.com/ParticleMedia/RAGTruth, folder dataset/):
  response.jsonl     id, source_id, model, temperature, labels, split, quality, response
  source_info.jsonl  source_id, task_type (QA | Summary | Data2txt), source_info, prompt, ...

Pipeline for one response
  1. resolve_spans   : make sure each labelled span really points at its text
  2. label_sentences : split the response into sentences; label 1 if it overlaps a span
  3. build_input     : chat-template prompt + response -> token ids and char offsets
  4. token_indices   : which token positions belong to each sentence
"""

from __future__ import annotations

import json
import re

import torch

from . import DATA_DIR, fetch

BASE_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
TASKS = ("QA", "Summary", "Data2txt")


# ---------------------------------------------------------------- loading
def load_records(split: str | None = None, tasks=TASKS, models=None,
                 skip_bad_quality: bool = True) -> list[dict]:
    """Join response.jsonl with source_info.jsonl. Each record gets 'task' and 'prompt'."""
    d = DATA_DIR / "ragtruth"
    resp_path = fetch(BASE_URL + "response.jsonl", d / "response.jsonl")
    src_path = fetch(BASE_URL + "source_info.jsonl", d / "source_info.jsonl")
    sources = {}
    with open(src_path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            sources[str(s["source_id"])] = s

    out = []
    with open(resp_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            src = sources.get(str(r["source_id"]))
            if src is None:
                continue
            if split and r.get("split") != split:
                continue
            if src.get("task_type") not in tasks:
                continue
            if models and r.get("model") not in models:
                continue
            if skip_bad_quality and r.get("quality", "good") != "good":
                continue
            r["task"] = src["task_type"]
            r["prompt"] = get_prompt(src)
            out.append(r)
    return out


def get_prompt(src: dict) -> str:
    """The exact instruction the original model saw (falls back to the raw source)."""
    if src.get("prompt"):
        return src["prompt"]
    info = src.get("source_info")
    return info if isinstance(info, str) else json.dumps(info, ensure_ascii=False)


# ---------------------------------------------------------------- spans and sentences
def resolve_spans(response: str, labels: list[dict]) -> list[tuple[int, int]]:
    """Return (start, end) character spans that really contain each label's text.

    The README says start/end are positions in the response but does not state
    the unit, so we check: if response[start:end] != text, we use the occurrence
    of `text` closest to `start` instead.
    """
    spans = []
    for lab in labels:
        s, e, text = int(lab["start"]), int(lab["end"]), lab.get("text", "")
        if not text or response[s:e] == text:
            spans.append((s, e))
            continue
        hits = [m.start() for m in re.finditer(re.escape(text), response)]
        if hits:
            best = min(hits, key=lambda h: abs(h - s))
            spans.append((best, best + len(text)))
        else:
            spans.append((s, e))          # could not verify; keep as given
    return spans


_SENT = re.compile(r"[^.!?\n]+(?:[.!?]+|$)", re.M)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Simple sentence splitter on . ! ? and newlines. Good enough to start;
    swap in nltk/spacy later if abbreviations ("e.g.") cause trouble."""
    spans = []
    for m in _SENT.finditer(text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        if e > s:
            spans.append((s, e))
    return spans


def label_sentences(response: str, spans: list[tuple[int, int]]) -> list[dict]:
    sents = []
    for s, e in sentence_spans(response):
        y = int(any(a < e and s < b for a, b in spans))
        sents.append({"start": s, "end": e, "label": y, "text": response[s:e]})
    return sents


# ---------------------------------------------------------------- tokens
def build_input(tok, prompt: str, response: str, max_len: int | None = 2048):
    """Tokenise chat-formatted prompt + response.

    Returns dict(input_ids (1, seq), n_prompt, offsets, base) or None if too long.
    base = character index where the response starts in the full string.
    """
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                              tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = prompt + "\n"
    full = prompt_text + response
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
    if max_len and len(ids) > max_len:
        return None
    base = len(prompt_text)
    n_prompt = next((i for i, (a, b) in enumerate(offsets) if b > base), len(ids))
    return {"input_ids": torch.tensor([ids]), "n_prompt": n_prompt,
            "offsets": offsets, "base": base}


def token_indices(offsets, base: int, start: int, end: int, n_prompt: int) -> list[int]:
    """Token positions whose characters overlap response[start:end]."""
    lo, hi = base + start, base + end
    return [i for i, (a, b) in enumerate(offsets)
            if i >= n_prompt and b > a and a < hi and b > lo]


def prepare(tok, record: dict, max_len: int | None = 2048):
    """Everything needed to extract features for one RAGTruth response, or None."""
    enc = build_input(tok, record["prompt"], record["response"], max_len)
    if enc is None:
        return None
    sents = label_sentences(record["response"],
                            resolve_spans(record["response"], record.get("labels", [])))
    for s in sents:
        s["tok_idx"] = token_indices(enc["offsets"], enc["base"], s["start"], s["end"],
                                     enc["n_prompt"])
    return enc, sents
