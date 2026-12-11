"""Experiment 5: the whole loop on your own document and question.

    python experiments/exp05_guardrail_demo.py
    python experiments/exp05_guardrail_demo.py --context my_doc.txt --question "Who designed it?"

1. The model answers from the context (greedy decoding).
2. One teacher-forced pass over prompt + answer extracts the same features as exp03.
3. The probe saved by exp04 scores each sentence; the guardrail decides what to show.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

import _common
from hds.data.ragtruth import build_input, sentence_spans, token_indices
from hds.features import extract_features
from hds.guard import guard
from hds.model import load_model

CONTEXT = ("The Eiffel Tower was completed in 1889 as the entrance arch for the World's Fair. "
           "The tower is 330 metres tall. Its design came from Maurice Koechlin and Emile Nouguier, "
           "two engineers at Gustave Eiffel's company.")
QUESTION = "When was the Eiffel Tower completed, who designed it, and what was it built for?"

# Modelled on RAGTruth's QA instruction. Compare with real prompts from `exp03 --inspect`
# and keep the wording identical to what your probe was trained on.
TEMPLATE = ("Briefly answer the following question:\n{q}\n"
            "Bear in mind that your response should be strictly based on the following passage:\n"
            "{ctx}\n"
            "In case the passage does not contain the necessary information to answer the question, "
            "please reply with: \"Unable to answer based on given passages.\"\noutput:")


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Qwen2.5-3B-Instruct")
    ap.add_argument("--context", help="path to a .txt file (default: built-in example)")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--answer", help="score this answer instead of generating one")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args()

    b = joblib.load(_common.OUT / f"probe_{args.tag}.joblib")
    model, tok = load_model(b["model"], eager_attention=b["use_lookback"])
    ctx = Path(args.context).read_text(encoding="utf-8") if args.context else CONTEXT
    prompt = TEMPLATE.format(q=args.question, ctx=ctx)

    answer = args.answer or generate(model, tok, prompt, args.max_new_tokens)
    print("ANSWER:\n", answer, "\n")

    enc = build_input(tok, prompt, answer, max_len=None)
    sents = [{"text": answer[s:e], "tok_idx": token_indices(enc["offsets"], enc["base"], s, e,
                                                            enc["n_prompt"])}
             for s, e in sentence_spans(answer)]
    rows = extract_features(model, enc["input_ids"], enc["n_prompt"], sents, [b["layer"]],
                            b["pooling"], with_lookback=b["use_lookback"])
    X = np.stack([np.hstack([r["unc"], r["hidden"][b["layer"]]] +
                            ([r["lookback"]] if b["use_lookback"] else [])) for r in rows])
    risks = b["clf"].predict_proba(X)[:, 1]

    t = b["threshold"]
    print(f"threshold {t:.2f}")
    for r, p in zip(rows, risks):
        print(f"  risk {p:.2f} {'HOLD' if p >= t else 'pass'}  {r['text']}")
    texts = [r["text"] for r in rows]
    for mode in ("flag", "remove", "abstain"):
        print(f"\n[{mode}] {guard(texts, list(risks), t, mode)}")


if __name__ == "__main__":
    main()
