"""Experiment 3: extract the three feature families from RAGTruth (the GPU step).

    python experiments/exp03_ragtruth_features.py --inspect                 # look at 1 example first
    python experiments/exp03_ragtruth_features.py --train 400 --test 150    # ~20-40 min on a T4
    python experiments/exp03_ragtruth_features.py --model Qwen/Qwen2.5-0.5B-Instruct --train 40 --test 20   # CPU smoke test

For every response: ONE teacher-forced forward pass over (prompt + response),
then per sentence:
  unc       5 numbers   (mean/min log-prob, mean/max entropy, n_tokens)
  hidden_L  d_model     (mean of the sentence's residual-stream vectors at layer L)
  lookback  layers*heads (lookback ratio per attention head)
Saved to outputs/ragtruth_<model>.npz, plus a .jsonl with each sentence's text.
"""

import argparse
import json
import random
import time

import numpy as np
from tqdm import tqdm

import _common
from hds.data import ragtruth
from hds.features import UNC_NAMES, extract_features
from hds.model import DEFAULT_MODEL, describe, load_model


def inspect(tok, rec):
    print("record keys:", sorted(rec))
    print("task:", rec["task"], "| model:", rec["model"], "| split:", rec["split"])
    print("\n--- prompt (first 600 chars) ---\n", rec["prompt"][:600])
    print("\n--- response ---\n", rec["response"])
    print("\n--- labels ---")
    for lab in rec.get("labels", []):
        s, e = int(lab["start"]), int(lab["end"])
        print(f"  {lab.get('label_type')}: text={lab.get('text')!r}  response[{s}:{e}]={rec['response'][s:e]!r}")
    prep = ragtruth.prepare(tok, rec, max_len=None)
    enc, sents = prep
    print(f"\nprompt tokens: {enc['n_prompt']}, total tokens: {enc['input_ids'].shape[1]}")
    ids = enc["input_ids"][0].tolist()
    for s in sents:
        print(f"\n[label={s['label']}] {s['text']!r}")
        print("   tokens:", tok.decode([ids[i] for i in s["tok_idx"]])[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train", type=int, default=400, help="responses from the train split")
    ap.add_argument("--test", type=int, default=150, help="responses from the test split")
    ap.add_argument("--tasks", nargs="+", default=list(ragtruth.TASKS))
    ap.add_argument("--layers", type=int, nargs="+", help="default: ~10 evenly spaced layers")
    ap.add_argument("--max-len", type=int, default=1536, help="skip longer inputs (memory)")
    ap.add_argument("--pooling", choices=["mean", "last"], default="mean")
    ap.add_argument("--no-lookback", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="print one example and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.inspect:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        recs = ragtruth.load_records("train", tasks=args.tasks)
        rec = next((r for r in recs if r.get("labels")), recs[0])
        inspect(tok, rec)
        return

    model, tok = load_model(args.model, eager_attention=not args.no_lookback)
    info = describe(model)
    layers = args.layers or _common.default_layers(info["layers"])
    print(info, "\nlayers:", layers)

    rng = random.Random(args.seed)
    rows, dropped, t0 = [], 0, time.time()
    for split, limit in (("train", args.train), ("test", args.test)):
        recs = ragtruth.load_records(split, tasks=args.tasks)
        rng.shuffle(recs)
        recs = recs[:limit]
        for rec in tqdm(recs, desc=split):
            prep = ragtruth.prepare(tok, rec, args.max_len)
            if prep is None:
                dropped += 1
                continue
            enc, sents = prep
            for r in extract_features(model, enc["input_ids"], enc["n_prompt"], sents, layers,
                                      args.pooling, with_lookback=not args.no_lookback):
                r.update(split=split, task=rec["task"], source_id=str(rec["source_id"]),
                         response_id=str(rec["id"]), gen_model=rec["model"])
                rows.append(r)
    secs = time.time() - t0
    n_resp = args.train + args.test - dropped
    print(f"\n{len(rows)} sentences from {n_resp} responses; dropped {dropped} over max-len; "
          f"{secs / max(n_resp, 1):.2f}s per response")

    y = np.array([r["label"] for r in rows])
    for t in args.tasks:
        m = np.array([r["task"] == t for r in rows])
        if m.any():
            print(f"  {t:9s} sentences {m.sum():5d}  hallucinated {y[m].mean():.1%}")

    tag = args.model.split("/")[-1]
    _common.OUT.mkdir(exist_ok=True)
    arrays = {
        "y": y,
        "unc": np.stack([r["unc"] for r in rows]),
        "split": np.array([r["split"] for r in rows]),
        "task": np.array([r["task"] for r in rows]),
        "source_id": np.array([r["source_id"] for r in rows]),
        "gen_model": np.array([r["gen_model"] for r in rows]),
        "layers": np.array(layers),
    }
    for L in layers:
        arrays[f"hidden_{L}"] = np.stack([r["hidden"][L] for r in rows]).astype(np.float16)
    if not args.no_lookback:
        arrays["lookback"] = np.stack([r["lookback"] for r in rows])
    path = _common.OUT / f"ragtruth_{tag}.npz"
    np.savez_compressed(path, **arrays)
    with open(_common.OUT / f"ragtruth_{tag}_sentences.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("response_id", "split", "task", "label", "text")},
                               ensure_ascii=False) + "\n")
    (_common.OUT / f"ragtruth_{tag}_meta.json").write_text(json.dumps(
        {"model": args.model, "layers": layers, "pooling": args.pooling, "unc_names": UNC_NAMES,
         "lookback": not args.no_lookback, "max_len": args.max_len, **info}, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
