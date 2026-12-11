"""Experiment 2 (warm-up): a truth probe on easy true/false statements.

    python experiments/exp02_truth_probe.py --n 1000
    python experiments/exp02_truth_probe.py --model Qwen/Qwen2.5-0.5B-Instruct --n 400   # CPU

Steps
  1. Run each statement through the model; keep the LAST token's residual stream
     at every layer (the model has read the whole claim by then).
  2. Split by city (each city appears in a true AND a false statement).
  3. Train one logistic-regression probe per layer; plot AUROC vs layer.
  4. Control: shuffled labels at the best layer should give ~0.5.

Expected: high AUROC in the middle layers. If every layer is ~0.5, there is a bug.
"""

import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

import _common
from hds.data.truth import load_cities
from hds.model import DEFAULT_MODEL, describe, load_model
from hds.plots import plot_layer_sweep
from hds.probes import grouped_split, layer_sweep, shuffled_control


@torch.no_grad()
def last_token_states(model, tok, texts, batch_size=16):
    """Returns array (n_layers+1, n_texts, d_model) of last-token hidden states."""
    tok.padding_side = "left"              # so the last real token is always at position -1
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    chunks = []
    for i in tqdm(range(0, len(texts), batch_size), desc="forward"):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)   # correct positions under left padding
        out = model(**enc, position_ids=pos, output_hidden_states=True)
        chunks.append(torch.stack([h[:, -1].float().cpu() for h in out.hidden_states]))
    return torch.cat(chunks, dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    texts, y, cities = load_cities(args.n)
    y = np.array(y)
    print(f"{len(texts)} statements, {y.mean():.0%} true. Example: {texts[0]!r} -> {y[0]}")

    model, tok = load_model(args.model, eager_attention=False)
    print(describe(model))
    H = last_token_states(model, tok, texts, args.batch_size)
    print("hidden states:", H.shape, "(layers+1, statements, d_model)")

    tr, te = grouped_split(cities, test_size=0.25)
    rows = layer_sweep({L: H[L] for L in range(H.shape[0])}, y, tr, te, C=0.1)
    _common.print_table(rows, ["layer", "auroc", "auprc"])

    best = max(rows, key=lambda r: r["auroc"])
    ctrl = shuffled_control(H[best["layer"]], y, tr, te, C=0.1)
    print(f"\nbest layer {best['layer']}: AUROC {best['auroc']:.3f}  |  "
          f"shuffled-label control: {ctrl['auroc']:.3f} (should be ~0.5)")

    tag = args.model.split("/")[-1]
    png = plot_layer_sweep(rows, _common.RESULTS / f"exp02_truth_layers_{tag}.png",
                           f"Truth probe by layer - {tag}", control=ctrl["auroc"])
    (_common.RESULTS / f"exp02_truth_layers_{tag}.json").write_text(
        json.dumps({"model": args.model, "rows": rows, "control": ctrl}, indent=2))
    print("saved", png)


if __name__ == "__main__":
    main()
