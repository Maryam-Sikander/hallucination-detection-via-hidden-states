"""Logit lens: decode intermediate residual-stream states into tokens."""

from __future__ import annotations

import torch


@torch.no_grad()
def logit_lens(model, tok, prompt: str, layers=None, k: int = 3):
    """For each layer, the top-k next-token guesses at the last prompt position.

    Returns a list of (layer, [(token_text, prob), ...]).
    """
    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states
    n = len(hs) - 1
    layers = range(0, n + 1) if layers is None else layers

    rows = []
    for L in layers:
        h = hs[L][:, -1]
        if L < n:                      # the last entry is already normalised
            h = model.model.norm(h)
        probs = model.lm_head(h).float().softmax(-1)[0]
        top = probs.topk(k)
        rows.append((L, [(tok.decode(int(i)), float(p))
                         for p, i in zip(top.values, top.indices)]))
    return rows
