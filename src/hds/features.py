"""The three single-pass feature families, computed per sentence.

A  uncertainty : token log-prob and entropy from the logits
B  hidden      : residual-stream vectors pooled over the sentence's tokens
C  lookback    : share of attention on the context vs. on generated tokens,
                 one number per (layer, head)   [Lookback Lens, Chuang et al. 2024]

All functions take ``idx``: the token positions (in the full prompt+response
sequence) that belong to one sentence of the response.
"""

from __future__ import annotations

import numpy as np
import torch

UNC_NAMES = ["mean_logprob", "min_logprob", "mean_entropy", "max_entropy", "n_tokens"]


# ---------------------------------------------------------------- A: uncertainty
def token_uncertainty(logits: torch.Tensor, input_ids: torch.Tensor):
    """Per-token log-prob and entropy, aligned so that entry t describes token t.

    logits: (seq, vocab) for one sequence; input_ids: (seq,).
    The logits at position t-1 are the prediction for token t, so entry 0 is NaN.
    """
    logp = torch.log_softmax(logits.float(), dim=-1)          # (seq, vocab)
    seq = input_ids.shape[0]
    lp = torch.full((seq,), float("nan"))
    ent = torch.full((seq,), float("nan"))
    nxt = input_ids[1:].to(logp.device)
    lp[1:] = logp[:-1].gather(1, nxt[:, None]).squeeze(1).cpu()
    ent[1:] = (-(logp[:-1].exp() * logp[:-1]).sum(-1)).cpu()
    return lp, ent


def uncertainty_features(lp: torch.Tensor, ent: torch.Tensor, idx) -> np.ndarray:
    i = torch.as_tensor(idx)
    a, h = lp[i], ent[i]
    return np.array([a.mean(), a.min(), h.mean(), h.max(), len(idx)], dtype=np.float32)


# ---------------------------------------------------------------- B: hidden states
def pooled_hidden(hidden_states, idx, layers, how: str = "mean") -> dict[int, np.ndarray]:
    """hidden_states: tuple from output_hidden_states (each (1, seq, d)).

    how="mean" averages the sentence's tokens; how="last" takes its final token.
    """
    out = {}
    for L in layers:
        h = hidden_states[L][0, idx]                           # (k, d)
        v = h.mean(0) if how == "mean" else h[-1]
        out[L] = v.float().cpu().numpy()
    return out


# ---------------------------------------------------------------- C: lookback ratio
def lookback_ratios(attentions, idx, n_prompt: int) -> np.ndarray:
    """Mean lookback ratio per (layer, head) over the sentence's tokens.

    For generated token t and one head:
        A_ctx = mean attention from t to prompt tokens [0, n_prompt)
        A_new = mean attention from t to generated tokens [n_prompt, t]
        LR    = A_ctx / (A_ctx + A_new)
    attentions: tuple over layers of (1, heads, seq, seq).
    Returns shape (n_layers * heads,).
    """
    idx_t = torch.as_tensor(idx)
    if (idx_t < n_prompt).any():
        raise ValueError("lookback ratios are only defined for generated tokens")
    pos = idx_t - n_prompt                                     # 0-based position in the response
    feats = []
    for A in attentions:
        rows = A[0][:, idx_t, :].float()                       # (H, k, seq)
        ctx = rows[..., :n_prompt].mean(-1)                    # (H, k)
        cum = rows[..., n_prompt:].cumsum(-1)                  # running sums over response tokens
        H = rows.shape[0]
        new_sum = cum.gather(-1, pos.view(1, -1, 1).expand(H, -1, 1).to(cum.device)).squeeze(-1)
        new = new_sum / (pos + 1).to(new_sum.device)           # mean over n_prompt..t
        feats.append((ctx / (ctx + new + 1e-8)).mean(-1).cpu())  # (H,)
    return torch.cat(feats).numpy().astype(np.float32)


# ---------------------------------------------------------------- one example, all features
@torch.no_grad()
def extract_features(model, input_ids: torch.Tensor, n_prompt: int, sentences: list[dict],
                     layers, pooling: str = "mean", with_lookback: bool = True) -> list[dict]:
    """One teacher-forced forward pass over prompt+response -> features per sentence.

    input_ids: (1, seq). sentences: dicts with a 'tok_idx' list (positions >= n_prompt).
    Sentences with no tokens (e.g. lost to truncation) are skipped.
    """
    out = model(input_ids=input_ids.to(model.device), output_hidden_states=True,
                output_attentions=with_lookback)
    lp, ent = token_uncertainty(out.logits[0], input_ids[0])
    rows = []
    for s in sentences:
        idx = s["tok_idx"]
        if not idx:
            continue
        row = {k: v for k, v in s.items() if k != "tok_idx"}
        row["unc"] = uncertainty_features(lp, ent, idx)
        row["hidden"] = pooled_hidden(out.hidden_states, idx, layers, pooling)
        if with_lookback:
            row["lookback"] = lookback_ratios(out.attentions, idx, n_prompt)
        rows.append(row)
    return rows
