import math

import numpy as np
import pytest
import torch

from hds.features import extract_features, lookback_ratios, token_uncertainty
from hds.hooks import ResidualCapture


def test_hooks_match_output_hidden_states(tiny_model):
    ids = torch.randint(0, 128, (1, 10))
    with ResidualCapture(tiny_model, layers=[0, 1, 2]) as cap:
        out = tiny_model(input_ids=ids, output_hidden_states=True)
    for L in (0, 1, 2):
        torch.testing.assert_close(cap.cache[L], out.hidden_states[L].float())
    # hooks are removed on exit
    tiny_model(input_ids=ids)
    assert all(len(m._forward_hooks) == 0 for m in tiny_model.modules())


def test_hook_rejects_final_layer(tiny_model):
    with pytest.raises(ValueError):
        ResidualCapture(tiny_model, layers=[3])


def test_token_uncertainty_alignment():
    torch.manual_seed(1)
    logits = torch.randn(6, 20)
    ids = torch.randint(0, 20, (6,))
    lp, ent = token_uncertainty(logits, ids)
    assert math.isnan(lp[0]) and math.isnan(ent[0])
    for t in range(1, 6):   # logits at t-1 score token t
        expect = torch.log_softmax(logits[t - 1], -1)[ids[t]]
        assert abs(lp[t] - expect) < 1e-5
    uniform_lp, uniform_ent = token_uncertainty(torch.zeros(3, 20), torch.tensor([0, 1, 2]))
    assert abs(uniform_ent[1] - math.log(20)) < 1e-5     # flat distribution -> max entropy


def _naive_lookback(attentions, idx, n_prompt):
    out = []
    for A in attentions:
        A = A[0]
        per_tok = []
        for t in idx:
            ctx = A[:, t, :n_prompt].mean(-1)
            new = A[:, t, n_prompt:t + 1].mean(-1)
            per_tok.append(ctx / (ctx + new + 1e-8))
        out.append(torch.stack(per_tok).mean(0))
    return torch.cat(out).numpy()


def test_lookback_vectorised_matches_loop():
    torch.manual_seed(2)
    seq, heads, n_prompt = 12, 4, 5
    mask = torch.tril(torch.ones(seq, seq)).bool()
    atts = []
    for _ in range(3):
        s = torch.randn(1, heads, seq, seq).masked_fill(~mask, float("-inf"))
        atts.append(s.softmax(-1))
    idx = [6, 7, 9]
    np.testing.assert_allclose(lookback_ratios(atts, idx, n_prompt),
                               _naive_lookback(atts, idx, n_prompt), rtol=1e-5)
    with pytest.raises(ValueError):
        lookback_ratios(atts, [3], n_prompt)       # prompt tokens are not "generated"


def test_extract_features_shapes(tiny_model):
    ids = torch.randint(0, 128, (1, 20))
    sents = [{"tok_idx": [12, 13, 14], "label": 0}, {"tok_idx": [15, 16, 17, 18, 19], "label": 1},
             {"tok_idx": [], "label": 0}]
    rows = extract_features(tiny_model, ids, n_prompt=12, sentences=sents, layers=[1, 3])
    assert len(rows) == 2                          # empty sentence skipped
    r = rows[1]
    assert r["label"] == 1 and r["unc"].shape == (5,) and r["unc"][4] == 5
    assert r["hidden"][1].shape == (32,) and r["hidden"][3].shape == (32,)
    assert r["lookback"].shape == (3 * 4,)         # layers * heads
    assert np.all((r["lookback"] >= 0) & (r["lookback"] <= 1))
