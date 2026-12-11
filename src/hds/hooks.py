"""Forward hooks that copy the residual stream out of chosen layers.

Usage
-----
    with ResidualCapture(model, layers=[8, 16, 24]) as cap:
        model(**inputs)
    h16 = cap.cache[16]          # (batch, seq, d_model), on CPU, float32

This gives the same tensors as ``output_hidden_states=True`` for layers
0..n-1, but lets you keep only the layers you need (saves memory) and is the
mechanism you'd use for real-time interception during generation.
"""

from __future__ import annotations

import torch

from .model import decoder_layers


class ResidualCapture:
    def __init__(self, model, layers, to_cpu: bool = True):
        n = model.config.num_hidden_layers
        for L in layers:
            if not 0 <= L < n:
                raise ValueError(
                    f"layer {L} out of range 0..{n - 1}. (Layer {n} includes the final "
                    "norm; read it from output_hidden_states instead.)")
        self.model, self.layers, self.to_cpu = model, list(layers), to_cpu
        self.cache: dict[int, torch.Tensor] = {}
        self._handles = []

    def _make_hook(self, L):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            h = h.detach()
            self.cache[L] = h.float().cpu() if self.to_cpu else h
        return hook

    def __enter__(self):
        self.cache.clear()
        blocks = decoder_layers(self.model)
        for L in self.layers:
            # layer 0 = embedding output; layer L>=1 = output of block L-1
            module = self.model.model.embed_tokens if L == 0 else blocks[L - 1]
            self._handles.append(module.register_forward_hook(self._make_hook(L)))
        return self

    def __exit__(self, *exc):
        # Always remove hooks; otherwise they fire on every later forward pass.
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False
