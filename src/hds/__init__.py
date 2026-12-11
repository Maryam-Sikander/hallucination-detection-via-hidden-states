"""hds: hallucination detection via hidden states.

Layer convention used everywhere in this package
------------------------------------------------
"Layer L" means ``outputs.hidden_states[L]`` from Hugging Face:

* L = 0           -> token embeddings (before any decoder block)
* L = 1 .. n-1    -> residual stream after decoder block L
* L = n           -> after the last block AND the final RMSNorm

So for Qwen2.5-3B (36 blocks) valid layers are 0..36.
"""

__version__ = "0.1.0"
