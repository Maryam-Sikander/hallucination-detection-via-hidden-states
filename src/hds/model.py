"""Loading a causal LM in a way that exposes its internals."""

from __future__ import annotations

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # main model (fits a free T4 in fp16)
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # for quick runs on CPU / debugging


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name: str = DEFAULT_MODEL, device: str | None = None,
               dtype: torch.dtype | None = None, eager_attention: bool = True):
    """Return (model, tokenizer) in eval mode.

    eager_attention=True is required to get attention weights back
    (output_attentions=True). The faster SDPA/flash kernels never build the
    attention matrix, so they cannot return it.
    """
    device = device or pick_device()
    if dtype is None:
        # T4 GPUs have no fast bfloat16, so fp16 on GPU; fp32 on CPU.
        dtype = torch.float16 if device == "cuda" else torch.float32

    kwargs = {"attn_implementation": "eager" if eager_attention else "sdpa"}
    # transformers renamed `torch_dtype` to `dtype` in 4.56
    if version.parse(transformers.__version__) >= version.parse("4.56"):
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to(device).eval()
    return model, tok


def decoder_layers(model):
    """The list of decoder blocks (Qwen2 / Llama / Mistral layout)."""
    return model.model.layers


def describe(model) -> dict:
    c = model.config
    return {
        "layers": c.num_hidden_layers,
        "d_model": c.hidden_size,
        "heads": c.num_attention_heads,
        "kv_heads": getattr(c, "num_key_value_heads", c.num_attention_heads),
        "mlp_dim": getattr(c, "intermediate_size", None),
        "vocab": c.vocab_size,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }
