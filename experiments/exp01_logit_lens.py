"""Experiment 1: watch an answer form layer by layer (logit lens).

    python experiments/exp01_logit_lens.py                       # Qwen2.5-3B (GPU)
    python experiments/exp01_logit_lens.py --model Qwen/Qwen2.5-0.5B-Instruct   # CPU-friendly

What to look for: early layers predict generic words ("the", "of"); the right
answer usually appears in the middle-to-late layers and gains probability
towards the top. That middle region is where probes tend to work best.
"""

import argparse

import _common  # noqa: F401  (sets up sys.path)
from hds.lens import logit_lens
from hds.model import DEFAULT_MODEL, describe, load_model

PROMPTS = [
    "The Eiffel Tower is located in the city of",
    "The capital of Australia is",
    "The chemical symbol for gold is",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", action="append", help="add your own prompt (repeatable)")
    ap.add_argument("--every", type=int, default=3, help="show every k-th layer")
    args = ap.parse_args()

    model, tok = load_model(args.model, eager_attention=False)
    info = describe(model)
    print("model:", args.model, info)
    n = info["layers"]
    layers = sorted(set(range(0, n + 1, args.every)) | {n})

    for prompt in args.prompt or PROMPTS:
        print(f"\n=== {prompt!r}")
        print(f"     tokens: {tok.tokenize(prompt)}")
        for L, top in logit_lens(model, tok, prompt, layers=layers, k=3):
            guesses = "   ".join(f"{t!r:>14} {p:5.1%}" for t, p in top)
            print(f"layer {L:2d} | {guesses}")


if __name__ == "__main__":
    main()
