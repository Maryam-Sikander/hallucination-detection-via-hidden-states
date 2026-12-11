"""Small plotting helpers (saved to PNG, no display needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_layer_sweep(rows: list[dict], path: Path, title: str, control: float | None = None):
    layers = [r["layer"] for r in rows]
    auc = [r["auroc"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(layers, auc, marker="o", lw=2, color="#2b5d7a", label="probe")
    if control is not None:
        ax.axhline(control, ls="--", color="#cf1d12", label="shuffled-label control")
    ax.axhline(0.5, color="#999", lw=0.8)
    ax.set(xlabel="layer", ylabel="AUROC", ylim=(0.4, 1.0), title=title)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
