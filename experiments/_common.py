"""Shared setup for experiment scripts: makes `import hds` work without installing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs"
RESULTS = ROOT / "results"


def default_layers(n_layers: int, k: int = 10) -> list[int]:
    """About k layers spread evenly from early to final (always includes the last)."""
    return sorted({max(1, round(n_layers * (i + 1) / k)) for i in range(k)})


def print_table(rows: list[dict], cols: list[str]):
    print("  ".join(f"{c:>10}" for c in cols))
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:>10.3f}" if isinstance(v, float) else f"{str(v):>10}")
        print("  ".join(cells))
