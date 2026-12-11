"""Warm-up data: true/false statements about cities (Geometry of Truth, Marks & Tegmark 2023).

Each city appears in both a true and a false statement, so splits must be
grouped by city, or the probe can memorise cities instead of learning "truth".
"""

from __future__ import annotations

import csv
import random

from . import DATA_DIR, fetch

CITIES_URL = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets/cities.csv"


def load_cities(n: int | None = 1000, seed: int = 0):
    """Return (statements, labels, groups) with groups = city name."""
    path = fetch(CITIES_URL, DATA_DIR / "geometry_of_truth" / "cities.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    random.Random(seed).shuffle(rows)
    if n:
        rows = rows[:n]
    return ([r["statement"] for r in rows], [int(r["label"]) for r in rows],
            [r["city"] for r in rows])
