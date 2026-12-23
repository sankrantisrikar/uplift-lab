"""The Hillstrom e-mail test: 64,000 customers, randomly sent a men's, a women's or no e-mail.

Its page states no licence, so no rows are stored in this repository.
`python -m scripts.download_hillstrom` fetches the file into data/, which Git ignores.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .data import Dataset

PATH = Path(__file__).resolve().parent.parent / "data" / "hillstrom.csv"
FEATURES = ["recency", "history", "mens", "womens", "newbie", "suburban", "urban", "phone", "web"]
ARMS = {"womens": "Womens E-Mail", "mens": "Mens E-Mail"}
OUTCOMES = {"visit": "visited the site", "conversion": "bought something", "spend": "dollars spent"}

SEGMENTS = [
    ("Bought women's items", "Yes", lambda X: X[:, 3] == 1),
    ("Bought women's items", "No", lambda X: X[:, 3] == 0),
    ("Bought men's items", "Yes", lambda X: X[:, 2] == 1),
    ("Bought men's items", "No", lambda X: X[:, 2] == 0),
    ("Last purchase", "Under 5 months ago", lambda X: X[:, 0] < 5),
    ("Last purchase", "5 months or more", lambda X: X[:, 0] >= 5),
    ("New customer", "Yes", lambda X: X[:, 4] == 1),
    ("New customer", "No", lambda X: X[:, 4] == 0),
]


def features(row: dict) -> list[float]:
    return [float(row["recency"]), float(row["history"]), float(row["mens"]), float(row["womens"]),
            float(row["newbie"]), row["zip_code"] == "Surburban", row["zip_code"] == "Urban",
            row["channel"] == "Phone", row["channel"] == "Web"]


def load(arm: str, outcome: str, path: Path = PATH) -> Dataset:
    """One e-mail against no e-mail. Each group was a random third, so the known probability is one half."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m scripts.download_hillstrom")
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["segment"] in (ARMS[arm], "No E-Mail")]
    return Dataset(
        np.array([features(row) for row in rows], dtype=float),
        np.array([row["segment"] == ARMS[arm] for row in rows], dtype=int),
        np.array([float(row[outcome]) for row in rows]), 0.5)
