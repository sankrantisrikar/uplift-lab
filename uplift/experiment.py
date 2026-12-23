"""Train on one half, evaluate on the other, and package the result for the page and the benchmarks."""
from __future__ import annotations

import numpy as np

from .data import DISCOUNT, MOBILE, ORDERS, RECENCY, SCENARIOS, Dataset, generate
from .evaluate import (
    BUDGETS,
    Z,
    compare,
    evaluate,
    pehe,
    person_values,
    qini,
    subgroup_effect,
    treat_top,
    true_gain,
    verdict,
)
from .learners import LEARNERS, MODELS

TRUTH_SEED = 10_000_000  # far from any seed used for an experiment
TRUTH_SIZE = 50_000

# (group, label, rule). Within a group the labels cover everyone once.
SEGMENTS = [
    ("Discount user", "Uses discounts", lambda X: X[:, DISCOUNT] == 1),
    ("Discount user", "Does not", lambda X: X[:, DISCOUNT] == 0),
    ("Last order", "Under 4 months ago", lambda X: X[:, RECENCY] < 4),
    ("Last order", "4 to 8 months ago", lambda X: (X[:, RECENCY] >= 4) & (X[:, RECENCY] < 8)),
    ("Last order", "Over 8 months ago", lambda X: X[:, RECENCY] >= 8),
    ("Past orders", "0 to 2", lambda X: X[:, ORDERS] <= 2),
    ("Past orders", "3 or more", lambda X: X[:, ORDERS] >= 3),
    ("Device", "Mobile", lambda X: X[:, MOBILE] == 1),
    ("Device", "Desktop", lambda X: X[:, MOBILE] == 0),
]


def split_half(data: Dataset, seed: int) -> tuple[Dataset, Dataset]:
    order = np.random.default_rng(seed).permutation(len(data))
    half = len(data) // 2
    return data.take(order[:half]), data.take(order[half:])


def run_split(data: Dataset, segments: list, seed: int, truth: Dataset | None = None) -> dict:
    """Fit every model once and evaluate it at every budget. `truth` is a large synthetic population."""
    train, test = split_half(data, seed)
    people = person_values(test, seed)
    scorers = {name: fit(train, seed) for name, fit in MODELS.items()}
    scores = {name: score(test.X) for name, score in scorers.items()}
    members = [rule(test.X) for _, _, rule in segments]
    result = {
        "n_train": len(train), "n_test": len(test), "randomised": data.known_propensity is not None,
        "without_overlap": people.share_without_overlap(), "budgets": BUDGETS, "models": {}, "segments": [],
    }
    for name, score in scores.items():
        curve = evaluate(score, people, seed=seed)
        chance = treat_top(score, BUDGETS)
        model = {
            "gain": curve.gain, "half": Z * curve.gain_se, "band": curve.band, "enough": curve.enough,
            "value": curve.value, "value_half": Z * curve.value_se,
            "area": curve.area, "area_half": Z * curve.area_se,
            "versus_response": np.array([compare(score, scores["response"], people, b) for b in BUDGETS]).T,
            "segment_share": np.array([chance[member].mean(axis=0) for member in members]),
        }
        if result["randomised"]:
            model["qini"] = qini(score, test)
        if truth is not None:
            predicted = scorers[name](truth.X)
            model["true_gain"] = np.array([true_gain(predicted, truth.effect, b) for b in BUDGETS])
            if name in LEARNERS:
                model["pehe"] = pehe(predicted, truth.effect)
        result["models"][name] = model
    for (group, label, rule), member in zip(segments, members, strict=True):
        effect, half = subgroup_effect(people, member)
        row = {"group": group, "label": label, "people": member.mean(), "effect": effect, "half": half}
        if truth is not None:
            row["true_effect"] = truth.effect[rule(truth.X)].mean()
        result["segments"].append(row)
    return result


def add_verdicts(result: dict) -> dict:
    """The verdict uses the whole-curve band, because a slider invites picking the best-looking budget."""
    for model in result["models"].values():
        model["verdict"] = [
            verdict(gain, band, result["without_overlap"], enough)
            for gain, band, enough in zip(np.round(model["gain"], 12), model["band"], model["enough"], strict=True)]
    return result


def run_scenario(name: str, n: int, seed: int) -> dict:
    scenario = SCENARIOS[name]
    truth = generate(name, TRUTH_SIZE, TRUTH_SEED)
    result = add_verdicts(run_split(generate(name, n, seed), SEGMENTS, seed, truth))
    return {"id": name, "title": scenario.title, "lesson": scenario.lesson, "synthetic": True, "seed": seed,
            "n": n, **result}


def plain(value, digits: int = 5):
    """Turn arrays into short JSON numbers."""
    if isinstance(value, dict):
        return {key: plain(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    return value.item() if isinstance(value, np.generic) else value
