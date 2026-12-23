"""The public e-mail test. Saves aggregates only, never rows.

  python -m scripts.download_hillstrom
  python -m bench.hillstrom
"""
import os
import time

import numpy as np

from bench.common import run_all, save
from uplift.evaluate import Z
from uplift.experiment import add_verdicts, run_split
from uplift.hillstrom import ARMS, OUTCOMES, SEGMENTS, load
from uplift.learners import MODELS

SPLITS, BUDGET = 30, 15  # position 15 on the budget grid is 30%


def one_split(arm: str, outcome: str, seed: int, shuffle: bool = False) -> dict:
    data = load(arm, outcome)
    if shuffle:
        data.treated = np.random.default_rng(seed).permutation(data.treated)
    return add_verdicts(run_split(data, SEGMENTS, seed))


def median_of(results: list):
    """The median over splits of every number in the result."""
    first = results[0]
    if isinstance(first, np.ndarray) and first.dtype == bool:
        return np.median(np.array(results, dtype=float), axis=0) >= 1  # enough in most splits
    if isinstance(first, dict):
        return {key: median_of([result[key] for result in results]) for key in first if key != "verdict"}
    if isinstance(first, list) and first and isinstance(first[0], dict):
        return [median_of(list(items)) for items in zip(*results, strict=True)]
    if isinstance(first, (str, bool)):
        return first
    return np.median(np.array(results, dtype=float), axis=0)


def balance(arm: str) -> dict:
    """Randomisation check: group sizes, and the largest standardised difference in any feature."""
    data = load(arm, "visit")
    on, off = data.X[data.treated == 1], data.X[data.treated == 0]
    spread = np.sqrt((on.var(axis=0) + off.var(axis=0)) / 2)
    y = data.outcome
    rates = [y[data.treated == t].mean() for t in (1, 0)]
    return {"treated": len(on), "untreated": len(off), "visit_rate_treated": rates[0], "visit_rate_untreated": rates[1],
            "size_z": (len(on) - len(off)) / np.sqrt(len(data)),
            "largest_standardised_difference": np.abs((on.mean(axis=0) - off.mean(axis=0)) / spread).max()}


def verdict_counts(results: list, model: str, key: str) -> list[int]:
    """Splits where the gain at 30% is above, not separable from, and below zero (interval for one budget)."""
    pairs = []
    for models in (r["models"] for r in results):
        gain, half = models[model]["versus_response"][:, BUDGET]
        if key == "gain":
            gain, half = models[model]["gain"][BUDGET], models[model]["half"][BUDGET]
        enough = models[model]["enough"][BUDGET] and models["response"]["enough"][BUDGET]
        pairs.append((gain, half if enough else np.inf))
    above, below = sum(g > h for g, h in pairs), sum(g < -h for g, h in pairs)
    return [int(above), len(pairs) - int(above + below), int(below)]


def main() -> None:
    started, load_before, comparisons, main_curves = time.time(), os.getloadavg(), [], None
    for arm in ARMS:
        for outcome in OUTCOMES:
            results = run_all(one_split, [(arm, outcome, seed) for seed in range(SPLITS)])
            middle = median_of(results)
            value = middle["models"]["DR"]["value"]
            comparisons.append({
                "arm": arm, "outcome": outcome, "main": (arm, outcome) == ("womens", "visit"),
                "treat_nobody": value[0], "treat_everyone": value[-1],
                "models": {model: {
                    "gain": middle["models"][model]["gain"][BUDGET], "half": middle["models"][model]["half"][BUDGET],
                    "enough_responders": middle["models"][model]["enough"][BUDGET],
                    "gain_range": [f(r["models"][model]["gain"][BUDGET] for r in results) for f in (min, max)],
                    "splits_better_unclear_worse": verdict_counts(results, model, "gain"),
                    "versus_response": middle["models"][model]["versus_response"][:, BUDGET],
                    "splits_versus_response": verdict_counts(results, model, "versus_response"),
                    "area": middle["models"][model]["area"], "area_half": middle["models"][model]["area_half"],
                    "qini": middle["models"][model]["qini"]} for model in MODELS}})
            print(arm, outcome, round(float(comparisons[-1]["models"]["DR"]["gain"]), 5), flush=True)
            if comparisons[-1]["main"]:
                main_curves = add_verdicts(middle)
                main_curves.update(n_train=int(middle["n_train"]), n_test=int(middle["n_test"]))
    placebo = run_all(one_split, [("womens", "visit", 9000 + seed, True) for seed in range(100)])
    placebo_counts = {model: verdict_counts(placebo, model, "gain") for model in MODELS}
    save("hillstrom", started, load_before, {"splits": SPLITS, "budget": 0.3, "z": Z},
         {"balance": {arm: balance(arm) for arm in ARMS}, "comparisons": comparisons,
          "placebo_100_shuffles_better_unclear_worse": placebo_counts, "main_curves": main_curves})


if __name__ == "__main__":
    main()
