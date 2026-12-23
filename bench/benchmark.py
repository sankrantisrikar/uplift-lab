"""Every model on every scenario, over many seeds, at a budget fixed in advance.

  python -m bench.benchmark
"""
import os
import time

import numpy as np

from bench.common import mean_and_half, run_all, save
from uplift.data import SCENARIOS, generate
from uplift.evaluate import Z, compare, evaluate, pehe, person_values, qini, true_gain, verdict
from uplift.experiment import TRUTH_SEED, TRUTH_SIZE, split_half
from uplift.learners import LEARNERS, MODELS

SEEDS, N, BUDGET = 100, 8000, 0.3


def one_run(name: str, seed: int) -> dict:
    train, test = split_half(generate(name, N, seed), seed)
    truth = generate(name, TRUTH_SIZE, TRUTH_SEED)
    people = person_values(test, seed)
    scorers = {model: fit(train, seed) for model, fit in MODELS.items()}
    on_test = {model: score(test.X) for model, score in scorers.items()}
    row = {}
    for model, score in scorers.items():
        curve = evaluate(on_test[model], people, budgets=np.array([BUDGET]), seed=seed)
        gain, half = curve.gain[0], Z * curve.gain_se[0]
        predicted = score(truth.X)
        true = true_gain(predicted, truth.effect, BUDGET)
        row[model] = {
            "true": true, "estimate": gain, "covered": abs(gain - true) <= half,
            "verdict": verdict(round(gain, 12), half, people.share_without_overlap(), curve.enough[0]),
            "verdict_ignoring_overlap": verdict(round(gain, 12), half, enough=curve.enough[0]),
            "versus_response": compare(on_test[model], on_test["response"], people, BUDGET),
            "qini": qini(on_test[model], test) if test.known_propensity else None,
            "pehe": pehe(predicted, truth.effect) if model in LEARNERS else None,
        }
    return row


def share(rows, key, word) -> float:
    return float(np.mean([row[key] == word for row in rows]))


def summarise(name: str, runs: list[dict]) -> dict:
    truth = generate(name, TRUTH_SIZE, TRUTH_SEED)
    summary = {"average_effect": truth.effect.mean(), "effect_spread": truth.effect.std(),
               "best_possible_gain": true_gain(truth.effect, truth.effect, BUDGET), "models": {}}
    for model in MODELS:
        rows = [run[model] for run in runs]
        true = np.array([row["true"] for row in rows])
        summary["models"][model] = {
            "true_gain": mean_and_half(true),
            "true_gain_over_response": mean_and_half(true - [run["response"]["true"] for run in runs]),
            "bias": mean_and_half([row["estimate"] - row["true"] for row in rows]),
            "coverage": np.mean([row["covered"] for row in rows]),
            "verdicts": {word: share(rows, "verdict", word)
                         for word in ("better", "cannot tell", "worse", "not reliable")},
            "better_if_overlap_ignored": share(rows, "verdict_ignoring_overlap", "better"),
            "beats_response": np.mean([row["versus_response"][0] > row["versus_response"][1] for row in rows]),
            "loses_to_response": np.mean([row["versus_response"][0] < -row["versus_response"][1] for row in rows]),
            "pehe": mean_and_half([row["pehe"] for row in rows]) if model in LEARNERS else None,
            "qini": mean_and_half([row["qini"] for row in rows]) if rows[0]["qini"] is not None else None,
        }
    return summary


def main() -> None:
    started, load = time.time(), os.getloadavg()
    jobs = [(name, seed) for name in SCENARIOS for seed in range(SEEDS)]
    runs = run_all(one_run, jobs)
    grouped = {name: runs[i * SEEDS:(i + 1) * SEEDS] for i, name in enumerate(SCENARIOS)}
    save("benchmark", started, load, {"seeds": SEEDS, "people": N, "train": N // 2, "test": N // 2, "budget": BUDGET},
         {"scenarios": {name: summarise(name, rows) for name, rows in grouped.items()}})


if __name__ == "__main__":
    main()
