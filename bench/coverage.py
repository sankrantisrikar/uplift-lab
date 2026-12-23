"""Do the 95% intervals contain the truth 95% of the time?

One policy is trained once and then judged on many fresh samples, so the true gain is known.

  python -m bench.coverage
"""
import os
import time

import numpy as np

from bench.common import run_all, save
from uplift.data import generate
from uplift.evaluate import BUDGETS, Z, evaluate, person_values, treat_top
from uplift.learners import dr_learner

BATCHES = 50  # simulations are grouped, because starting a job costs more than running one
POPULATION = 400_000
CASES = [  # scenario, method, people in the evaluation half, simulations
    ("clear", "ipw_raw", 4000, 2000),
    ("clear", "ipw", 1000, 2000),
    ("clear", "ipw", 4000, 2000),
    ("flat", "ipw", 4000, 2000),
    ("imbalanced", "ipw", 1000, 2000),
    ("imbalanced", "ipw", 4000, 2000),
    ("confounded", "ipw", 4000, 500),
    ("confounded", "aipw", 4000, 500),
    ("poor_overlap", "ipw", 4000, 500),
    ("poor_overlap", "aipw", 4000, 500),
    ("hidden", "aipw", 4000, 500),
]


def judged_policy(name: str) -> tuple:
    """A DR-learner's ranking, and its true gain at every budget in a large population."""
    score = dr_learner(generate(name, 4000, 123), 0)
    population = generate(name, POPULATION, 987_654)
    chance = treat_top(score(population.X), BUDGETS)
    return score, ((chance - BUDGETS) * population.effect[:, None]).mean(axis=0)


def one_batch(name: str, method: str, n: int, simulations: int, batch: int, score, truth) -> list[tuple]:
    fixed = int(np.argmin(abs(BUDGETS - 0.3)))
    rows = []
    for i in range(simulations // BATCHES):
        seed = 1_000_000 + batch * 1000 + i
        sample = generate(name, n, seed)
        scores, people = score(sample.X), person_values(sample, seed, method)
        curve = evaluate(scores, people, seed=seed)
        without_rule = evaluate(scores, people, seed=seed, min_responders=0)
        half = Z * curve.gain_se
        miss = abs(curve.gain - truth)
        rows.append((
            miss[fixed] <= half[fixed], (miss <= half + 1e-12)[curve.enough].all(),
            (miss <= curve.band + 1e-12)[curve.enough].all(), (miss <= without_rule.band + 1e-12).all(),
            curve.gain[fixed] - truth[fixed], half[fixed], curve.band[fixed],
            (curve.gain - half > 1e-12)[curve.enough].any(), (curve.gain - curve.band > 1e-12)[curve.enough].any(),
            truth[fixed], curve.enough[fixed], curve.enough[1:-1].mean()))
    return rows


def main() -> None:
    started, load, cases = time.time(), os.getloadavg(), []
    for name, method, n, simulations in CASES:
        policy = judged_policy(name)
        batches = run_all(one_batch, [(name, method, n, simulations, b, *policy) for b in range(BATCHES)])
        columns = np.array([row for batch in batches for row in batch], dtype=float)
        mean = columns.mean(axis=0)
        cases.append({
            "scenario": name, "method": method, "people": n, "simulations": len(columns),
            "covered_at_30": mean[0], "covered_at_30_error": 1.96 * np.sqrt(mean[0] * (1 - mean[0]) / len(columns)),
            "whole_curve_with_pointwise": mean[1], "whole_curve_with_band": mean[2],
            "whole_curve_with_band_without_responder_rule": mean[3],
            "bias": mean[4], "half_width": mean[5], "band": mean[6],
            "any_budget_looks_better_pointwise": mean[7], "any_budget_looks_better_band": mean[8],
            "true_gain": mean[9], "enough_at_30": mean[10], "budgets_with_enough": mean[11]})
        print(name, method, n, f"covered {mean[0]:.3f}, band {mean[2]:.3f}", flush=True)
    save("coverage", started, load, {"budget": 0.3, "policy": "DR-learner trained once on 4,000 people"},
         {"cases": cases})


if __name__ == "__main__":
    main()
