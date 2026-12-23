"""How many people do you need before you can tell that targeting works?

  python -m bench.power
"""
import os
import time

import numpy as np

from bench.common import mean_and_half, run_all, save
from uplift.data import generate
from uplift.evaluate import Z, evaluate, person_values, true_gain, verdict
from uplift.experiment import TRUTH_SEED, TRUTH_SIZE, split_half
from uplift.learners import dr_learner

SEEDS, BUDGET = 100, np.array([0.3])
SIZES = [1000, 2000, 4000, 8000, 16_000, 32_000, 64_000]
SCENARIOS = ["clear", "trap", "weak", "flat"]
Z_FOR_80_PERCENT_POWER = 0.841621


def one_run(name: str, n: int, seed: int) -> tuple:
    train, test = split_half(generate(name, n, seed), seed)
    truth = generate(name, TRUTH_SIZE, TRUTH_SEED)
    score = dr_learner(train, seed)
    curve = evaluate(score(test.X), person_values(test, seed), BUDGET, seed)
    word = verdict(round(curve.gain[0], 12), Z * curve.gain_se[0], enough=curve.enough[0])
    return word, true_gain(score(truth.X), truth.effect, 0.3), curve.gain_se[0]


def people_needed(gain: float, spread: float) -> int | None:
    """Evaluation rows for 80% power, if the policy has this true gain and per-person spread."""
    return None if gain < 1e-6 else int(np.ceil(((Z + Z_FOR_80_PERCENT_POWER) * spread / gain) ** 2))


def main() -> None:
    started, load, results = time.time(), os.getloadavg(), {}
    for name in SCENARIOS:
        points = []
        for n in SIZES:
            runs = run_all(one_run, [(name, n, 5000 + seed) for seed in range(SEEDS)])
            words = [run[0] for run in runs]
            points.append({"people": n, "evaluated": n // 2,
                           **{word: np.mean([w == word for w in words]) for word in ("better", "cannot tell", "worse")},
                           "true_gain": mean_and_half([run[1] for run in runs]),
                           "half_width": Z * np.mean([run[2] for run in runs])})
        truth = generate(name, TRUTH_SIZE, TRUTH_SEED)
        best = true_gain(truth.effect, truth.effect, 0.3)
        spread = points[-1]["half_width"] / Z * np.sqrt(points[-1]["evaluated"])
        results[name] = {"points": points, "best_possible_gain": best,
                         "evaluated_needed_for_best": people_needed(best, spread)}
        print(name, [(p["people"], round(p["better"], 2)) for p in points], flush=True)
    save("power", started, load, {"seeds": SEEDS, "budget": 0.3, "model": "DR-learner"}, {"scenarios": results})


if __name__ == "__main__":
    main()
