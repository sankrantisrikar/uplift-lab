"""Plant one bug at a time in a copy of the code. The tests must notice each one.

  python -m scripts.mutation_check

A clean copy runs first, because a broken harness would look like a catch.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ["tests/test_learners.py", "tests/test_evaluate.py", "tests/test_experiment.py"]
BUGS = [  # what goes wrong, file, right text, wrong text
    ("cross-fitting trains on the rows it predicts", "learners.py", "(fold != k) & allowed", "(fold >= 0) & allowed"),
    ("X-learner weights swapped", "learners.py",
     "e(new) * effect_from_untreated(new) + (1 - e(new)) * effect_from_treated(new)",
     "e(new) * effect_from_treated(new) - (1 - e(new)) * effect_from_untreated(new)"),
    ("R-learner without its weights", "learners.py", "weight=leftover**2", "weight=None"),
    ("treated and untreated weights swapped", "learners.py",
     "treated * (y - m1) / e -", "treated * (y - m1) / (1 - e) -"),
    ("propensity fixed at one half when unknown", "learners.py",
     "return cross_fit(classify, data.X, data.treated, fold, seed)", "return np.full(len(data), 0.5)"),
    ("treats the lowest scores", "evaluate.py", "np.unique(-score", "np.unique(score"),
    ("ties broken by row order", "evaluate.py",
     "np.unique(-score,", "np.unique(-score + 1e-9 * np.arange(len(score)),"),
    ("compared with treating nobody, not random", "evaluate.py",
     "gains = (chance - budgets) *", "gains = chance *"),
    ("band no wider than one interval", "evaluate.py",
     "return max(Z, float(np.quantile(", "return min(Z, float(np.quantile("),
    ("interval too narrow", "evaluate.py", "gain_se = gains.std(axis=0, ddof=1) / np.sqrt(n)",
     "gain_se = gains.std(axis=0, ddof=1) / n"),
    ("poor overlap ignored", "evaluate.py", "if share_without_overlap > OVERLAP_LIMIT:", "if False:"),
    ("responder rule ignored", "evaluate.py", ">= min_responders", ">= 0"),
    ("models see the evaluation half", "experiment.py", "fit(train, seed)", "fit(data, seed)"),
]


def tests_pass(bug: tuple | None) -> bool:
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for part in ("uplift", "tests"):
            shutil.copytree(ROOT / part, copy / part)
        shutil.copy(ROOT / "pyproject.toml", copy)
        if bug:
            _, name, right, wrong = bug
            file = copy / "uplift" / name
            code = file.read_text()
            assert code.count(right) == 1, f"'{right}' must appear once in {name}"
            file.write_text(code.replace(right, wrong))
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", *TESTS], cwd=copy,
                              capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2"})
        if done.returncode not in (0, 1):
            raise SystemExit(f"The tests did not run:\n{done.stdout}{done.stderr}")
        return done.returncode == 0


def main() -> None:
    if not tests_pass(None):
        raise SystemExit("The tests fail on the clean copy, so this check proves nothing.")
    print("clean copy: tests pass")
    caught = {}
    for bug in BUGS:
        caught[bug[0]] = not tests_pass(bug)
        print(f"{'caught' if caught[bug[0]] else 'MISSED'}: {bug[0]}", flush=True)
    path = ROOT / "results" / "mutations.json"
    path.write_text(json.dumps({"clean_copy_passes": True, "caught": caught}, indent=1) + "\n")
    if not all(caught.values()):
        raise SystemExit("Some planted bugs were missed.")


if __name__ == "__main__":
    main()
