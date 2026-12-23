"""Shared by the benchmarks: parallel runs, summaries and the record of where they ran."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config

from uplift.experiment import plain

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WORKERS = 3


def run_all(function, jobs: list[tuple]) -> list:
    with parallel_config("loky", inner_max_num_threads=1):
        return Parallel(n_jobs=WORKERS)(delayed(function)(*job) for job in jobs)


def shell(*command: str) -> str:
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip()


def mean_and_half(values) -> list[float]:
    """Mean and the half-width of its 95% interval across seeds."""
    values = np.asarray(values, dtype=float)
    return [float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))]


def save(name: str, started: float, load_at_start: tuple, settings: dict, results: dict) -> None:
    changed = shell("git", "status", "--porcelain", "--", "uplift", "bench")
    about = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": shell("git", "rev-parse", "--short", "HEAD") + (" plus uncommitted changes" if changed else ""),
        "machine": f"{shell('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor()}, "
                   f"{os.cpu_count()} cores, {platform.system()} {platform.release()}",
        "python": platform.python_version(), "numpy": version("numpy"), "scikit-learn": version("scikit-learn"),
        "workers": WORKERS, "seconds": round(time.time() - started),
        "load_average_before_and_after": [round(load_at_start[0], 1), round(os.getloadavg()[0], 1)],
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"about": about, "settings": settings, **plain(results)}, indent=1) + "\n")
    print(f"{path.relative_to(ROOT)} written in {about['seconds']} s, load {about['load_average_before_and_after']}")
