import json

import numpy as np
import pytest

from uplift import experiment
from uplift.data import generate
from uplift.experiment import SEGMENTS, plain, run_scenario, split_half


def test_the_halves_share_nobody_and_lose_nobody():
    data = generate("clear", 1001, 0)
    data.X = np.arange(1001.0)[:, None]
    train, test = split_half(data, 0)
    ids = [set(half.X[:, 0]) for half in (train, test)]
    assert not ids[0] & ids[1] and len(ids[0] | ids[1]) == 1001


def test_models_are_trained_on_the_training_half_only(monkeypatch):
    data = generate("clear", 1000, 0)
    train, _ = split_half(data, 5)
    seen = []

    def watching(given, seed):
        seen.append(given.X)
        return lambda X: X[:, 0]

    monkeypatch.setattr(experiment, "MODELS", {"DR": watching, "response": watching})
    experiment.run_split(data, SEGMENTS, 5)
    assert all(np.array_equal(X, train.X) for X in seen)


@pytest.fixture(scope="module")
def clear():
    return plain(run_scenario("clear", 2000, 1))


def test_segments_cover_everyone_once(clear):
    for group in {s["group"] for s in clear["segments"]}:
        assert sum(s["people"] for s in clear["segments"] if s["group"] == group) == pytest.approx(1, abs=1e-4)


def test_segment_shares_add_up_to_the_budget(clear):
    model = clear["models"]["DR"]
    for group in {s["group"] for s in clear["segments"]}:
        total = sum(s["people"] * share[15] for s, share in zip(clear["segments"], model["segment_share"], strict=True)
                    if s["group"] == group)
        assert total == pytest.approx(0.3, abs=1e-3)


def test_result_is_repeatable_and_is_valid_json(clear):
    assert plain(run_scenario("clear", 2000, 1)) == clear
    assert json.loads(json.dumps(clear, allow_nan=False)) == clear


def test_poor_overlap_never_gets_a_normal_verdict():
    result = run_scenario("poor_overlap", 2000, 1)
    assert {word for model in result["models"].values() for word in model["verdict"]} == {"not reliable"}
    assert "qini" not in result["models"]["DR"]
