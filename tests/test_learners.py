import numpy as np
import pytest

from uplift.data import MOBILE, SCENARIOS, Dataset, draw_features, generate
from uplift.evaluate import pehe, person_values, true_gain
from uplift.learners import (
    LEARNERS,
    MODELS,
    cross_fit,
    doubly_robust_effect,
    make_folds,
    regress,
)


@pytest.fixture(scope="module")
def big_effect():
    """40,000 people. On mobile the effect is +0.30, otherwise zero."""
    rng = np.random.default_rng(0)
    X = draw_features(40_000, rng)
    treated = (rng.random(len(X)) < 0.5).astype(int)
    effect = 0.30 * X[:, MOBILE]
    outcome = (rng.random(len(X)) < 0.2 + treated * effect).astype(float)
    return Dataset(X, treated, outcome, 0.5, effect)


@pytest.mark.parametrize("name", LEARNERS)
def test_recovers_a_known_effect(big_effect, name):
    score = LEARNERS[name](big_effect, 0)(big_effect.X)
    on_mobile = big_effect.X[:, MOBILE] == 1
    assert score[on_mobile].mean() == pytest.approx(0.30, abs=0.03)
    assert score[~on_mobile].mean() == pytest.approx(0.00, abs=0.03)
    assert pehe(score, big_effect.effect) < 0.05


@pytest.mark.parametrize("name", LEARNERS)
def test_recovers_the_effect_despite_a_measured_confounder(name):
    data = generate("confounded", 40_000, 3)
    naive = data.outcome[data.treated == 1].mean() - data.outcome[data.treated == 0].mean()
    truth = data.effect.mean()
    assert naive - truth > 0.02, "the confounder must bias the plain comparison"
    assert LEARNERS[name](data, 0)(data.X).mean() == pytest.approx(truth, abs=0.012)


@pytest.mark.parametrize("name", LEARNERS)
def test_shuffled_treatment_gives_no_uplift(big_effect, name):
    shuffled = Dataset(big_effect.X, np.random.default_rng(1).permutation(big_effect.treated),
                       big_effect.outcome, 0.5)
    score = LEARNERS[name](shuffled, 0)(big_effect.X)
    assert abs(score.mean()) < 0.015
    assert abs(true_gain(score, big_effect.effect, 0.5)) < 0.075 / 2  # a perfect score would reach 0.075


def spy(used):
    """A model that notes which row numbers trained it, and which it was asked to predict."""

    def fit(X, y, seed):
        trained_on = set(X[:, 0])

        def predict(new):
            used.append((trained_on, set(new[:, 0])))
            return np.zeros(len(new))

        return predict

    return fit


def test_cross_fitting_never_predicts_a_row_it_trained_on():
    treated = (np.random.default_rng(0).random(500) < 0.3).astype(int)
    rows, used = np.arange(500.0)[:, None], []
    cross_fit(spy(used), rows, np.zeros(500), make_folds(treated, 0), 0, only=treated == 0)
    assert len(used) == 5
    for trained_on, predicted in used:
        assert not trained_on & predicted
        assert all(treated[int(row)] == 0 for row in trained_on)
    assert set.union(*(predicted for _, predicted in used)) == set(range(500))


def test_cross_fitting_cannot_memorise_noise():
    """The outcome is pure noise, so honest predictions cannot correlate with it."""
    rng = np.random.default_rng(0)
    X, noise = rng.normal(size=(2000, 6)), rng.normal(size=2000)
    honest = cross_fit(regress, X, noise, make_folds(rng.integers(0, 2, 2000), 0), 0)
    in_sample = regress(X, noise, 0)(X)
    assert np.corrcoef(in_sample, noise)[0, 1] > 0.3
    assert abs(np.corrcoef(honest, noise)[0, 1]) < 0.08


@pytest.mark.parametrize("name", ["R", "DR"])
def test_learner_nuisance_models_never_see_the_row_they_predict(monkeypatch, name):
    """Follow the real learner: watch every model it fits on an ID column."""
    import uplift.learners as module

    seen, real = [], module.cross_fit

    def watched(fit, X, y, fold, seed, only=None):
        def recording_fit(train_X, train_y, s):
            model, ids = fit(train_X, train_y, s), set(train_X[:, -1])
            return lambda new: (seen.append(ids & set(new[:, -1])), model(new))[1]

        return real(recording_fit, X, y, fold, seed, only)

    monkeypatch.setattr(module, "cross_fit", watched)
    data = generate("confounded", 1000, 0)
    data.X = np.column_stack([data.X, np.arange(1000.0)])
    module.LEARNERS[name](data, 0)
    assert len(seen) == {"R": 10, "DR": 15}[name]
    assert not any(seen)


def test_r_learner_weights_cut_the_noise_when_few_are_treated(monkeypatch):
    """Without the weights the R-learner is still right on average, so test its precision."""
    import uplift.learners as module

    data = generate("imbalanced", 8000, 0)
    weighted = pehe(module.r_learner(data, 0)(data.X), data.effect)
    real = module.regress
    monkeypatch.setattr(module, "regress", lambda X, y, seed, weight=None: real(X, y, seed))
    unweighted = pehe(module.r_learner(data, 0)(data.X), data.effect)
    assert weighted < 0.9 * unweighted


def test_folds_spread_a_rare_treatment_evenly():
    treated = np.zeros(1000, int)
    treated[:23] = 1
    counts = np.bincount(make_folds(treated, 0)[:23], minlength=5)
    assert counts.min() >= 4


def test_doubly_robust_effect_survives_one_wrong_model():
    data = generate("confounded", 200_000, 5)
    scenario = SCENARIOS["confounded"]
    m0 = scenario.base_rate(data.X, None)
    m1, e, wrong = m0 + data.effect, data.propensity, np.full(len(data), 0.4)
    truth = data.effect.mean()

    def estimate(e, m0, m1):
        return doubly_robust_effect(data.outcome, data.treated, e, m0, m1).mean()

    assert estimate(e, wrong, wrong) == pytest.approx(truth, abs=0.01)
    assert estimate(wrong, m0, m1) == pytest.approx(truth, abs=0.01)
    assert abs(estimate(wrong, wrong, wrong) - truth) > 0.03


def test_hidden_confounder_fools_the_evaluation():
    """A known failure, kept as a test so nobody claims otherwise."""
    data = generate("hidden", 40_000, 0)
    effect = person_values(data).effect
    on_mobile = data.X[:, MOBILE] == 1
    assert np.ptp(data.effect) == 0
    assert effect[on_mobile].mean() - effect[~on_mobile].mean() > 0.10


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_are_valid_and_repeatable(name):
    first, again = generate(name, 5000, 7), generate(name, 5000, 7)
    assert np.array_equal(first.X, again.X) and np.array_equal(first.outcome, again.outcome)
    base = SCENARIOS[name].base_rate(first.X, np.zeros(5000))
    for hidden in (0, 1):
        base = SCENARIOS[name].base_rate(first.X, np.full(5000, float(hidden)))
        assert base.min() >= 0 and (base + first.effect).max() <= 1 and (base + first.effect).min() >= 0
    assert 0 < first.propensity.min() and first.propensity.max() < 1


@pytest.mark.parametrize("name", MODELS)
def test_same_seed_gives_the_same_scores(name):
    data = generate("clear", 1500, 0)
    assert np.array_equal(MODELS[name](data, 4)(data.X), MODELS[name](data, 4)(data.X))
