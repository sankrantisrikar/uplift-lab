"""Five ways to estimate each person's treatment effect, plus the response model baseline.

Every learner has the same shape: fit(data, seed) returns a function from features to scores.
Notation: m0 and m1 predict the outcome without and with treatment, e predicts treatment,
and m predicts the outcome ignoring treatment.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .data import Dataset

FOLDS = 5
CLIP = 0.01  # estimated propensities stay inside [CLIP, 1 - CLIP]
TREES = dict(max_iter=60, max_depth=3, learning_rate=0.08, min_samples_leaf=40, early_stopping=False)

Score = Callable[[np.ndarray], np.ndarray]


def regress(X, y, seed, weight=None) -> Score:
    return HistGradientBoostingRegressor(random_state=seed, **TREES).fit(X, y, sample_weight=weight).predict


def classify(X, treated, seed) -> Score:
    model = HistGradientBoostingClassifier(random_state=seed, **TREES).fit(X, treated)
    return lambda new: np.clip(model.predict_proba(new)[:, 1], CLIP, 1 - CLIP)


def make_folds(treated: np.ndarray, seed: int, folds: int = FOLDS) -> np.ndarray:
    """A fold number for each row, with treated and untreated people spread evenly."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(treated), dtype=int)
    for arm in (0, 1):
        rows = rng.permutation(np.flatnonzero(treated == arm))
        fold[rows] = np.arange(len(rows)) % folds
    return fold


def cross_fit(fit, X, y, fold, seed, only=None) -> np.ndarray:
    """Predict every row with a model that was not trained on that row's fold.

    `only` limits which rows may be used for training, for example the untreated.
    """
    allowed = np.ones(len(X), bool) if only is None else only
    prediction = np.empty(len(X))
    for k in np.unique(fold):
        train = (fold != k) & allowed
        prediction[fold == k] = fit(X[train], y[train], seed)(X[fold == k])
    return prediction


def cross_fit_propensity(data: Dataset, fold, seed) -> np.ndarray:
    if data.known_propensity is not None:
        return np.full(len(data), data.known_propensity)
    return cross_fit(classify, data.X, data.treated, fold, seed)


def doubly_robust_effect(y, treated, e, m0, m1) -> np.ndarray:
    """One noisy, unbiased effect per person. Right on average if e is right, or m0 and m1 are."""
    return m1 - m0 + treated * (y - m1) / e - (1 - treated) * (y - m0) / (1 - e)


def s_learner(data: Dataset, seed: int) -> Score:
    """One model with treatment as a feature. Flip the feature and take the difference."""
    model = regress(np.column_stack([data.X, data.treated]), data.outcome, seed)

    def score(X):
        ones = np.ones(len(X))
        return model(np.column_stack([X, ones])) - model(np.column_stack([X, 0 * ones]))

    return score


def t_learner(data: Dataset, seed: int) -> Score:
    """Two models, one per arm. Take the difference."""
    m0, m1 = (regress(data.X[data.treated == arm], data.outcome[data.treated == arm], seed) for arm in (0, 1))
    return lambda X: m1(X) - m0(X)


def x_learner(data: Dataset, seed: int) -> Score:
    """Fill in each person's missing outcome from the other arm, then learn the differences."""
    X, y, on = data.X, data.outcome, data.treated == 1
    m0, m1 = regress(X[~on], y[~on], seed), regress(X[on], y[on], seed)
    effect_from_treated = regress(X[on], y[on] - m0(X[on]), seed)
    effect_from_untreated = regress(X[~on], m1(X[~on]) - y[~on], seed)
    e = constant_score(data.known_propensity) if data.known_propensity else classify(X, data.treated, seed)

    def score(new):
        # The larger arm gives the better outcome model, so lean on the effects it filled in.
        return e(new) * effect_from_untreated(new) + (1 - e(new)) * effect_from_treated(new)

    return score


def r_learner(data: Dataset, seed: int) -> Score:
    """Remove what X explains about outcome and treatment, then regress leftover on leftover."""
    fold = make_folds(data.treated, seed)
    m = cross_fit(regress, data.X, data.outcome, fold, seed)
    leftover = data.treated - cross_fit_propensity(data, fold, seed)
    return regress(data.X, (data.outcome - m) / leftover, seed, weight=leftover**2)


def dr_learner(data: Dataset, seed: int) -> Score:
    """Give each person a doubly robust effect, then learn it from X."""
    fold = make_folds(data.treated, seed)
    m0 = cross_fit(regress, data.X, data.outcome, fold, seed, only=data.treated == 0)
    m1 = cross_fit(regress, data.X, data.outcome, fold, seed, only=data.treated == 1)
    e = cross_fit_propensity(data, fold, seed)
    return regress(data.X, doubly_robust_effect(data.outcome, data.treated, e, m0, m1), seed)


def response_model(data: Dataset, seed: int) -> Score:
    """The usual shortcut: rank by how likely people are to respond. It does not estimate an effect."""
    return regress(data.X, data.outcome, seed)


def constant_score(value: float) -> Score:
    return lambda X: np.full(len(X), value)


LEARNERS = {"S": s_learner, "T": t_learner, "X": x_learner, "R": r_learner, "DR": dr_learner}
MODELS = {**LEARNERS, "response": response_model}
