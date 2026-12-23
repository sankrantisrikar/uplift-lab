"""Synthetic customers whose true treatment effect is known."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FEATURES = ["recency", "orders", "tenure", "visits", "discount_user", "mobile"]
RECENCY, ORDERS, TENURE, VISITS, DISCOUNT, MOBILE = range(len(FEATURES))


@dataclass
class Dataset:
    """One row per person. `effect` and `propensity` are the truth, for checking only."""

    X: np.ndarray
    treated: np.ndarray
    outcome: np.ndarray
    known_propensity: float | None  # set only when treatment was randomised
    effect: np.ndarray | None = None
    propensity: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.outcome)

    def take(self, rows: np.ndarray) -> Dataset:
        def pick(values):
            return None if values is None else values[rows]

        return Dataset(self.X[rows], self.treated[rows], self.outcome[rows], self.known_propensity,
                       pick(self.effect), pick(self.propensity))


@dataclass(frozen=True)
class Scenario:
    title: str
    lesson: str
    base_rate: Callable  # outcome probability without treatment, from (X, hidden)
    effect: Callable  # change in that probability caused by treatment, from X
    propensity: Callable  # probability of being treated, from (X, hidden)
    randomised: bool


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def draw_features(n: int, rng: np.random.Generator) -> np.ndarray:
    tenure = rng.gamma(2.0, 18.0, n)
    orders = rng.poisson(1 + tenure / 24)
    return np.column_stack([
        rng.uniform(0, 12, n),  # months since the last order
        orders,
        tenure,  # months as a customer
        rng.poisson(2 + orders),
        rng.random(n) < 0.4,
        rng.random(n) < 0.5,
    ]).astype(float)


def likes_to_order(X: np.ndarray) -> np.ndarray:
    """Between 0 and 1. High for people who order often, with or without a campaign."""
    return sigmoid(0.9 * (X[:, ORDERS] - 2.5))


def constant(value: float) -> Callable:
    return lambda X, hidden=None: np.full(len(X), value)


def plain_base(X, hidden):
    return 0.08 + 0.20 * likes_to_order(X)


def clear_effect(X):
    """Lapsed discount users gain a lot. Everyone else gains almost nothing."""
    return 0.01 + 0.16 * X[:, DISCOUNT] * sigmoid(X[:, RECENCY] - 5)


def confounded_propensity(X, hidden):
    return sigmoid(-0.8 + 0.7 * X[:, DISCOUNT] + 1.6 * likes_to_order(X))


def extreme_propensity(X, hidden):
    return sigmoid(-4.5 + 3.0 * X[:, DISCOUNT] + 6.0 * likes_to_order(X))


def hidden_propensity(X, hidden):
    """On mobile, a trait we never record decides who is treated."""
    return np.where(X[:, MOBILE] == 1, 0.1 + 0.8 * hidden, 0.5)


SCENARIOS = {
    "clear": Scenario(
        "Clear differences", "Lapsed discount users gain a lot, others almost nothing.",
        plain_base, clear_effect, constant(0.5), True),
    "flat": Scenario(
        "Same effect for all", "Treatment works equally for everyone, so there is nobody better to pick.",
        plain_base, lambda X: constant(0.05)(X), constant(0.5), True),
    "weak": Scenario(
        "Weak differences", "Effects differ, but by less than this much data can show.",
        plain_base, lambda X: 0.03 + 0.02 * X[:, DISCOUNT] * sigmoid(X[:, RECENCY] - 5), constant(0.5), True),
    "trap": Scenario(
        "Response trap", "People who order anyway gain the least from being treated.",
        lambda X, hidden: 0.06 + 0.44 * likes_to_order(X),
        lambda X: 0.13 - 0.14 * likes_to_order(X), constant(0.5), True),
    "aligned": Scenario(
        "Response works", "People who order anyway also gain the most.",
        lambda X, hidden: 0.06 + 0.34 * likes_to_order(X),
        lambda X: 0.14 * likes_to_order(X), constant(0.5), True),
    "imbalanced": Scenario(
        "Few treated", "Clear differences, but only 5% of people were treated.",
        plain_base, clear_effect, constant(0.05), True),
    "confounded": Scenario(
        "Measured confounder", "Frequent buyers were treated more often. The reason is in the data.",
        plain_base, clear_effect, confounded_propensity, False),
    "poor_overlap": Scenario(
        "Poor overlap", "Some people were almost always treated and others almost never.",
        plain_base, clear_effect, extreme_propensity, False),
    "hidden": Scenario(
        "Hidden confounder", "The effect is the same for all, but an unrecorded trait makes it look varied.",
        lambda X, hidden: plain_base(X, hidden) + 0.25 * hidden,
        lambda X: constant(0.05)(X), hidden_propensity, False),
}


def generate(name: str, n: int, seed: int) -> Dataset:
    scenario = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    X = draw_features(n, rng)
    hidden = (rng.random(n) < 0.5).astype(float)
    propensity = scenario.propensity(X, hidden)
    treated = (rng.random(n) < propensity).astype(int)
    effect = scenario.effect(X)
    outcome = (rng.random(n) < scenario.base_rate(X, hidden) + treated * effect).astype(float)
    known = float(propensity[0]) if scenario.randomised else None
    return Dataset(X, treated, outcome, known, effect, propensity)
