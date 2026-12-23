"""What would have happened if we had treated the people this score picks?

Every estimate starts from one weighted value per person, so the interval is the
standard error of a mean. docs/decisions.md section 5 explains the choices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .learners import classify, cross_fit, doubly_robust_effect, make_folds, regress

Z = 1.959964
BUDGETS = np.linspace(0, 1, 51)
MIN_RESPONDERS = 10  # needed in each arm, among those picked and among those left out
OVERLAP_EDGE, OVERLAP_LIMIT = 0.05, 0.05  # at most 5% of people outside [0.05, 0.95]


@dataclass
class PersonValues:
    """Per-person values whose averages estimate the truth.

    effect:    averages to the treatment effect
    untreated: averages to the outcome rate if nobody were treated
    """

    effect: np.ndarray
    untreated: np.ndarray
    propensity: np.ndarray
    estimated: bool  # was the propensity estimated from data?
    treated: np.ndarray
    responded: np.ndarray

    def share_without_overlap(self) -> float:
        outside = (self.propensity < OVERLAP_EDGE) | (self.propensity > 1 - OVERLAP_EDGE)
        return float(outside.mean()) if self.estimated else 0.0


def person_values(data: Dataset, seed: int = 0, method: str | None = None) -> PersonValues:
    """method: 'ipw_raw', 'ipw' (outcome centred) or 'aipw'. The default depends on the design."""
    y, t, estimated = data.outcome, data.treated, data.known_propensity is None
    method = method or ("aipw" if estimated else "ipw")
    fold = make_folds(t, seed)
    e = cross_fit(classify, data.X, t, fold, seed) if estimated else np.full(len(data), data.known_propensity)
    if method == "aipw":
        m0 = cross_fit(regress, data.X, y, fold, seed, only=t == 0)
        m1 = cross_fit(regress, data.X, y, fold, seed, only=t == 1)
    else:
        # Subtracting any constant leaves the target unchanged. The mean outcome removes most noise.
        m0 = m1 = np.full(len(data), y.mean() if method == "ipw" else 0.0)
    return PersonValues(doubly_robust_effect(y, t, e, m0, m1), m0 + (1 - t) * (y - m0) / (1 - e), e, estimated,
                        t, y != 0)


def treat_top(score: np.ndarray, budget: float | np.ndarray) -> np.ndarray:
    """Each person's chance of treatment when the top `budget` share is treated.

    Several budgets give one column each.

    People tied at the cut-off share the remaining places equally, so a constant
    score is exactly random targeting.
    """
    places = np.asarray(budget)[..., None] * len(score)
    values, group, size = np.unique(-score, return_inverse=True, return_counts=True)
    taken_before = np.cumsum(size) - size
    return np.clip((places - taken_before) / size, 0, 1)[..., group].T


@dataclass
class Curve:
    """Estimates at each budget. `band` is the wider half-width that covers the whole curve.

    Where `enough` is false, too few people responded for any interval to be trusted.
    """

    budgets: np.ndarray
    gain: np.ndarray
    gain_se: np.ndarray
    band: np.ndarray
    enough: np.ndarray
    value: np.ndarray
    value_se: np.ndarray
    area: float  # average gain over all budgets
    area_se: float

    def at(self, budget: float) -> int:
        return int(np.argmin(abs(self.budgets - budget)))


def evaluate(score: np.ndarray, people: PersonValues, budgets=BUDGETS, seed: int = 0,
             min_responders: float = MIN_RESPONDERS) -> Curve:
    n = len(score)
    chance = treat_top(score, budgets)
    gains = (chance - budgets) * people.effect[:, None]
    values = people.untreated[:, None] + chance * people.effect[:, None]
    gain_se = gains.std(axis=0, ddof=1) / np.sqrt(n)
    enough = fewest_responders(chance, people) >= min_responders
    band = band_width(gains[:, enough], gain_se[enough], seed) * gain_se
    area = gains.mean(axis=1)
    return Curve(np.asarray(budgets), gains.mean(axis=0), gain_se, band, enough,
                 values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(n),
                 float(area.mean()), float(area.std(ddof=1) / np.sqrt(n)))


def fewest_responders(chance: np.ndarray, people: PersonValues) -> np.ndarray:
    """At each budget, the smallest count of responders in either arm, picked or left out.

    With three treated people and no responder, the estimate is wrong and its standard
    error is close to zero, so the interval would be confidently wrong.
    """
    counts = []
    for arm in (0, 1):
        responders = people.responded & (people.treated == arm)
        counts += [chance[responders].sum(axis=0), (1 - chance[responders]).sum(axis=0)]
    return np.min(counts, axis=0)


def band_width(gains: np.ndarray, se: np.ndarray, seed: int, draws: int = 1000) -> float:
    """How many standard errors cover the whole curve 95% of the time (multiplier bootstrap)."""
    moving = se > 1e-12  # the gain is exactly zero at budgets 0 and 1
    if not moving.any():
        return Z
    centred = gains[:, moving] - gains[:, moving].mean(axis=0)
    covariance = centred.T @ centred / len(gains) ** 2
    spread, directions = np.linalg.eigh(covariance)
    noise = np.random.default_rng(seed).standard_normal((draws, len(spread)))
    simulated = noise @ (directions * np.sqrt(np.clip(spread, 0, None))).T
    return max(Z, float(np.quantile(np.abs(simulated / se[moving]).max(axis=1), 0.95)))


def verdict(gain: float, half_width: float, share_without_overlap: float = 0.0, enough: bool = True) -> str:
    if share_without_overlap > OVERLAP_LIMIT:
        return "not reliable"
    if not enough:
        return "cannot tell"
    if gain - half_width > 0:
        return "better"
    return "worse" if gain + half_width < 0 else "cannot tell"


def compare(score: np.ndarray, other: np.ndarray, people: PersonValues, budget: float) -> tuple[float, float]:
    """Gain of one ranking over another on the same people, and the half-width of its 95% interval."""
    values = (treat_top(score, budget) - treat_top(other, budget)) * people.effect
    return float(values.mean()), float(Z * values.std(ddof=1) / np.sqrt(len(values)))


def true_gain(score: np.ndarray, effect: np.ndarray, budget: float) -> float:
    return float(np.mean((treat_top(score, budget) - budget) * effect))


def pehe(score: np.ndarray, effect: np.ndarray) -> float:
    """Typical error of one person's estimated effect. Needs the truth, so synthetic data only."""
    return float(np.sqrt(np.mean((score - effect) ** 2)))


def qini(score: np.ndarray, data: Dataset, budgets=BUDGETS) -> float:
    """Classic Qini coefficient: area between the uplift curve and the random line.

    The classic formula counts extra outcomes among treated people only, so it is
    divided by their number. That puts it on the same scale as Curve.area.
    """
    if data.known_propensity is None:
        raise ValueError("The classic Qini curve needs randomised treatment.")
    y, t, curve = data.outcome, data.treated, []
    for b in budgets:
        chance = treat_top(score, b)
        in_treated, in_control = (chance * t).sum(), (chance * (1 - t)).sum()
        scale = in_treated / in_control if in_control else 0.0
        curve.append((chance * t * y).sum() - (chance * (1 - t) * y).sum() * scale)
    curve = np.array(curve) / t.sum()
    return float(np.mean(curve - np.asarray(budgets) * curve[-1]))


def subgroup_effect(people: PersonValues, member: np.ndarray) -> tuple[float, float]:
    """Average effect inside a group, and the half-width of its 95% interval."""
    values = people.effect[member]
    return float(values.mean()), float(Z * values.std(ddof=1) / np.sqrt(len(values)))
