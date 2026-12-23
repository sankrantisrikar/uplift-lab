import numpy as np
import pytest

from uplift.data import SCENARIOS, generate
from uplift.evaluate import (
    BUDGETS,
    Z,
    evaluate,
    person_values,
    qini,
    subgroup_effect,
    treat_top,
    true_gain,
    verdict,
)


def test_treats_exactly_the_budget_and_the_highest_scores():
    score = np.array([0.1, 0.9, 0.5, 0.7])
    assert treat_top(score, 0.5).tolist() == [0, 1, 0, 1]
    for budget in (0, 0.13, 0.5, 1):
        assert treat_top(np.random.default_rng(0).normal(size=997), budget).mean() == pytest.approx(budget)


def test_ties_share_the_remaining_places():
    assert treat_top(np.array([3, 1, 1, 0]), 0.5).tolist() == [1, 0.5, 0.5, 0]


def test_a_constant_score_is_exactly_random_targeting():
    data = generate("clear", 2000, 0)
    curve = evaluate(np.zeros(2000), person_values(data))
    assert np.allclose(curve.gain, 0) and np.allclose(curve.gain_se, 0)
    assert verdict(round(curve.gain[15], 12), curve.band[15]) == "cannot tell"


def test_curve_ends_at_treat_nobody_and_treat_everyone():
    data = generate("clear", 200_000, 0)
    curve = evaluate(data.effect, person_values(data))
    base = SCENARIOS["clear"].base_rate(data.X, None).mean()
    assert curve.value[0] == pytest.approx(base, abs=0.005)
    assert curve.value[-1] == pytest.approx(base + data.effect.mean(), abs=0.005)
    assert curve.gain[0] == pytest.approx(0) and curve.gain[-1] == pytest.approx(0)


@pytest.mark.parametrize("name", ["clear", "imbalanced", "confounded"])
def test_estimates_match_the_truth_with_enough_data(name):
    data = generate(name, 200_000, 1)
    curve = evaluate(data.effect, person_values(data))
    i = curve.at(0.3)
    truth = true_gain(data.effect, data.effect, 0.3)
    assert truth > 0.02
    assert abs(curve.gain[i] - truth) < 3 * curve.gain_se[i]


def test_centring_keeps_the_answer_and_cuts_the_noise():
    data = generate("clear", 100_000, 2)
    raw, centred = (evaluate(data.effect, person_values(data, method=m)) for m in ("ipw_raw", "ipw"))
    i = raw.at(0.3)
    assert raw.gain[i] == pytest.approx(centred.gain[i], abs=0.006)
    assert centred.gain_se[i] < 0.95 * raw.gain_se[i]


def test_intervals_shrink_with_the_square_root_of_the_sample():
    small, large = (evaluate(d.effect, person_values(d)) for d in (generate("clear", n, 0) for n in (4000, 64_000)))
    assert small.gain_se[15] / large.gain_se[15] == pytest.approx(4, rel=0.15)


def test_the_whole_curve_band_is_wider_than_one_interval():
    data = generate("clear", 4000, 0)
    curve = evaluate(data.effect, person_values(data))
    assert (curve.band >= Z * curve.gain_se - 1e-12).all()
    assert curve.band[15] > 1.2 * Z * curve.gain_se[15]


def test_no_verdict_where_too_few_people_responded():
    """200 treated people, picking the top 2%: about four of them, often with no responder."""
    data = generate("imbalanced", 4000, 0)
    curve = evaluate(data.effect, person_values(data))
    assert not curve.enough[1] and curve.enough[15]
    assert verdict(0.03, 0.01, enough=False) == "cannot tell"
    assert evaluate(data.effect, person_values(data), min_responders=0).enough.all()


def test_shuffled_treatment_shows_no_gain_even_for_a_perfect_score():
    data = generate("clear", 50_000, 4)
    data.treated = np.random.default_rng(0).permutation(data.treated)
    curve = evaluate(data.effect, person_values(data))
    assert abs(curve.gain[15]) < 3 * curve.gain_se[15]


def test_reversing_a_good_score_is_worse_than_random():
    data = generate("trap", 40_000, 0)
    curve = evaluate(-data.effect, person_values(data))
    i = curve.at(0.3)
    assert verdict(curve.gain[i], curve.band[i]) == "worse"


def test_verdicts():
    assert verdict(0.03, 0.02) == "better"
    assert verdict(-0.03, 0.02) == "worse"
    assert verdict(0.01, 0.02) == "cannot tell"
    assert verdict(0.03, 0.02, share_without_overlap=0.06) == "not reliable"


def test_poor_overlap_is_refused_and_good_overlap_is_not():
    assert person_values(generate("poor_overlap", 4000, 0)).share_without_overlap() > 0.05
    assert person_values(generate("confounded", 4000, 0)).share_without_overlap() < 0.05
    # 5% treated by a known coin flip is uncertain, not unreliable.
    assert person_values(generate("imbalanced", 4000, 0)).share_without_overlap() == 0


def test_classic_qini_agrees_with_area_over_random():
    data = generate("clear", 200_000, 0)
    curve = evaluate(data.effect, person_values(data))
    assert qini(data.effect, data) == pytest.approx(curve.area, abs=0.002)
    assert qini(np.zeros(len(data)), data) == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="randomised"):
        qini(data.effect[:100], generate("confounded", 100, 0))


def test_subgroup_effects_match_the_truth():
    data = generate("clear", 200_000, 0)
    discount = data.X[:, 4] == 1
    effect, half = subgroup_effect(person_values(data), discount)
    assert abs(effect - data.effect[discount].mean()) < 1.6 * half


def test_budgets_cover_zero_to_one():
    assert BUDGETS[0] == 0 and BUDGETS[-1] == 1 and 0.3 in np.round(BUDGETS, 10)
