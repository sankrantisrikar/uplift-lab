# Interview notes

## The project in 30 seconds

You can treat only some customers. Uplift models estimate who changes because of the treatment. I built five of them and, more importantly, an evaluation that says whether they beat picking at random and when the data cannot tell. On a real e-mail test they beat random, but I could not show that they beat a plain response model.

## Critical code, in reading order

1. `treat_top` in `uplift/evaluate.py`. Turns scores into a chance of treatment. Ties share the remaining places, so a constant score is exactly random.
2. `person_values`. One weighted value per person whose average is the treatment effect. Subtracting the mean outcome does not change the target, because the weights average to zero. It cuts noise.
3. `evaluate`. The gain is the average of `(chance - budget) * effect`. Its interval is a standard error.
4. `band_width`. Draws random curves with the same covariance as the estimate and finds the width that covers a whole curve 95% of the time.
5. `fewest_responders`. The rule added after the coverage check failed.
6. `cross_fit` and `dr_learner` in `uplift/learners.py`.

## Likely questions

**Why not compare with treating nobody?** If the treatment works on average, any ranking beats doing nothing. The comparison with a random group of the same size isolates the value of the ranking.

**Why subtract the budget in `chance - budget`?** Random targeting gives everyone a chance equal to the budget. The difference is what the ranking changes.

**What does doubly robust mean?** The estimate is right on average if either the outcome models or the propensity model is right. `test_doubly_robust_effect_survives_one_wrong_model` shows both cases, and that it fails when both are wrong.

**Why cross-fit?** A flexible model partly memorises its training outcomes. Its leftovers are then too small, and the effect model learns from the wrong signal.

**Why can the response model win?** If likely buyers also gain the most, predicting orders is an easier problem that gives the same order. It learns from outcomes directly, while an effect is a small difference between two noisy quantities.

**Why did the S-learner do so well?** Probably (I did not test the reason) because the effect is small beside the outcome. One model on all the data adds less noise than two models subtracted. It also shrinks effects towards zero, which hurts estimates of size more than it hurts rankings.

**Why is the band wider than an interval?** Looking at 51 budgets gives 51 chances to be fooled. With no real differences, one-budget intervals found a "good" budget in 23% of simulations and the band in 2%.

**What went wrong during the build?** The band covered 71% when only 5% were treated. At tiny budgets about four picked people had been treated, often with no responder, so the standard error was almost zero. I withheld intervals below 10 responders per group and kept both results.

**How would you use this at work?** Randomise a small share of traffic permanently. Without that, a hidden reason for treatment can produce a confident wrong answer, and this project shows one.

## Answer these without help

1. Derive why `T*Y/e - (1-T)*Y/(1-e)` averages to the treatment effect. Which assumption fails with a hidden confounder, and which with poor overlap?
2. The gain interval excludes zero but the interval against the response model does not. What do you recommend, and what data would you collect?
3. You see +8 visits per 1,000 at a 30% budget. Roughly how many evaluated people do you need to detect half of that with 80% power, and why is it not twice as many?

## Resume bullets

- Built a causal targeting lab with five uplift learners (S, T, X, R, doubly robust) and an off-policy evaluation with simultaneous confidence bands; validated 95% coverage in up to 2,000 simulations per case, and found and fixed a failure to 71% coverage under rare treatment.
- Showed on a public 42,693-customer randomised e-mail test that uplift targeting gained 8.2 visits per 1,000 over random at a 30% budget (95% interval 4.0 to 12.4), and reported that it could not be separated from a simple response model.
