# Design decisions

Sections 1 to 9 were written before any code or result existed. Later changes are listed at the end, with the reason.

## 1. The question

When does targeting by estimated uplift beat treating the same number of people at random, and when can you not tell?

So the main quantity is the **gain over random at the same budget**:

    G(b) = E[(pi_b(X) - b) * tau(X)]

`tau(X)` is the treatment effect for a person like X, and `pi_b` treats the top fraction `b` by score. Random targeting has G = 0 at every budget. A policy is only useful if G is above zero by more than the noise.

## 2. Data

**Synthetic.** Six customer features and a yes/no outcome. Every scenario defines the outcome rate without treatment, the effect and the treatment probability as functions, so the truth is known.

| Scenario | Assignment | What it tests |
|---|---|---|
| `clear` | random, 50% | Strong differences in effect |
| `flat` | random, 50% | Everyone has the same effect: nothing to find |
| `weak` | random, 50% | Differences exist but are small |
| `trap` | random, 50% | People likely to respond anyway gain the least |
| `aligned` | random, 50% | People likely to respond gain the most, so a response model is enough |
| `imbalanced` | random, 5% | `clear` with few treated people |
| `confounded` | depends on X | `clear`, with a measured confounder |
| `poor_overlap` | depends strongly on X | Some people are almost always or never treated |
| `hidden` | depends on an unmeasured trait | Flat effect that looks varied. No method here can fix it |

**Public.** The candidates were checked at their source on 2026-12-24:

| Dataset | Licence at the source | Decision |
|---|---|---|
| [Hillstrom e-mail test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), 64,000 customers | None stated | **Used**, by download script. No rows are committed, only aggregates we computed |
| [Criteo uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift), 14 million rows | CC BY-NC-SA 4.0 (non-commercial) | Not used |

Hillstrom has readable columns, so segments can be explained. Criteo's features are anonymous and its licence is non-commercial.

**Fixed in advance for Hillstrom:** the main comparison is women's e-mail against no e-mail, outcome `visit`, DR-learner, budget 30%. The other arm and outcomes (`conversion`, `spend`) are secondary and are all reported.

## 3. Learners

S, T, X, R and DR learners, written here on top of scikit-learn. All use the same gradient-boosted trees with the same fixed settings, so the comparison is between methods and not between tuning efforts. No tuning on test data, and none per scenario.

R and DR use 5-fold cross-fitting: a person's nuisance predictions come from models that never saw that person. In the X-learner this already holds, because a treated person's missing outcome is predicted by a model trained only on untreated people. A causal forest is left out: it would add a dependency without changing the question.

Learners always estimate the treatment probability, except in randomised data, where it is known by design.

## 4. Baselines

Treat nobody, treat everyone, treat at random, and a response model that ranks people by predicted outcome and ignores uplift. The response model matters most, because it is what many teams use.

## 5. Evaluation

- Half the rows train, the other half evaluate.
- Policy value uses inverse propensity weighting (IPW). In randomised data the probability is known. The mean outcome is subtracted first: this leaves the target unchanged and cuts the noise.
- In observational data the main estimator is augmented IPW, with outcome and propensity models cross-fitted inside the evaluation half. Plain IPW is reported beside it.
- **Ties are shared.** If the budget cuts through people with equal scores, each gets the same fractional chance. A constant score is then exactly random targeting, not a lucky ordering.
- Qini coefficient (classic formula, randomised data only) and area over random (with an interval).
- PEHE only on synthetic data, since it needs the true effect.

## 6. Two kinds of interval

- **Pointwise:** right for one budget chosen in advance. Used in the benchmark at 30%.
- **Whole-curve band** (multiplier bootstrap): right when someone moves a slider until the curve looks good. The app's verdict uses this one.

Both are checked by simulation against known truth.

## 7. Verdicts

`better than random` if the interval is above zero, `worse than random` if below, otherwise `cannot tell`. With estimated propensities, if more than 5% of people have an estimate outside 0.05 to 0.95, the verdict is `not reliable: poor overlap`, whatever the interval says.

Hidden confounding cannot be detected from the data, so the app cannot refuse it. It is shown as a failure.

## 8. Stack

Python, NumPy and scikit-learn. The server is the standard library's, and the page is plain HTML, CSS and JavaScript. The browser only draws; every number comes from Python.

## 9. Out of scope

Treatment costs, more than two arms, revenue claims, tuning, online learning, causal forests, sensitivity analysis for hidden confounding.

## Changes after results were seen

- **2026-12-24, before the first benchmark:** a single trial run (seed 1) showed that the first version of `hidden` was too mild to mislead anyone. The unrecorded trait now moves the treatment probability on mobile between 10% and 90%, not 25% and 75%. The scenario exists to show the failure, so this changes the example and not a finding. No other scenario or setting was changed.

- **2026-12-24, after the first coverage check:** the whole-curve band failed when only 5% of people were treated. It covered the true curve in 78% of simulations with 1,000 people and 71% with 4,000, not 95%. At a 2% budget only about four picked people are treated. If none of them responded, the estimate is wrong and its standard error is almost zero. New rule: no interval and no positive or negative verdict unless at least 10 people responded in each arm, both among those picked and among those left out. Ten is the usual rule of thumb for a normal interval on a rate; it was not tuned. `results/coverage.json` keeps both versions. The first benchmark run (before this rule) was replaced by a full rerun.
- **2026-12-24, guided demo:** step 3 (`trap`) uses 32,000 customers. With 8,000 the verdict for the same seed was "cannot tell". The seed was not changed to get a better story; the step says so.

- **2026-12-24, what the results changed in our reading, not in the code:** the DR-learner stays the default in the app and the main comparison on Hillstrom because it was named in advance, although S and X scored higher on most synthetic scenarios. The overlap refusal also stays, although coverage held in `poor_overlap`: one scenario does not show that extreme weights are safe.
