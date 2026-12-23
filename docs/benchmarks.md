# Benchmarks

`make bench` reruns everything here in about 25 minutes. Tables are generated from `results/*.json` by `python -m bench.report`, and CI fails if they differ.

Gains are **extra outcomes per 1,000 people**, compared with treating the same number at random. The budget is 30% unless stated, fixed before any result was seen. `±` is a 95% interval.

## Where and when

<!-- table:runs -->
| File | Date (UTC) | Commit | Time | Load average |
| --- | ---: | ---: | ---: | ---: |
| `results/benchmark.json` | 2026-12-23 19:41 | `a570cbb` | 238 s | 3.6 → 7.4 |
| `results/coverage.json` | 2026-12-23 19:52 | `2fd2284` | 318 s | 5.1 → 8.2 |
| `results/power.json` | 2026-12-23 19:59 | `2fd2284` | 378 s | 5.3 → 7.5 |
| `results/hillstrom.json` | 2026-12-23 20:07 | `2fd2284` | 476 s | 7.2 → 6.2 |
<!-- end -->

Apple M4, 10 cores, 16 GB, Python 3.13.5, NumPy 2.5.5, scikit-learn 1.10.0, three single-threaded workers. Other projects were using the same machine, as the load averages show. That affects the times above and nothing else, because every result is seeded. The first benchmark was run twice, before and after the responder rule: all gains, intervals and errors were identical, and only `Few treated` verdicts changed, as intended.

## 1. Every ranking on every synthetic scenario

100 fresh samples of 8,000 synthetic people per scenario: 4,000 to train, 4,000 to evaluate. The true gain comes from a separate population of 50,000 where every effect is known. `±` is over the 100 samples.

**True gain over random**

<!-- table:gains -->
| Scenario | S | T | X | R | DR | Response model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | +19.4 ± 0.8 | +15.0 ± 0.6 | +17.7 ± 0.6 | +15.2 ± 0.6 | +15.1 ± 0.6 | +6.7 ± 0.5 |
| Same effect for all | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Weak differences | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.2 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.0 |
| Response trap | +10.6 ± 0.4 | +5.0 ± 0.4 | +6.1 ± 0.4 | +4.2 ± 0.4 | +4.3 ± 0.4 | −14.2 ± 0.1 |
| Response works | +11.8 ± 0.5 | +7.5 ± 0.3 | +8.5 ± 0.4 | +6.7 ± 0.4 | +6.8 ± 0.4 | +14.5 ± 0.1 |
| Few treated | +6.2 ± 1.4 | +8.0 ± 1.0 | +8.7 ± 1.1 | +4.9 ± 0.7 | +5.6 ± 0.8 | +0.2 ± 0.3 |
| Measured confounder | +18.3 ± 0.9 | +14.9 ± 0.6 | +16.7 ± 0.7 | +14.4 ± 0.7 | +14.3 ± 0.8 | +8.8 ± 0.5 |
| Poor overlap | +11.9 ± 1.0 | +13.1 ± 0.6 | +14.4 ± 0.8 | +10.2 ± 0.8 | +10.9 ± 0.9 | +8.7 ± 0.4 |
| Hidden confounder | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
<!-- end -->

**True gain over the response model**, paired by sample

<!-- table:over-response -->
| Scenario | S | T | X | R | DR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear differences | +12.6 ± 0.8 | +8.3 ± 0.6 | +11.0 ± 0.7 | +8.5 ± 0.7 | +8.4 ± 0.7 |
| Same effect for all | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Weak differences | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.1 |
| Response trap | +24.9 ± 0.4 | +19.2 ± 0.4 | +20.3 ± 0.4 | +18.4 ± 0.4 | +18.5 ± 0.4 |
| Response works | −2.7 ± 0.5 | −6.9 ± 0.4 | −6.0 ± 0.4 | −7.8 ± 0.4 | −7.7 ± 0.4 |
| Few treated | +6.0 ± 1.4 | +7.8 ± 1.0 | +8.5 ± 1.1 | +4.7 ± 0.7 | +5.4 ± 0.8 |
| Measured confounder | +9.4 ± 0.9 | +6.1 ± 0.6 | +7.9 ± 0.8 | +5.6 ± 0.8 | +5.5 ± 0.9 |
| Poor overlap | +3.3 ± 0.9 | +4.4 ± 0.6 | +5.7 ± 0.9 | +1.6 ± 0.9 | +2.3 ± 0.9 |
| Hidden confounder | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
<!-- end -->

**How often the evaluation says "better than random"**, before the overlap refusal. For `Same effect for all` and `Hidden confounder` every such answer is wrong.

<!-- table:called-better -->
| Scenario | S | T | X | R | DR | Response model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | 87% | 69% | 92% | 78% | 75% | 18% |
| Same effect for all | 4% | 4% | 4% | 3% | 2% | 2% |
| Weak differences | 2% | 3% | 4% | 4% | 3% | 3% |
| Response trap | 41% | 9% | 14% | 13% | 12% | 0% |
| Response works | 38% | 12% | 20% | 17% | 12% | 45% |
| Few treated | 7% | 6% | 9% | 5% | 8% | 0% |
| Measured confounder | 79% | 71% | 78% | 68% | 67% | 27% |
| Poor overlap | 32% | 35% | 42% | 26% | 31% | 19% |
| Hidden confounder | 98% | 97% | 98% | 98% | 97% | 4% |
<!-- end -->

**PEHE**, the typical error of one person's estimated effect, per 1,000. It needs the true effect, so it exists only for synthetic data.

<!-- table:pehe -->
| Scenario | Real spread of effects | S | T | X | R | DR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | 61 | 45 | 74 | 57 | 78 | 78 |
| Same effect for all | 0 | 30 | 73 | 54 | 75 | 75 |
| Weak differences | 8 | 27 | 72 | 53 | 74 | 74 |
| Response trap | 40 | 31 | 84 | 62 | 86 | 85 |
| Response works | 40 | 34 | 79 | 59 | 81 | 81 |
| Few treated | 61 | 67 | 114 | 106 | 195 | 186 |
| Measured confounder | 61 | 46 | 76 | 60 | 81 | 85 |
| Poor overlap | 61 | 58 | 86 | 70 | 119 | 128 |
| Hidden confounder | 0 | 123 | 157 | 145 | 159 | 160 |
<!-- end -->

- PEHE is as large as the real spread of effects or larger, in most cells. The rankings still find good groups, because errors partly cancel within a group. Do not read these scores as one person's effect.
- The DR-learner is not the winner. The simpler S- and X-learners have higher true gains in most scenarios here. All learners share one fixed tree setting, so this ranks them on these scenarios and settings, not in general.

**Share of 95% intervals that contain the true gain** (100 samples, so ±4 points is normal)

<!-- table:benchmark-coverage -->
| Scenario | S | T | X | R | DR | Response model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | 96% | 96% | 97% | 97% | 99% | 96% |
| Same effect for all | 94% | 92% | 92% | 95% | 97% | 94% |
| Weak differences | 94% | 94% | 93% | 90% | 95% | 95% |
| Response trap | 94% | 91% | 95% | 97% | 97% | 99% |
| Response works | 95% | 96% | 96% | 94% | 96% | 97% |
| Few treated | 97% | 95% | 97% | 93% | 97% | 94% |
| Measured confounder | 94% | 98% | 96% | 94% | 93% | 93% |
| Poor overlap | 95% | 97% | 96% | 93% | 97% | 94% |
| Hidden confounder | 2% | 3% | 2% | 2% | 3% | 95% |
<!-- end -->

## 2. Do the intervals work?

One DR-learner policy per scenario, judged on many fresh samples. The true gain comes from 400,000 people.

<!-- table:coverage -->
| Scenario | Estimator | People | Simulations | Covered at 30% | Band covers whole curve | Without the 10-responder rule | Budgets reported | Bias at 30% | Half-width at 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | IPW, not centred | 4,000 | 2,000 | 95.0% ± 1.0 | 95.0% | 94.8% | 97% | +0.3 | 13.0 |
| Clear differences | IPW | 1,000 | 2,000 | 95.3% ± 0.9 | 94.9% | 94.8% | 79% | +0.4 | 23.2 |
| Clear differences | IPW | 4,000 | 2,000 | 95.2% ± 0.9 | 95.7% | 95.3% | 97% | +0.3 | 11.6 |
| Same effect for all | IPW | 4,000 | 2,000 | 96.0% ± 0.9 | 95.4% | 95.3% | 96% | +0.3 | 11.5 |
| Few treated | IPW | 1,000 | 2,000 | 93.3% ± 1.1 | all withheld | 77.7% | 0% | −0.8 | 53.4 |
| Few treated | IPW | 4,000 | 2,000 | 95.2% ± 0.9 | 97.0% | 71.0% | 60% | −0.3 | 27.0 |
| Measured confounder | IPW | 4,000 | 500 | 95.6% ± 1.8 | 96.0% | 95.6% | 95% | −0.1 | 12.5 |
| Measured confounder | Augmented IPW | 4,000 | 500 | 95.0% ± 1.9 | 95.4% | 95.2% | 95% | −0.2 | 12.5 |
| Poor overlap | IPW | 4,000 | 500 | 94.2% ± 2.0 | 95.2% | 95.6% | 95% | +1.7 | 18.7 |
| Poor overlap | Augmented IPW | 4,000 | 500 | 94.2% ± 2.0 | 95.8% | 95.4% | 95% | +0.7 | 18.8 |
| Hidden confounder | Augmented IPW | 4,000 | 500 | 3.2% ± 1.5 | 1.6% | 1.4% | 98% | +25.6 | 13.4 |
<!-- end -->

- With 5% treated, the first version of the band covered the whole curve far less than 95% of the time. The cause was small budgets where almost no picked person had been treated. The band is now withheld unless 10 people responded in every cell, which costs budgets: see the "Budgets reported" column.
- With 1,000 people and 5% treated, every band is withheld. About 50 treated people are too few to judge a ranking.
- `Poor overlap` kept its coverage here. The refusal is a cautious rule, not a detected error: in this scenario it withholds intervals that would have been right.
- `Hidden confounder` fails completely, and nothing in the data shows it.

**Searching for a good budget.** Effect the same for everyone, 2,000 simulations, 4,000 people:

<!-- table:peeking -->
| Rule, when the true gain is zero at every budget | Some budget looks better than random |
| --- | ---: |
| Interval for one budget, after searching all of them | 23.4% |
| Whole-curve band | 2.2% |
<!-- end -->

## 3. How many people do you need?

Share of 100 samples where the DR-learner is called better than random. Half the people train, half evaluate. The last column is the number of **evaluated** people needed for 80% power if the ranking were perfect, from `((1.96 + 0.84) × spread / gain)²`.

<!-- table:power -->
| Scenario | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | 32,000 | 64,000 | Needed for a perfect ranking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | 4% | 17% | 19% | 71% | 100% | 100% | 100% | 1,803 |
| Response trap | 5% | 2% | 7% | 9% | 28% | 71% | 100% | 7,171 |
| Weak differences | 3% | 4% | 3% | 3% | 2% | 5% | 5% | 105,428 |
| Same effect for all | 1% | 1% | 0% | 1% | 3% | 1% | 2% | none is enough |
<!-- end -->

- `Clear differences`: 8,000 people were enough in 71 of 100 samples, and 16,000 every time.
- `Response trap` needs about four times as many. `Weak differences` was never found, even with 64,000 people. A perfect ranking would need over 100,000 evaluated people.
- The learned ranking is worse than a perfect one, so the last column is a lower limit for planning.

## 4. Hillstrom e-mail test (public, randomised)

64,000 customers in 2008, one third each: women's e-mail, men's e-mail, none. Source: [MineThatData](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html). No licence is stated there, so this repository holds a download script and aggregates, never rows. The file is checked against a SHA-256.

30 random half splits. Tables show the **median** estimate and median 95% interval. The splits reuse the same people, so they show how much a split matters, and are not 30 independent tests.

**Main comparison, chosen in advance:** women's e-mail, `visit`, 30% budget.

<!-- table:hillstrom -->
| Ranking | Gain over random (95%) | Better, of 30 splits | Gain over response model (95%) | Better, of 30 splits |
| --- | ---: | ---: | ---: | ---: |
| S | +7.6 ± 4.2 | 28 | +3.8 ± 5.8 | 6 |
| T | +8.0 ± 4.2 | 30 | +3.6 ± 5.7 | 5 |
| X | +8.6 ± 4.2 | 29 | +4.4 ± 5.9 | 11 |
| R | +8.7 ± 4.2 | 27 | +4.7 ± 5.9 | 10 |
| DR | +8.2 ± 4.2 | 30 | +4.2 ± 5.8 | 9 |
| Response model | +3.7 ± 4.6 | 8 |  |  |
<!-- end -->

**All six comparisons.** The five that are not marked are secondary, with no correction for looking at six. For `spend`, units are dollars per 1,000 people.

<!-- table:hillstrom-all -->
| E-mail and outcome | Treat nobody | Treat everyone | DR gain | Better/unclear/worse | Response model gain | DR over response | Better/unclear/worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Women's e-mail, visit (main) | 106.3 | 150.9 | +8.2 ± 4.2 | 30/0/0 | +3.7 ± 4.6 | +4.2 ± 5.8 | 9/21/0 |
| Women's e-mail, conversion | 5.7 | 8.7 | +0.6 ± 1.1 | 2/28/0 | +0.1 ± 1.1 | +0.5 ± 1.4 | 1/29/0 |
| Women's e-mail, spend | 678.4 | 1087.5 | +59.0 ± 176.8 | 2/28/0 | +20.1 ± 183.8 | +54.4 ± 217.2 | 2/28/0 |
| Men's e-mail, visit | 106.7 | 182.3 | +1.9 ± 4.6 | 1/29/0 | +4.7 ± 4.8 | −2.6 ± 5.4 | 0/28/2 |
| Men's e-mail, conversion | 5.5 | 12.7 | 0.0 ± 1.2 | 0/30/0 | +0.6 ± 1.3 | −0.5 ± 1.6 | 0/28/2 |
| Men's e-mail, spend | 628.2 | 1386.9 | −19.2 ± 180.4 | 0/29/1 | 0.0 ± 204.6 | −64.2 ± 231.8 | 0/28/2 |
<!-- end -->

- At 30%, the DR-learner beats random in all 30 splits for the main comparison.
- No learner is clearly better than the response model. The DR-learner's median interval includes zero, and only 9 of 30 splits favour it.
- Nothing else is distinguishable from random: buying is too rare, spending too noisy, and the men's e-mail worked about equally well for everyone the model could describe.
- Treating everyone gives the most visits in both tests. Targeting only matters if the budget is limited or an e-mail has a cost.

**Placebo.** The same analysis with treatment labels shuffled, so any gain is luck. About 2 or 3 in 100 should land on each side, and the counts below are close to that.

<!-- table:placebo -->
| 100 shuffles | S | T | X | R | DR | Response model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Better | 3 | 4 | 4 | 1 | 2 | 1 |
| Cannot tell | 96 | 93 | 94 | 94 | 95 | 96 |
| Worse | 1 | 3 | 2 | 5 | 3 | 3 |
<!-- end -->
