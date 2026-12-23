# Uplift Lab

When you can treat only some customers, this shows whether picking them by estimated effect beats picking at random, and says so when the data cannot tell.

[![tests](https://github.com/sankrantisrikar/uplift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sankrantisrikar/uplift-lab/actions/workflows/ci.yml)

![The guided demo: a 30% budget beats random, a response model does worse than random, one dataset is refused, a hidden confounder fools the lab, and a real e-mail test](docs/media/demo.gif)

This is a real recording of the app running locally, with the experiments computed just before it ([video](docs/media/demo.mp4)). You can also [click through a recorded run](https://sankrantisrikar.github.io/uplift-lab/demo/). That page replays saved results; nothing is computed behind it, but the budget slider works.

```bash
git clone https://github.com/sankrantisrikar/uplift-lab.git
cd uplift-lab
make demo
```

Needs Python 3.13 (tested on macOS and in a 2-core Linux container). No API key and no account. The customers are synthetic.

## The problem

A discount, a call or an e-mail costs money, so only some customers get one. Many teams pick the people most likely to respond. Those people may have bought anyway. What matters is the **uplift**: how much the treatment changes what a person does.

Nobody can observe one person both treated and untreated, so uplift is always an estimate. Two questions follow. Does ranking by it beat picking at random? And is there enough data to know?

## How it works

```mermaid
flowchart LR
    a["Customers, treated or not"] --> b["Half for training"]
    a --> c["Half for evaluation"]
    b --> d["S, T, X, R, DR learners<br>and a response model"]
    d --> e["Rank the other half"]
    c --> e
    e --> f["Treat the top b%"]
    f --> g["Gain over a random b%,<br>with an interval"]
    g --> h["Better, worse, cannot tell,<br>or refused"]
```

- **Five learners, written here** on top of scikit-learn trees: [`uplift/learners.py`](uplift/learners.py). In the R and DR learners, a person's outcome and treatment are always predicted by models that never saw that person.
- **The evaluation** reweights people by their chance of treatment to estimate what a policy would have achieved: [`uplift/evaluate.py`](uplift/evaluate.py). Every estimate is an average of one value per person, so its interval is a standard error.
- **The one rule:** the comparison is always with treating the *same number* at random, never with treating nobody. Otherwise any treatment that works makes any ranking look good.

![The first step: the budget slider, the verdict, both curves with their intervals, and the share of each customer group treated](docs/media/lab.png)

## Results

**Synthetic data, where the truth is known.** Extra orders per 1,000 customers at a 30% budget, compared with random. 100 fresh samples of 8,000 per scenario; ± is a 95% interval over samples.

<!-- table:main -->
| Synthetic scenario | Best possible | DR-learner, true gain | Response model, true gain | DR called better | Cannot tell | Worse | Refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear differences | +25.2 | +15.1 ± 0.6 | +6.7 ± 0.5 | 75% | 25% | 0% | 0% |
| Same effect for all | 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2% | 97% | 1% | 0% |
| Weak differences | +3.1 | +0.1 ± 0.1 | +0.1 ± 0.0 | 3% | 96% | 1% | 0% |
| Response trap | +13.2 | +4.3 ± 0.4 | −14.2 ± 0.1 | 12% | 87% | 1% | 0% |
| Response works | +15.1 | +6.8 ± 0.4 | +14.5 ± 0.1 | 12% | 88% | 0% | 0% |
| Few treated | +25.2 | +5.6 ± 0.8 | +0.2 ± 0.3 | 8% | 92% | 0% | 0% |
| Measured confounder | +25.2 | +14.3 ± 0.8 | +8.8 ± 0.5 | 67% | 33% | 0% | 0% |
| Poor overlap | +25.2 | +10.9 ± 0.9 | +8.7 ± 0.4 | 0% | 0% | 0% | 100% |
| Hidden confounder | 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 97% | 3% | 0% | 0% |
<!-- end -->

**A real randomised test.** [Hillstrom e-mail data](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), women's e-mail against none, 42,693 customers. Extra site visits per 1,000 at a 30% budget. Medians over 30 random splits of the same people.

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

So when does targeting by uplift beat random?

- **When effects differ a lot and there is enough data.** With clear differences, 8,000 customers were enough in about three of four samples and 16,000 every time. Weak differences were never found, even with 64,000.
- **It does not always beat the simple shortcut.** When likely buyers also gain the most (`Response works`), the response model beats all five learners. When they gain the least (`Response trap`), it is worse than random.
- **On the real data, every learner beats random, but none is clearly better than the response model.** For purchases, spending and the men's e-mail, the data cannot tell the DR-learner from random.
- **The most elaborate learner did not win.** The S- and X-learners beat the DR-learner in most scenarios here, with one shared model setting.
- **A hidden confounder defeats everything.** The lab said "better" in 97% of samples where the true gain is zero.

Methods, all tables and raw files: [docs/benchmarks.md](docs/benchmarks.md).

## What was tested

88 automated tests, including these attempts to break it:

| Attempt | Result |
|---|---|
| Shuffle who was treated | No uplift found. On real data, 2 of 100 shuffles called the DR-learner better |
| Let a model predict a row it was trained on | Caught: tests track row numbers through the real learners |
| Give every customer the same score | Gain is exactly zero, because ties share the budget |
| Search all budgets for a good one when nothing is there | One-budget intervals are fooled 23% of the time. The whole-curve band: 2% |
| Treat only 5% of people | **The first version of the band failed: 71 to 78% coverage, not 95%.** Fixed by withholding it below 10 responders per group, then 97% |
| Give some people almost no chance of treatment | Refused, whatever the interval says |
| Plant 13 bugs one at a time ([script](scripts/mutation_check.py)) | All 13 caught. The first attempt missed one, so a test was added |

## Design trade-offs

| Choice | Gains | Costs |
|---|---|---|
| Half the data only evaluates | Honest gains and simple intervals | Learners see half as many people |
| Verdict uses the whole-curve band | You may move the slider freely | Wider than needed for one budget fixed in advance |
| Refuse when over 5% of people lack overlap | No verdict built on a few extreme weights | Cautious: in our one such scenario the intervals still worked |
| One fixed tree setting for all models | Compares methods, not tuning effort | No model is at its best |
| Hillstrom, not Criteo | Readable columns, so groups can be explained | 64,000 people, not 14 million, and a 2008 shop |

## Limitations

- **Without randomisation, the lab trusts that every reason for treatment is in the data.** It cannot check this, and is confidently wrong when it fails.
- The scenarios are invented by us. They show what can happen, not how often it does.
- The ranking of learners holds for these scenarios and one model setting. Nothing was tuned.
- The Hillstrom splits reuse the same people. "30 of 30" shows stability, not 30 separate tests.
- Scores are not reliable for one person. Their typical error is often as large as the real differences between people.
- Group effects have one interval each, with no correction for reading many groups. Expect some to miss.
- No treatment costs, no revenue, two arms only. If treatment is free and helps everyone, treat everyone.

## Commands

| Command | What it runs |
|---|---|
| `make demo` | The app, on a free local port |
| `make test` | All tests. Browser tests are skipped if no browser is installed, and one test needs `make data` |
| `make lint` | Style, and that every table matches its result file |
| `make data` | Downloads the Hillstrom file (4 MB) into `data/`, which Git ignores |
| `make bench` | Every benchmark, about 25 minutes, then refreshes the tables |
| `make mutants` | Plants 13 bugs and checks that the tests notice |
| `make record` | Re-creates the screenshot, video and replay |

`uplift/` is the library, server and page. `bench/` writes `results/`. Design history is in [docs/decisions.md](docs/decisions.md), interview notes in [docs/interview.md](docs/interview.md).

## Credits and license

Built by Srikar Sankranti with substantial help from Claude, Anthropic's AI model, which wrote much of the code, tests and documentation under my direction.

The e-mail test was published by Kevin Hillstrom, MineThatData. Its page states no licence, so no rows are included here, only aggregates we computed. The learners follow Künzel et al. 2019 (S, T, X), Nie and Wager 2021 (R) and Kennedy 2023 (DR). The code is under the [MIT License](LICENSE).
