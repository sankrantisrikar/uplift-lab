"""Copy numbers from results/*.json into the tables in the README and docs.

  python -m bench.report           rewrite the tables
  python -m bench.report --check   fail if a table no longer matches its result file
"""
import json
import re
import sys

from bench.common import RESULTS, ROOT
from uplift.data import SCENARIOS

DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "benchmarks.md", ROOT / "docs" / "interview.md"]
MODELS = {"S": "S", "T": "T", "X": "X", "R": "R", "DR": "DR", "response": "Response model"}
VERDICTS = ("better", "cannot tell", "worse", "not reliable")


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def per_1000(value: float, digits: int = 1) -> str:
    return f"{value * 1000:+.{digits}f}".replace("+0.0", "0.0").replace("-0.0", "0.0").replace("-", "−")


def with_error(pair: list, digits: int = 1) -> str:
    return f"{per_1000(pair[0], digits)} ± {pair[1] * 1000:.{digits}f}"


def percent(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f}%"


def table(heads: list[str], rows: list[list[str]]) -> str:
    lines = [heads, ["---"] + ["---:"] * (len(heads) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main_table() -> str:
    rows = []
    for name, item in read("benchmark")["scenarios"].items():
        dr, response = item["models"]["DR"], item["models"]["response"]
        rows.append([SCENARIOS[name].title, per_1000(item["best_possible_gain"]), with_error(dr["true_gain"]),
                     with_error(response["true_gain"]), *(percent(dr["verdicts"][word]) for word in VERDICTS)])
    return table(["Synthetic scenario", "Best possible", "DR-learner, true gain", "Response model, true gain",
                  "DR called better", "Cannot tell", "Worse", "Refused"], rows)


def gains_table() -> str:
    return table(["Scenario", *MODELS.values()], [
        [SCENARIOS[name].title, *(with_error(item["models"][m]["true_gain"]) for m in MODELS)]
        for name, item in read("benchmark")["scenarios"].items()])


def called_better_table() -> str:
    return table(["Scenario", *MODELS.values()], [
        [SCENARIOS[name].title, *(percent(item["models"][m]["better_if_overlap_ignored"]) for m in MODELS)]
        for name, item in read("benchmark")["scenarios"].items()])


def over_response_table() -> str:
    learners = [m for m in MODELS if m != "response"]
    return table(["Scenario", *learners], [
        [SCENARIOS[name].title, *(with_error(item["models"][m]["true_gain_over_response"]) for m in learners)]
        for name, item in read("benchmark")["scenarios"].items()])


def pehe_table() -> str:
    learners = [m for m in MODELS if m != "response"]
    return table(["Scenario", "Real spread of effects", *learners], [
        [SCENARIOS[name].title, f"{item['effect_spread'] * 1000:.0f}",
         *(f"{item['models'][m]['pehe'][0] * 1000:.0f}" for m in learners)]
        for name, item in read("benchmark")["scenarios"].items()])


def benchmark_coverage_table() -> str:
    return table(["Scenario", *MODELS.values()], [
        [SCENARIOS[name].title, *(percent(item["models"][m]["coverage"]) for m in MODELS)]
        for name, item in read("benchmark")["scenarios"].items()])


METHODS = {"ipw_raw": "IPW, not centred", "ipw": "IPW", "aipw": "Augmented IPW"}


def coverage_table() -> str:
    return table(["Scenario", "Estimator", "People", "Simulations", "Covered at 30%", "Band covers whole curve",
                  "Without the 10-responder rule", "Budgets reported", "Bias at 30%", "Half-width at 30%"], [
        [SCENARIOS[c["scenario"]].title, METHODS[c["method"]], f"{c['people']:,}", f"{c['simulations']:,}",
         f"{percent(c['covered_at_30'], 1)} ± {c['covered_at_30_error'] * 100:.1f}",
         percent(c["whole_curve_with_band"], 1) if c["budgets_with_enough"] > 0.01 else "all withheld",
         percent(c["whole_curve_with_band_without_responder_rule"], 1),
         percent(c["budgets_with_enough"]),
         per_1000(c["bias"]), f"{c['half_width'] * 1000:.1f}"] for c in read("coverage")["cases"]])


def peeking_table() -> str:
    case = next(c for c in read("coverage")["cases"] if c["scenario"] == "flat")
    return table(["Rule, when the true gain is zero at every budget", "Some budget looks better than random"], [
        ["Interval for one budget, after searching all of them", percent(case["any_budget_looks_better_pointwise"], 1)],
        ["Whole-curve band", percent(case["any_budget_looks_better_band"], 1)]])


def power_table() -> str:
    scenarios = read("power")["scenarios"]
    sizes = [point["people"] for point in scenarios["clear"]["points"]]
    rows = [[SCENARIOS[name].title, *(percent(point["better"]) for point in item["points"]),
             f"{item['evaluated_needed_for_best']:,}" if item["evaluated_needed_for_best"] else "none is enough"]
            for name, item in scenarios.items()]
    return table(["Scenario", *(f"{n:,}" for n in sizes), "Needed for a perfect ranking"], rows)


ARMS = {"womens": "Women's e-mail", "mens": "Men's e-mail"}


def hillstrom_table() -> str:
    main = next(c for c in read("hillstrom")["comparisons"] if c["main"])
    splits = read("hillstrom")["settings"]["splits"]
    return table(["Ranking", "Gain over random (95%)", f"Better, of {splits} splits", "Gain over response model (95%)",
                  f"Better, of {splits} splits"], [
        [MODELS[m], with_error([item["gain"], item["half"]]), str(item["splits_better_unclear_worse"][0]),
         *(["", ""] if m == "response" else
           [with_error(item["versus_response"]), str(item["splits_versus_response"][0])])]
        for m, item in main["models"].items()])


def hillstrom_all_table() -> str:
    rows = []
    for c in read("hillstrom")["comparisons"]:
        dr, response = c["models"]["DR"], c["models"]["response"]
        rows.append([f"{ARMS[c['arm']]}, {c['outcome']}" + (" (main)" if c["main"] else ""),
                     f"{c['treat_nobody'] * 1000:.1f}", f"{c['treat_everyone'] * 1000:.1f}",
                     with_error([dr["gain"], dr["half"]]), "/".join(map(str, dr["splits_better_unclear_worse"])),
                     with_error([response["gain"], response["half"]]), with_error(dr["versus_response"]),
                     "/".join(map(str, dr["splits_versus_response"]))])
    return table(["E-mail and outcome", "Treat nobody", "Treat everyone", "DR gain", "Better/unclear/worse",
                  "Response model gain", "DR over response", "Better/unclear/worse"], rows)


def placebo_table() -> str:
    counts = read("hillstrom")["placebo_100_shuffles_better_unclear_worse"]
    return table(["100 shuffles", *MODELS.values()], [
        [word, *(str(counts[m][k]) for m in MODELS)] for k, word in enumerate(("Better", "Cannot tell", "Worse"))])


def runs_table() -> str:
    rows = []
    for name in ("benchmark", "coverage", "power", "hillstrom"):
        about = read(name)["about"]
        before, after = about["load_average_before_and_after"]
        rows.append([f"`results/{name}.json`", about["date"][:16].replace("T", " "), f"`{about['commit']}`",
                     f"{about['seconds']} s", f"{before} → {after}"])
    return table(["File", "Date (UTC)", "Commit", "Time", "Load average"], rows)


TABLES = {"main": main_table, "gains": gains_table, "called-better": called_better_table,
          "over-response": over_response_table, "pehe": pehe_table, "benchmark-coverage": benchmark_coverage_table,
          "coverage": coverage_table, "peeking": peeking_table, "power": power_table, "hillstrom": hillstrom_table,
          "hillstrom-all": hillstrom_all_table, "placebo": placebo_table, "runs": runs_table}


def fill(text: str) -> str:
    def replace(match: re.Match) -> str:
        return f"<!-- table:{match[1]} -->\n{TABLES[match[1]]()}\n<!-- end -->"

    return re.sub(r"<!-- table:([a-z-]+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


def main() -> None:
    stale = []
    for path in DOCUMENTS:
        old = path.read_text()
        new = fill(old)
        if new != old:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(new)
    if "--check" in sys.argv and stale:
        raise SystemExit(f"Tables do not match results/ in: {', '.join(stale)}. Run: python -m bench.report")
    print("Tables updated." if stale else "Tables match the result files.")


if __name__ == "__main__":
    main()
