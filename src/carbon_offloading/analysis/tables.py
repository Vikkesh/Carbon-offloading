"""The paper's tables, read from the result files only (docs/SCOPE.md section 18, "Figures and tables").

Savings are in points of HEFT's carbon (percent), as are shares of cases. A GiPH model's seeds are pooled into one
row as the mean of their seeds, with their lowest and highest median saving (SCOPE.md section 7); the appendix gives
each seed. The claims' numbers follow SCOPE.md 5.4 and section 8: C1's [Z] is the difference between two medians,
and C3's verdict asks whether all three GiPH seeds are more than a point away from the rule in the same direction.
"""
import json
from pathlib import Path
from typing import Dict, Sequence, Set

import pandas as pd

from ..methods.stored import GIPH_METHODS

KEYS = ["test_set", "position", "job_type", "setup"]
HEADLINE = ("daggen", "alibaba")
RULE = "slack-greedy-whole-job"  # the rule C1 and C3 name (SCOPE.md section 18, 2026-11-14)
RULES = ("whole-job", "slack-greedy", RULE, "carbon-greedy")
MARGIN = 1.0  # points: C3's line for a negligible difference (SCOPE.md 5.4, "C3's verdict")
SAVINGS = ("median_saving", "saving_q25", "saving_q75")


def model_of(method: str) -> str:
    """A GiPH seed's model (giph, giph-carbon-blind or giph-original); any other method is its own."""
    return method.rsplit("-seed", 1)[0] if method in GIPH_METHODS else method


def headline(summary: pd.DataFrame, setting: str) -> pd.DataFrame:
    """The daggen and Alibaba rows of a run's summary for one setting, all job types pooled."""
    return summary[(summary["job_type"] == "all") & (summary["setting"] == setting)
                   & summary["test_set"].isin(HEADLINE)]


def by_model(summary: pd.DataFrame, columns: Sequence[str], spread: str = "median_saving") -> pd.DataFrame:
    """Per test set and method, with GiPH's seeds pooled into their model: the mean of each column over the seeds,
    the number of seeds, and the lowest and highest value of `spread`."""
    rows = summary.assign(model=summary["method"].map(model_of))
    return (rows.groupby(["test_set", "model"], sort=False)
            .agg(**{column: (column, "mean") for column in columns}, seeds=("method", "size"),
                 lowest=(spread, "min"), highest=(spread, "max"))
            .reset_index())


def percent(table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return table.assign(**{column: 100 * table[column] for column in columns})


def main_comparison(summaries: Dict[str, pd.DataFrame], settings: Dict[str, str]) -> pd.DataFrame:
    """Table 1: per experiment and test set, each method's median saving with its interquartile range, share within
    the allowance, median makespan ratio against HEFT and median planning time."""
    columns = list(SAVINGS) + ["within_allowance", "median_makespan_ratio", "median_seconds"]
    parts = [by_model(headline(summary, settings[name]), columns).assign(experiment=name)
             for name, summary in summaries.items()]
    table = pd.concat(parts, ignore_index=True)
    return percent(table, list(SAVINGS) + ["within_allowance", "lowest", "highest"])[
        ["experiment", "test_set", "model", "seeds"] + columns + ["lowest", "highest"]]


def paired(cases: pd.DataFrame, methods: Sequence[str]) -> pd.DataFrame:
    """Each case's saving under each of `methods`, one column per method."""
    return cases[cases["method"].isin(methods)].pivot(index=KEYS, columns="method", values="saving")


def c1(summary: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """C1 per test set: [X] and [X'], the whole-job rule's median, [Z] with the shares of cases in which the rule
    saves more than the whole-job rule and in which they tie, and [W] for both slack-greedys."""
    rows = headline(summary, "main").set_index(["test_set", "method"])
    out = []
    for test_set in HEADLINE:
        rule, single, whole = (rows.loc[(test_set, method)] for method in (RULE, "slack-greedy", "whole-job"))
        both = paired(cases[cases["test_set"] == test_set], [RULE, "whole-job"])
        out.append(dict(test_set=test_set, x=100 * rule["median_saving"], x_prime=100 * single["median_saving"],
                        whole_job=100 * whole["median_saving"],
                        z=100 * (rule["median_saving"] - whole["median_saving"]),
                        improved=100 * (both[RULE] > both["whole-job"]).mean(),
                        tied=100 * (both[RULE] == both["whole-job"]).mean(),
                        w=100 * rule["off_critical_share"], w_prime=100 * single["off_critical_share"]))
    return pd.DataFrame(out)


def critical_path(summary: pd.DataFrame) -> pd.DataFrame:
    """C1's [W] per test set and method, each GiPH seed on its own row: the mean saving, the parts of it from steps on
    and off HEFT's critical path, and the share off it (percent; SCOPE.md 5.4, "Saving split by step")."""
    rows = headline(summary, "main")
    return pd.DataFrame(dict(test_set=rows["test_set"], method=rows["method"], mean_saving=100 * rows["mean_saving"],
                             on=100 * (rows["mean_saving"] - rows["mean_saving_off_critical"]),
                             off=100 * rows["mean_saving_off_critical"], off_share=100 * rows["off_critical_share"])
                        ).reset_index(drop=True)


def c2(summaries: Dict[float, pd.DataFrame]) -> pd.DataFrame:
    """C2 per test set and slack-greedy: the median saving at each network-energy value (kWh/GB), and the largest
    change between them, in points."""
    out = []
    for test_set in HEADLINE:
        for method in (RULE, "slack-greedy"):
            values = {e_net: 100 * headline(summary, "main").set_index(["test_set", "method"])
                      .loc[(test_set, method), "median_saving"] for e_net, summary in sorted(summaries.items())}
            out.append(dict(test_set=test_set, method=method,
                            **{"saving_at_{:g}".format(e_net): value for e_net, value in values.items()},
                            change=max(values.values()) - min(values.values())))
    return pd.DataFrame(out)


def c3_share(share: pd.DataFrame) -> pd.DataFrame:
    """C3 per small-job set: each method's share of the optimum (percent) and its median gap to the optimum
    (points), GiPH's seeds pooled as in Table 1."""
    table = by_model(share[share["job_type"] == "all"], ["share_of_optimum", "median_gap"], spread="share_of_optimum")
    return percent(table, ["share_of_optimum", "median_gap", "lowest", "highest"])


def verdict(differences: Sequence[float]) -> str:
    """C3's word (SCOPE.md 5.4): beats or trails only if every seed is more than MARGIN points away the same way."""
    if all(difference > MARGIN for difference in differences):
        return "beats"
    if all(difference < -MARGIN for difference in differences):
        return "trails"
    return "matches"


def c3_verdict(summaries: Dict[str, pd.DataFrame], settings: Dict[str, str]) -> pd.DataFrame:
    """C3's four comparisons: each GiPH-carbon seed's median saving minus the rule's, in points, their mean and the
    word."""
    seeds = [name for name in GIPH_METHODS if model_of(name) == "giph"]
    out = []
    for name, summary in summaries.items():
        rows = headline(summary, settings[name]).set_index(["test_set", "method"])["median_saving"]
        for test_set in HEADLINE:
            differences = [100 * (rows[(test_set, seed)] - rows[(test_set, RULE)]) for seed in seeds]
            out.append(dict(experiment=name, test_set=test_set,
                            **{seed: difference for seed, difference in zip(seeds, differences)},
                            mean=sum(differences) / len(differences), verdict=verdict(differences)))
    return pd.DataFrame(out)


def new_shapes(cases: Dict[str, pd.DataFrame], requests: Set[str]) -> pd.DataFrame:
    """On the Alibaba test jobs whose shape is new: each method's median saving per experiment, GiPH's seeds pooled
    as in Table 1."""
    parts = []
    for name, rows in cases.items():
        rows = rows[(rows["test_set"] == "alibaba") & rows["source"].isin(requests)]
        medians = rows.groupby(["test_set", "method"], sort=False).agg(
            median_saving=("saving", "median"), cases=("saving", "size")).reset_index()
        parts.append(by_model(medians, ["median_saving", "cases"]).assign(experiment=name))
    table = pd.concat(parts, ignore_index=True)
    return percent(table.astype({"cases": int}), ["median_saving", "lowest", "highest"])


def optimum_record(cases: pd.DataFrame) -> pd.DataFrame:
    """The exact optimum's record per small-job set: the share of cases proven optimal and within the allowance under
    the simulator's timing (percent), and its median and longest solve time in seconds."""
    return (cases[cases["method"] == "exact-optimum"].groupby("test_set")
            .agg(cases=("saving", "size"), proven_optimal=("proven_optimal", "mean"),
                 within_allowance=("within_allowance", "mean"), median_seconds=("seconds", "median"),
                 longest_seconds=("seconds", "max"))
            .pipe(percent, ["proven_optimal", "within_allowance"]).reset_index())


def c4(rule: pd.DataFrame) -> pd.DataFrame:
    """C4 per small-job set and job type: R and the savings it compares (percent), with the steps the optimum moved
    and how many pass each test."""
    return percent(rule, ["mean_optimum_saving", "mean_rule_saving", "rule_share"])


def robustness(summaries: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Table 3: the simple rules' median savings under each condition (E2, E5's capacities, E6a's setups)."""
    parts = [headline(summary, "main")[lambda rows: rows["method"].isin(RULES)]
             [["test_set", "method", "median_saving"]].assign(condition=name)
             for name, summary in summaries.items()]
    return percent(pd.concat(parts, ignore_index=True), ["median_saving"])[
        ["condition", "test_set", "method", "median_saving"]]


def seed_results(summaries: Dict[str, pd.DataFrame], settings: Dict[str, str]) -> pd.DataFrame:
    """Every GiPH seed's results per experiment and test set (appendix)."""
    columns = list(SAVINGS) + ["within_allowance", "median_makespan_ratio", "median_seconds"]
    parts = [headline(summary, settings[name])[lambda rows: rows["method"].isin(GIPH_METHODS)]
             [["test_set", "method"] + columns].assign(experiment=name) for name, summary in summaries.items()]
    return percent(pd.concat(parts, ignore_index=True), list(SAVINGS) + ["within_allowance"])[
        ["experiment", "test_set", "method"] + columns]


def gain_over_whole_job(cases: Dict[str, pd.DataFrame], methods: Sequence[str]) -> pd.DataFrame:
    """Per experiment, test set and method: the mean over cases of its saving minus the whole-job rule's, in points
    (the unit of GiPH's training checks); used to compare GiPH's versions (appendix)."""
    out = []
    for name, rows in cases.items():
        for test_set, group in rows.groupby("test_set", sort=False):
            savings = paired(group, list(methods) + ["whole-job"])
            for method in methods:
                if method in savings:
                    out.append(dict(experiment=name, test_set=test_set, method=method,
                                    mean_gain=100 * (savings[method] - savings["whole-job"]).mean()))
    return pd.DataFrame(out)


def training(folder: Path, version: str, cap: int) -> dict:
    """One GiPH training's history: its settings from the folder's name, its validation checks, the check it kept
    and how it ended (the run cap, five checks without a new best, invalid numbers, or stopped by the author)."""
    objective, rest = folder.name.split("-lr", 1)
    rate, rest = rest.split("-seed", 1)
    seed = rest.split("-", 1)[0]
    with open(folder / "log.jsonl") as lines:
        log = [json.loads(line) for line in lines]
    checks = [line for line in log if "mean_gain" in line]
    row = dict(version=version, objective=objective, learning_rate=float(rate), seed=int(seed),
               what_if_input=not folder.name.endswith("-without-carbon-change"), checks=len(checks),
               untrained_gain=checks[0]["mean_gain"] if checks else None)
    record = folder / "run.json"
    if not record.exists():  # stopped by the author: its log holds every run and check it made
        best = max(checks, key=lambda check: check["mean_gain"], default=None)
        return dict(row, kept_run=best["run"] if best else None, kept_gain=best["mean_gain"] if best else None,
                    runs=len(log) - len(checks), ended="stopped by the author")
    result = json.loads(record.read_text())
    kept = result["kept"]
    invalid = result.get("invalid_numbers")  # records made before the stop at invalid numbers (340cada) have none
    ended = ("invalid numbers at run {}".format(invalid["run"]) if invalid
             else "run cap" if kept["training_runs"] >= cap else "five checks without a new best")
    return dict(row, kept_run=kept["run"], kept_gain=kept["mean_gain"], runs=kept["training_runs"], ended=ended)


def training_history(versions: Dict[str, Path], cap: int) -> pd.DataFrame:
    """Every GiPH training of every version, its stopped and crashed runs included (appendix)."""
    return pd.DataFrame([training(folder, version, cap) for version, root in versions.items()
                         for folder in sorted(root.iterdir()) if (folder / "log.jsonl").exists()])


def learning_rates(choices: Dict[str, Path]) -> pd.DataFrame:
    """Each version's learning-rate choice: every rate's kept validation gain, and the rate chosen (appendix)."""
    out = []
    for version, path in choices.items():
        for objective, choice in json.loads(path.read_text()).items():
            for rate, gain in choice["kept_mean_gain_by_rate"].items():
                out.append(dict(version=version, objective=objective, learning_rate=float(rate), kept_gain=gain,
                                chosen=float(rate) == choice["learning_rate"]))
    return pd.DataFrame(out)


def e0(results: Dict) -> pd.DataFrame:
    """E0's check A: the share of step-hours in which moving one step alone pays, per job type and network energy,
    for all steps and for steps with arrows (percent; appendix)."""
    out = []
    for job_type, shares in results["check_a_share_of_step_hours_where_moving_pays"].items():
        for e_net, share in shares.items():
            out.append(dict(job_type=job_type, e_net=float(e_net), all_steps=100 * share,
                            steps_with_arrows=100 * results["check_a_steps_with_arrows_only"][job_type][e_net]))
    return pd.DataFrame(out)


def e0_cleanest(results: Dict) -> pd.DataFrame:
    """E0's check B: each server's share of training hours in which it is the cleanest (percent; appendix)."""
    shares = results["check_b"]["share_of_hours_cleanest"]
    return pd.DataFrame([dict(site=site, share=100 * share) for site, share in shares.items()]
                        ).sort_values("share", ascending=False)
