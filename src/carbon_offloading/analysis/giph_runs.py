"""GiPH's runs-per-job check (docs/SCOPE.md 6.2, change 7): what 1, 2, 5 and 10 runs per job give on the validation
slice, and whether more than the test procedure's 2 runs would add over half a point of median saving."""
from typing import Iterable

import pandas as pd

TEST_RUNS = 2  # the test procedure's runs per job (change 7)
LIMIT = 0.5  # points of median saving above which the author decides (change 7)


def summarise_runs(rows: pd.DataFrame) -> pd.DataFrame:
    """Per training and number of runs: the median carbon saving against HEFT and the mean gain over the starting
    plan, in points of HEFT's carbon, and the mean makespan gain over the starting plan, in points of HEFT's
    makespan."""
    rows = rows.assign(saving=100 * (1 - rows["carbon"] / rows["heft_carbon"]),
                       gain=100 * (rows["start_carbon"] - rows["carbon"]) / rows["heft_carbon"],
                       makespan_gain=100 * (rows["start_makespan"] - rows["makespan"]) / rows["heft_makespan"])
    return (rows.groupby(["training", "runs"])
            .agg(median_saving=("saving", "median"), mean_gain=("gain", "mean"),
                 mean_makespan_gain=("makespan_gain", "mean"))
            .reset_index())


def extra_runs(summary: pd.DataFrame, trainings: Iterable[str]) -> pd.Series:
    """For each number of runs, the points of median saving it adds over the test procedure's 2 runs, averaged
    over `trainings` (GiPH-carbon's seeds)."""
    median = summary[summary["training"].isin(list(trainings))].pivot(index="training", columns="runs",
                                                                       values="median_saving")
    return median.sub(median[TEST_RUNS], axis=0).mean()
