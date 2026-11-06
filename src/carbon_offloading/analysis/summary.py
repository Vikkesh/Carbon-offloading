"""Summaries of per-case results (docs/SCOPE.md 5.4, "Carbon saving", and section 7, "Main metric").

Per test set, setup (main or random), job type and method: the median and interquartile range of the saving
against HEFT; the shares of cases that beat HEFT, match it and do worse; the share within the allowance, the
median makespan relative to HEFT's and the median seconds the method took to plan. Job types are also pooled
("all"). The share of the saving that comes from steps off HEFT's critical path (C1's W) is the mean
off-critical saving over the mean saving, as medians don't add up (SCOPE.md 5.4, "Saving split by step").
"""
import numpy as np
import pandas as pd

KEYS = ["test_set", "setting", "job_type", "method"]
SAME = 1e-9  # savings this close to zero count as matching HEFT


def _quantile(q: float):
    def at(values: pd.Series) -> float:
        return float(values.quantile(q))
    at.__name__ = "q{:02.0f}".format(100 * q)
    return at


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.assign(setting=np.where(rows["setup"] < 0, "main", "random"),
                       makespan_ratio=rows["makespan_s"] / rows["heft_makespan_s"],
                       beat_heft=rows["saving"] > SAME, same_as_heft=rows["saving"].abs() <= SAME,
                       worse_than_heft=rows["saving"] < -SAME)
    pooled = rows.assign(job_type="all")
    stats = dict(cases=("saving", "size"), median_saving=("saving", "median"),
                 saving_q25=("saving", _quantile(0.25)), saving_q75=("saving", _quantile(0.75)),
                 beat_heft=("beat_heft", "mean"), same_as_heft=("same_as_heft", "mean"),
                 worse_than_heft=("worse_than_heft", "mean"),
                 within_allowance=("within_allowance", "mean"), median_makespan_ratio=("makespan_ratio", "median"),
                 median_seconds=("seconds", "median"), mean_saving=("saving", "mean"),
                 mean_saving_off_critical=("saving_off_critical", "mean"))
    if "proven_optimal" in rows:
        stats["proven_optimal"] = ("proven_optimal", "mean")
    out = pd.concat([rows, pooled]).groupby(KEYS, sort=True).agg(**stats).reset_index()
    out["off_critical_share"] = out["mean_saving_off_critical"] / out["mean_saving"].where(out["mean_saving"] != 0)
    return out
