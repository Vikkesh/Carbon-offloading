"""Summaries of per-case results (docs/SCOPE.md 5.4, "Carbon saving", and section 7, "Main metric").

Per test set, setup (main or random), job type and method: the median and interquartile range of the saving
against HEFT, the share of cases within the allowance and the median makespan relative to HEFT's, each with and
without the safety net. Job types are also pooled ("all").
"""
import numpy as np
import pandas as pd

KEYS = ["test_set", "setting", "job_type", "method"]


def _quantile(q: float):
    def at(values: pd.Series) -> float:
        return float(values.quantile(q))
    at.__name__ = "q{:02.0f}".format(100 * q)
    return at


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.assign(setting=np.where(rows["setup"] < 0, "main", "random"),
                       makespan_ratio=rows["makespan_s"] / rows["heft_makespan_s"])
    pooled = rows.assign(job_type="all")
    stats = dict(cases=("saving", "size"), median_saving=("saving", "median"),
                 saving_q25=("saving", _quantile(0.25)), saving_q75=("saving", _quantile(0.75)),
                 within_allowance=("within_allowance", "mean"), median_makespan_ratio=("makespan_ratio", "median"),
                 median_saving_with_net=("saving_with_net", "median"),
                 within_allowance_with_net=("within_allowance_with_net", "mean"),
                 safety_net_used=("safety_net_used", "mean"))
    if "proven_optimal" in rows:
        stats["proven_optimal"] = ("proven_optimal", "mean")
    return pd.concat([rows, pooled]).groupby(KEYS, sort=True).agg(**stats).reset_index()
