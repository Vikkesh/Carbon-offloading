"""C3: how much of the best possible saving each method captures (docs/SCOPE.md 5.4, "Share of the optimum").

On the exact optimum's small-job set, a method's share of the optimum is its mean saving divided by the optimum's,
with savings as fractions of each case's HEFT carbon, so every case counts equally and a case where nothing could
be saved adds nothing to either. The median per-case gap between the two, in points, is reported alongside. The
share is meaningful for methods that keep the allowance; methods that ignore it can exceed 100%.
"""
from typing import Dict, Tuple

import pandas as pd

KEYS = ["test_set", "position", "job_type", "setup"]
CONDITION = ("alpha", "e_net", "edge_cores", "removed_zones", "setup_size")  # what two compared runs must share


def condition(config: Dict) -> Tuple:
    """A run's condition, from the config its run.json recorded. Runs recorded before network energy became one
    value per condition (commit 1e2d4ce, 2026-11-07) give it as plan_e_net and score_e_net; when the two are equal,
    as in every run made, they are that one value."""
    if "e_net" not in config and config.get("plan_e_net") == config.get("score_e_net"):
        config = dict(config, e_net=config.get("plan_e_net"))
    return tuple(config.get(key) for key in CONDITION)


def share_of_optimum(rows: pd.DataFrame, optimum: pd.DataFrame) -> pd.DataFrame:
    """Per test set, job type (also all pooled) and method, on the cases the optimum was solved for."""
    best = optimum[optimum["method"] == "exact-optimum"].set_index(KEYS)["saving"].rename("optimum_saving")
    rows = rows.join(best, on=KEYS, how="inner")
    rows = rows.assign(gap=rows["optimum_saving"] - rows["saving"])
    out = []
    for keys, group in pd.concat([rows, rows.assign(job_type="all")]).groupby(["test_set", "job_type", "method"]):
        mean_saving, mean_optimum = group["saving"].mean(), group["optimum_saving"].mean()
        out.append(dict(zip(["test_set", "job_type", "method"], keys), cases=len(group), mean_saving=mean_saving,
                        mean_optimum_saving=mean_optimum,
                        share_of_optimum=mean_saving / mean_optimum if mean_optimum else float("nan"),
                        median_gap=group["gap"].median()))
    return pd.DataFrame(out)
