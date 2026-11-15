"""Hand-computed checks for the numbers the paper's figures plot (SCOPE.md section 18, "Figures and tables")."""
import json

import pandas as pd
import pytest

from carbon_offloading.analysis.figures import checks, critical_split, gap_medians, medians, quantile_curve
from carbon_offloading.analysis.tables import RULE

SEEDS = ["giph-seed0", "giph-seed1", "giph-seed2"]


def rows(values, **fixed):
    return pd.DataFrame([dict(fixed, method=method, **columns) for method, columns in values.items()])


def test_quantile_curve_by_hand():
    values, shares = quantile_curve([5, 1, 4, 2, 3], points=5)
    assert values.tolist() == [1, 2, 3, 4, 5] and shares.tolist() == [0, 25, 50, 75, 100]


def test_medians_per_condition_pool_the_seeds():
    summary = {x: rows({RULE: dict(median_saving=rule),
                        **{seed: dict(median_saving=v) for seed, v in zip(SEEDS, giph)}},
                       test_set="daggen", setting="main", job_type="all")
               for x, rule, giph in ((1.0, 0.50, (0.40, 0.46, 0.49)), (2.0, 0.70, (0.69, 0.72, 0.75)))}
    table = medians(summary, "daggen").set_index(["x", "model"])
    assert table.loc[(1.0, RULE), "median_saving"] == pytest.approx(50.0)
    giph = table.loc[(2.0, "giph")]
    assert (giph["median_saving"], giph["lowest"], giph["highest"]) == pytest.approx((72.0, 69.0, 75.0))
    assert giph["seeds"] == 3


def test_critical_split_by_hand():
    # a mean saving of 60% of HEFT's carbon, 40 points of it from steps off the critical path
    summary = rows({RULE: dict(median_saving=0.65, mean_saving=0.60, mean_saving_off_critical=0.40)},
                   test_set="daggen", setting="main", job_type="all")
    row = critical_split(summary, "daggen").iloc[0]
    assert (row["on"], row["off"]) == pytest.approx((20.0, 40.0))


def test_gap_medians_per_group_pool_the_seeds():
    groups = {RULE: (0.4, 0.5, 0.6, 0.7, 0.8), "giph-seed0": (0.3, 0.5, 0.6, 0.7, 0.8),
              "giph-seed1": (0.4, 0.5, 0.6, 0.7, 0.8), "giph-seed2": (0.5, 0.5, 0.6, 0.7, 0.8)}
    gap = rows({m: {"median_saving_{}".format(g + 1): v for g, v in enumerate(values)} for m, values in groups.items()},
               test_set="daggen", job_type="all")
    table = gap_medians(gap, "daggen").set_index(["group", "model"])
    assert table.loc[(5, RULE), "median_saving"] == pytest.approx(80.0)
    giph = table.loc[(1, "giph")]
    assert (giph["median_saving"], giph["lowest"], giph["highest"]) == pytest.approx((40.0, 30.0, 50.0))


def test_checks_mark_the_kept_one(tmp_path):
    log = [dict(run=0, mean_gain=0.7), dict(run=0, gain=1.0), dict(run=1000, mean_gain=4.1),
           dict(run=2000, mean_gain=2.0)]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in log))
    stopped = checks(tmp_path)  # no record: the best check it made
    assert stopped["run"].tolist() == [0, 1000, 2000] and stopped["kept"].tolist() == [False, True, False]
    (tmp_path / "run.json").write_text(json.dumps(dict(kept=dict(run=2000))))
    assert checks(tmp_path)["kept"].tolist() == [False, False, True]  # the record's kept check
