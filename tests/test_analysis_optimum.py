"""Hand-computed check of C3's share of the optimum (SCOPE.md 5.4) on the worked example."""
import pandas as pd
import pytest

from carbon_offloading.analysis.optimum import share_of_optimum


def test_share_of_optimum_is_the_ratio_of_mean_savings():
    # three cases: the optimum saves 60%, 40% and 0.5% (HEFT almost optimal); the rule saves 54%, 30% and 0%
    keys = dict(test_set="small-10", job_type="balanced", setup=-1, position=[0, 1, 2])
    rows = pd.DataFrame(dict(keys, method="slack-greedy", saving=[0.54, 0.30, 0.0]))
    optimum = pd.DataFrame(dict(keys, method="exact-optimum", saving=[0.60, 0.40, 0.005]))
    row = share_of_optimum(rows, optimum).set_index("job_type").loc["balanced"]
    # means 28% and 33.5%, so the rule captures 28 / 33.5 = 83.6%; the per-case gaps are 6, 10 and 0.5 points
    assert row["share_of_optimum"] == pytest.approx(0.28 / 0.335)
    assert row["median_gap"] == pytest.approx(0.06) and row["cases"] == 3


def test_cases_where_nothing_could_be_saved_add_nothing():
    keys = dict(test_set="small-10", job_type="data-heavy", setup=-1, position=[0, 1])
    rows = pd.DataFrame(dict(keys, method="whole-job", saving=[0.5, 0.0]))
    optimum = pd.DataFrame(dict(keys, method="exact-optimum", saving=[0.8, 0.0]))
    assert share_of_optimum(rows, optimum)["share_of_optimum"].iloc[0] == pytest.approx(0.25 / 0.4)
