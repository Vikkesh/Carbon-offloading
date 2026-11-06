"""Check the result summaries (SCOPE.md 5.4) on hand-made rows."""
import pandas as pd
import pytest

from carbon_offloading.analysis.summary import summarise


def test_medians_quartiles_and_shares_per_group_and_pooled():
    rows = pd.DataFrame(dict(
        test_set="daggen", setup=-1, method="slack-greedy",
        job_type=["balanced"] * 4 + ["data-heavy"] * 4,
        saving=[0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.5, 0.9],
        within_allowance=[True, True, True, False] + [True] * 4,
        makespan_s=[1.0, 1.1, 1.2, 1.3, 2.0, 2.0, 2.0, 2.0], heft_makespan_s=1.0,
        seconds=[0.1, 0.2, 0.3, 0.4] + [1.0] * 4,
        saving_off_critical=[0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0]))
    out = summarise(rows).set_index("job_type")
    assert out.loc["balanced", "median_saving"] == pytest.approx(0.25)
    assert out.loc["balanced", "saving_q25"] == pytest.approx(0.175)
    assert out.loc["balanced", "within_allowance"] == 0.75
    assert out.loc["data-heavy", "median_makespan_ratio"] == 2.0
    assert out.loc["balanced", "median_seconds"] == pytest.approx(0.25)
    # balanced: mean off-critical saving 0.1 of a mean saving 0.25, so 40% of the saving is off the critical path
    assert out.loc["balanced", "off_critical_share"] == pytest.approx(0.4)
    assert out.loc["all", "cases"] == 8 and out.loc["all", "median_saving"] == pytest.approx(0.25)
    # data-heavy savings 0.0, 0.0, 0.5, 0.9: half beat HEFT, half match it, none worse
    assert (out.loc["data-heavy", "beat_heft"], out.loc["data-heavy", "same_as_heft"],
            out.loc["data-heavy", "worse_than_heft"]) == (0.5, 0.5, 0.0)
    assert set(out["setting"]) == {"main"}


def test_a_plan_dirtier_than_heft_counts_as_worse():
    rows = pd.DataFrame(dict(test_set="daggen", setup=-1, method="whole-job", job_type="balanced",
                             saving=[0.3, -0.1, 0.0], within_allowance=True, makespan_s=1.0, heft_makespan_s=1.0,
                             seconds=0.01, saving_off_critical=0.0))
    row = summarise(rows).set_index("job_type").loc["balanced"]
    assert row["beat_heft"] == pytest.approx(1 / 3) and row["worse_than_heft"] == pytest.approx(1 / 3)


def test_no_saving_leaves_the_critical_split_undefined():
    rows = pd.DataFrame(dict(test_set="daggen", setup=-1, method="heft", job_type="balanced", saving=0.0,
                             within_allowance=True, makespan_s=1.0, heft_makespan_s=1.0, seconds=0.01,
                             saving_off_critical=0.0), index=[0, 1])
    assert summarise(rows)["off_critical_share"].isna().all()
