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
        saving_with_net=[0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.5, 0.9],
        within_allowance_with_net=True, safety_net_used=False))
    out = summarise(rows).set_index("job_type")
    assert out.loc["balanced", "median_saving"] == pytest.approx(0.25)
    assert out.loc["balanced", "saving_q25"] == pytest.approx(0.175)
    assert out.loc["balanced", "within_allowance"] == 0.75
    assert out.loc["data-heavy", "median_makespan_ratio"] == 2.0
    assert out.loc["all", "cases"] == 8 and out.loc["all", "median_saving"] == pytest.approx(0.25)
    assert set(out["setting"]) == {"main"}
