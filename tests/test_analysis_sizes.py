"""Checks E9's Alibaba size bands (SCOPE.md section 7) on hand-made rows."""
import pandas as pd

from carbon_offloading.analysis.sizes import by_size_band


def test_alibaba_requests_are_summarised_per_size_band():
    rows = pd.DataFrame(dict(
        test_set=["alibaba"] * 4 + ["daggen"], source=["a", "b", "c", "d", "100000"], setup=-1, method="whole-job",
        job_type="balanced", saving=[0.1, 0.2, 0.3, 0.4, 0.9], within_allowance=True, makespan_s=1.0,
        heft_makespan_s=1.0, seconds=0.01, saving_off_critical=0.0))
    out = by_size_band(rows, {"a": 12, "b": 25, "c": 35, "d": 50}).set_index(["test_set", "job_type"])
    assert sorted(set(out.index.get_level_values(0))) == ["alibaba 10-19", "alibaba 20-29", "alibaba 30-39",
                                                           "alibaba 40-50"]
    assert out.loc[("alibaba 40-50", "balanced"), "median_saving"] == 0.4  # 50 steps falls in the last band
    assert out.loc[("alibaba 10-19", "balanced"), "cases"] == 1  # the daggen row is left out
