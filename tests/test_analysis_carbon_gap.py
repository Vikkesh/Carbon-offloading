"""Hand-computed checks for E6b's carbon gap within reach and its summary (SCOPE.md 5.4)."""
import numpy as np
import pandas as pd
import pytest

from carbon_offloading.analysis.carbon_gap import carbon_gap, savings_by_gap, with_gaps
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import Site, main_setup
from carbon_offloading.env.carbon import site_intensity
from carbon_offloading.env.platform import Platform, build_platform
from needs import needs_data

# the phone and an edge site in zone A, a cloud region in zone B
SETUP = Platform(sites=(Site("phone", "device", "A", "a", None), Site("edge-a", "edge", "A", "a", 1.54),
                        Site("cloud-b", "cloud", "B", "b", 1.1)),
                 cores=(2, 8, None), ops_per_s=np.array([1.0, 2.0, 2.0]), half_rtt_s=np.zeros((3, 3)),
                 bytes_per_s=np.ones((3, 3)), device=0)


def test_gap_against_the_users_own_edge_site():
    # A at 233 g/kWh, B at 100: per second of computing the edge emits in proportion to 1.54 x 233 = 358.8 and the
    # cloud to 1.1 x 100 = 110, so the gap is 1 - 110 / 358.8; the phone is left out, though it computes cleaner
    assert carbon_gap(SETUP, np.array([233.0, 233.0, 100.0])) == pytest.approx(1 - 110 / (1.54 * 233))
    # when the own edge site is the cleanest server, there's no gap
    assert carbon_gap(SETUP, np.array([100.0, 100.0, 500.0])) == 0.0


@needs_data
def test_gaps_follow_each_cases_setup_and_hour():
    trace, rtt = load_carbon(), load_rtt()
    rows = pd.DataFrame(dict(setup=[0, 0], hour=[12, 36], saving=[0.1, 0.2]))
    out = with_gaps(rows, [main_setup()], trace, rtt, 8)
    platform = build_platform(main_setup(), rtt, 8)
    expected = [carbon_gap(platform, site_intensity(platform, trace, hour)) for hour in (12, 36)]
    assert out["gap"].tolist() == pytest.approx(expected)


def test_savings_by_gap_in_five_equal_groups():
    # ten cases, gaps 0.1 ... 1.0, two per group; savings rise with the gap, so the rank correlation is 1
    rows = pd.DataFrame(dict(test_set="daggen", job_type="balanced", method="whole-job", setup=range(10), hour=0,
                             gap=np.arange(1, 11) / 10, saving=np.arange(10) / 20))
    row = savings_by_gap(rows).set_index("job_type").loc["balanced"]
    medians = [row["median_saving_{}".format(g)] for g in range(1, 6)]
    assert medians == pytest.approx([0.025, 0.125, 0.225, 0.325, 0.425])
    assert row["spearman"] == pytest.approx(1.0) and row["cases"] == 10
