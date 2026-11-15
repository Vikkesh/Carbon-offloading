"""Hand-computed checks for C4's practical rule and its share of the optimum's saving (SCOPE.md 5.4, "The rule's
share of the optimum's saving").

Time test on toy.TWO_CLOUDS with toy.ONE (one step of 4 operations, 10 B in, 20 B back): HEFT puts it on X, where
its input arrives at 0.1 + 10 / 10 = 1.1 s, it runs for 4 / 2 = 2 s and its result is back at 3.1 + 0.1 + 20 / 20 =
4.2 s. Against an allowance of alpha * 4.2 s its latest start is alpha * 4.2 - 1.1 - 2; less its earliest start of
1.1 s, its slack is alpha * 4.2 - 4.2: 1.05 s at alpha = 1.25 and 0.42 s at alpha = 1.1. Moving it to Y costs a
round trip of 2 * 0.4 = 0.8 s, so it passes the time test at 1.25 and fails it at 1.1.
"""
import numpy as np
import pandas as pd
import pytest

from carbon_offloading.analysis.practical_rule import (break_even_ratio, case_row, compute_per_byte, rule_share,
                                                       rule_tests)
from carbon_offloading.data.carbon import CarbonTrace
from carbon_offloading.data.sites import Site
from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.env.timing import schedule
from carbon_offloading.experiments.cases import MAIN_SETUP, Case
from carbon_offloading.methods.heft import heft, priority_order
from carbon_offloading.parameters import SERVER_OPS_PER_S
from carbon_offloading.workloads.job import Job

from toy import CHAIN, DIRTY_X, ONE, TOY, TWO_CLOUDS

HOME = Site(name="home", kind="edge", zone="A", anchor="a", pue=1.5)
DEST = Site(name="dest", kind="cloud", zone="B", anchor="b", pue=1.0)
# hour 0: home's zone is dirtier; hour 1: home's zone is cleaner (E0's test trace)
TRACE = CarbonTrace(hours=np.array(["2022-01-01T00", "2022-01-01T01"], dtype="datetime64[h]"),
                    zones=("A", "B"), intensity=np.array([[200.0, 100.0], [100.0, 200.0]]))
BOTH = np.array([True, True])


def test_break_even_ratio_by_hand():
    # E0: in hour 0 at 0.008 kWh/GB a step may move up to 750 / 3.6e6 / 1.2e-9 = 173,611 bytes per compute second
    ratios = break_even_ratio(HOME, [DEST], TRACE, BOTH, 0.008)
    assert ratios[0] == pytest.approx(1.2e-9 / (750 / 3.6e6))  # 5.76e-6 s per byte, 5.76 s per MB
    assert ratios[1] == np.inf  # hour 1: no cleaner destination, so no step pays
    assert break_even_ratio(HOME, [DEST], TRACE, BOTH, 0.0)[0] == 0.0  # free data: any step pays


def test_compute_per_byte_by_hand():
    # chain 0 -> 1 -> 2, each step computes for 1 s; arrows of 100 and 300 bytes; step 3 has no arrows
    job = Job(work=np.full(4, SERVER_OPS_PER_S), input_bytes=np.array([1.0, 0, 0, 1.0]),
              output_bytes=np.array([0, 0, 1.0, 1.0]), edges=((0, 1, 100.0), (1, 2, 300.0)))
    assert compute_per_byte(job).tolist() == pytest.approx([1 / 100, 1 / 400, 1 / 300, np.inf])


def timed(job, platform, alpha):
    reference = heft(job, platform)
    timing = schedule(job, platform, reference, priority_order(job, platform))
    return reference, timing, alpha * timing.makespan


def test_time_test_against_the_round_trip():
    for alpha, passes in ((1.25, True), (1.1, False)):
        reference, timing, allowance = timed(ONE, TWO_CLOUDS, alpha)
        assert reference.tolist() == [1] and timing.makespan == pytest.approx(4.2)  # HEFT puts it on X
        time_ok = rule_tests(ONE, TWO_CLOUDS, reference, timing, allowance, np.array([2]), 1.0)[0]
        assert time_ok.tolist() == [passes]
        for rho in (1.0, np.inf):  # no arrows: it passes the carbon test whatever the threshold
            assert rule_tests(ONE, TWO_CLOUDS, reference, timing, allowance, np.array([2]), rho)[1].tolist() == [True]


def test_carbon_test_against_rho():
    # CHAIN's step 1 computes for 4 / 2.8e9 s per 10 bytes on its one arrow: 1.43e-10 s per byte
    reference, timing, allowance = timed(CHAIN, TOY, 1.25)
    moved = reference.copy()
    moved[1] = 1 - moved[1]
    for rho, passes in ((1e-10, True), (1e-9, False)):
        _, carbon_ok = rule_tests(CHAIN, TOY, reference, timing, allowance, moved, rho)
        assert carbon_ok.tolist() == [False, passes]  # step 0 didn't move


def test_case_row_counts_only_passing_steps():
    case = Case("small-10", 0, 0, "balanced", ONE, "0", MAIN_SETUP)
    heft_carbon = job_carbon(ONE, TWO_CLOUDS, np.array([1]), DIRTY_X, 0.008).total
    saving = 1 - job_carbon(ONE, TWO_CLOUDS, np.array([2]), DIRTY_X, 0.008).total / heft_carbon
    passing = case_row(case, TWO_CLOUDS, DIRTY_X, 0.008, 1.25, np.array([2]), 1.0)
    assert passing["optimum_saving"] == pytest.approx(saving) and passing["rule_saving"] == pytest.approx(saving)
    assert (passing["moved"], passing["time_test"], passing["carbon_test"], passing["both"]) == (1, 1, 1, 1)
    failing = case_row(case, TWO_CLOUDS, DIRTY_X, 0.008, 1.1, np.array([2]), 1.0)  # slack 0.42 s < 0.8 s
    assert failing["optimum_saving"] == pytest.approx(saving) and failing["rule_saving"] == 0.0
    unmoved = case_row(case, TWO_CLOUDS, DIRTY_X, 0.008, 1.25, np.array([1]), 1.0)  # a step that stays passes nothing
    assert unmoved["optimum_saving"] == 0.0
    assert (unmoved["moved"], unmoved["time_test"], unmoved["carbon_test"], unmoved["both"]) == (0, 0, 0, 0)


def test_rule_share_by_hand():
    # the optimum saves 40%, 20% and 0%, the passing steps carry 30%, 0% and 0%: R = 10% / 20% = 0.5, a ratio of
    # means (the medians, 20% and 0%, would give 0)
    rows = pd.DataFrame({"test_set": "small-10", "job_type": "balanced", "optimum_saving": [0.4, 0.2, 0.0],
                         "rule_saving": [0.3, 0.0, 0.0], "moved": [3, 2, 0], "time_test": [2, 1, 0],
                         "carbon_test": [1, 0, 0], "both": [1, 0, 0]})
    table = rule_share(rows).set_index("job_type")
    for job_type in ("balanced", "all"):
        row = table.loc[job_type]
        assert row["rule_share"] == pytest.approx(0.5) and row["cases"] == 3
        assert (row["moved"], row["time_test"], row["carbon_test"], row["both"]) == (5, 3, 1, 1)
