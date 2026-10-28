"""Checks for slack-greedy run from the whole-job plan (SCOPE.md section 6) on hand-timed toy platforms."""
import numpy as np
import pytest

from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.methods.slack_greedy import slack_greedy
from carbon_offloading.methods.slack_greedy_whole_job import slack_greedy_whole_job
from carbon_offloading.methods.whole_job import whole_job
from carbon_offloading.workloads.job import Job
from toy import DIRTY_X, TWO_CLOUDS

CLEAN_DEVICE = np.array([10.0, 500.0, 50.0])  # gCO2e/kWh at the device, X and Y


def test_starts_from_the_whole_job_plan():
    # two steps linked by a 1,000 B arrow (10 s between the clouds): neither can move alone from HEFT's plan on
    # X, but the whole job fits on the cleaner Y (3.15 s against 1.5 x 2.35 s), and nothing improves on that
    job = Job(work=np.array([2.0, 2.0]), input_bytes=np.array([1.0, 0.0]), output_bytes=np.array([0.0, 1.0]),
              edges=((0, 1, 1000.0),))
    assert list(slack_greedy(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.5)) == [1, 1]
    assert list(slack_greedy_whole_job(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.5)) == [2, 2]


def test_refines_the_whole_job_plan_one_step_at_a_time():
    # step 0 is heavy (4 operations), step 1 tiny (0.01). The whole job goes to the clean cloud Y (result at 5.0 s
    # against 5.25 s); then step 1 moves to the phone, whose grid is cleaner still, saving its radio and transfers
    job = Job(work=np.array([4.0, 0.01]), input_bytes=np.array([10.0, 1.0]), output_bytes=np.array([20.0, 1.0]),
              edges=())
    assert list(whole_job(job, TWO_CLOUDS, CLEAN_DEVICE, 0.008, 1.25)) == [2, 2]
    assert list(slack_greedy_whole_job(job, TWO_CLOUDS, CLEAN_DEVICE, 0.008, 1.25)) == [2, 0]


def test_from_heft_plan_when_the_whole_job_rule_keeps_it():
    # no single site takes this job in time, so the whole-job rule keeps HEFT's plan and both slack-greedys agree
    job = Job(work=np.array([0.1, 4.0]), input_bytes=np.array([100.0, 10.0]), output_bytes=np.array([1.0, 20.0]),
              edges=())
    assert list(whole_job(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)) == [0, 1]
    assert (list(slack_greedy_whole_job(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.25))
            == list(slack_greedy(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)))


@pytest.mark.parametrize("case", range(6))
def test_never_more_carbon_than_the_whole_job_plan(case):
    rng = np.random.default_rng(case)
    job = Job(work=rng.uniform(0.5, 4.0, 3), input_bytes=np.array([rng.uniform(1, 20), 0.0, 0.0]),
              output_bytes=np.array([0.0, rng.uniform(1, 20), rng.uniform(1, 20)]),
              edges=((0, 1, rng.uniform(1, 50)), (0, 2, rng.uniform(1, 50))))
    intensity = rng.uniform(20, 600, 3)
    carbon = lambda x: job_carbon(job, TWO_CLOUDS, x, intensity, 0.008).total
    assert (carbon(slack_greedy_whole_job(job, TWO_CLOUDS, intensity, 0.008, 1.5))
            <= carbon(whole_job(job, TWO_CLOUDS, intensity, 0.008, 1.5)))
