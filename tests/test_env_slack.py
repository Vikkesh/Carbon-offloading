"""Hand-computed checks for latest starts and slack (SCOPE.md 5.4)."""
import numpy as np
import pytest

from carbon_offloading.env.slack import arrow_slack, critical_steps, next_on_core, slack
from carbon_offloading.env.timing import schedule
from carbon_offloading.workloads.job import Job
from toy import CHAIN, FORK, TOY


def test_chain_slack_against_two_deadlines():
    # step 0 runs on the device 0-2 s; its arrow reaches the cloud at 3.5 s; step 1 runs 3.5-5.5 s; the result
    # is back at 7.0 s. Working back from 7.0 s, both steps are critical
    placement = np.array([0, 1])
    timing = schedule(CHAIN, TOY, placement, [0, 1])
    assert timing.makespan == pytest.approx(7.0)
    assert np.allclose(slack(CHAIN, TOY, placement, timing, 7.0), [0.0, 0.0])
    # with 1.25 x 7.0 = 8.75 s the chain shares 1.75 s of slack
    assert np.allclose(slack(CHAIN, TOY, placement, timing, 8.75), [1.75, 1.75])


def test_core_queue_limits_slack():
    # three independent 1 s steps on the device's 2 cores: steps 0 and 1 run 0-1 s, step 2 waits for core 0
    # and runs 1-2 s. Delaying step 0 would delay step 2, so step 0 has no slack; step 1 has 1 s
    job = Job(work=np.ones(3), input_bytes=np.ones(3), output_bytes=np.ones(3), edges=())
    placement = np.zeros(3, dtype=int)
    timing = schedule(job, TOY, placement, [0, 1, 2])
    assert list(timing.core) == [0, 1, 0]
    assert list(next_on_core(placement, timing)) == [2, -1, -1]
    assert np.allclose(slack(job, TOY, placement, timing, timing.makespan), [0.0, 1.0, 0.0])


def test_unlimited_cores_have_no_queue():
    placement = np.array([0, 1])
    timing = schedule(CHAIN, TOY, placement, [0, 1])
    assert timing.core[1] == -1
    assert list(next_on_core(placement, timing)) == [-1, -1]


def test_later_deadline_adds_the_same_slack_to_every_step():
    # so "least slack first" gives the same order for any deadline (SCOPE.md 5.4)
    job = Job(work=np.ones(3), input_bytes=np.ones(3), output_bytes=np.ones(3), edges=())
    placement = np.zeros(3, dtype=int)
    timing = schedule(job, TOY, placement, [0, 1, 2])
    early = slack(job, TOY, placement, timing, timing.makespan)
    assert np.allclose(slack(job, TOY, placement, timing, timing.makespan + 0.7) - early, 0.7)


def test_arrow_slack_marks_the_critical_arrow():
    # step 0 runs on the device 0-2 s; both arrows reach the cloud at 2 + 0.5 + 10/10 = 3.5 s. Step 1 runs 3.5-5.5 s
    # and its result is back at 7.0 s; step 2 runs 3.5-4.5 s and is back at 6.0 s, so its arrow could land 1 s later
    placement = np.array([0, 1, 1])
    timing = schedule(FORK, TOY, placement, [0, 1, 2])
    assert timing.makespan == pytest.approx(7.0)
    assert np.allclose(slack(FORK, TOY, placement, timing, 7.0), [0.0, 0.0, 1.0])
    assert np.allclose(arrow_slack(FORK, TOY, placement, timing, 7.0), [0.0, 1.0])


def test_critical_steps_have_zero_slack_against_the_plans_own_makespan():
    placement = np.array([0, 1, 1])
    timing = schedule(FORK, TOY, placement, [0, 1, 2])
    assert list(critical_steps(FORK, TOY, placement, timing)) == [True, True, False]
