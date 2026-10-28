"""Checks for the exact optimum (SCOPE.md section 6): hand-solvable cases and a brute-force comparison."""
import itertools

import numpy as np
import pytest

from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.env.timing import schedule
from carbon_offloading.methods.exact import exact_optimum
from carbon_offloading.methods.heft import heft_makespan, priority_order
from carbon_offloading.methods.slack_greedy import slack_greedy
from carbon_offloading.workloads.job import Job
from toy import DIRTY_X, ONE, TWO_CLOUDS


def test_one_step_goes_to_the_clean_site_within_the_allowance():
    result = exact_optimum(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)
    assert list(result.placement) == [2] and result.proven_optimal
    assert result.carbon_bound_g == pytest.approx(job_carbon(ONE, TWO_CLOUDS, result.placement, DIRTY_X, 0.008).total,
                                                  rel=1e-6)


def test_moves_two_linked_steps_together():
    # step 0 sends step 1 a 1,000 B arrow, which takes 10 s between the clouds. Both run on X (result back at
    # 2.35 s). Moving either one alone to Y blows the 1.5 x 2.35 = 3.53 s allowance, so slack-greedy stays;
    # moving both together finishes at 3.15 s on the cleaner grid
    job = Job(work=np.array([2.0, 2.0]), input_bytes=np.array([1.0, 0.0]), output_bytes=np.array([0.0, 1.0]),
              edges=((0, 1, 1000.0),))
    assert list(slack_greedy(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.5)) == [1, 1]
    result = exact_optimum(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.5)
    assert list(result.placement) == [2, 2]
    assert schedule(job, TWO_CLOUDS, result.placement, [0, 1]).makespan == pytest.approx(3.15)


def test_paired_steps_share_a_site():
    job = Job(work=np.full(3, 2.0), input_bytes=np.array([10.0, 0.0, 0.0]), output_bytes=np.array([0.0, 0.0, 20.0]),
              edges=((0, 1, 1.0), (1, 2, 1.0)), pairs=((0, 2),))
    placement = exact_optimum(job, TWO_CLOUDS, DIRTY_X, 0.0, 2.0).placement
    assert placement[0] == placement[2]


def tiny_job(rng, shape):
    """A random three-step chain (0 -> 1 -> 2) or fork (0 -> 1, 0 -> 2)."""
    edges = ((0, 1), (1, 2)) if shape == "chain" else ((0, 1), (0, 2))
    last = [2] if shape == "chain" else [1, 2]
    return Job(work=rng.uniform(0.5, 4.0, 3), input_bytes=np.array([rng.uniform(1, 20), 0.0, 0.0]),
               output_bytes=np.array([rng.uniform(1, 20) if v in last else 0.0 for v in range(3)]),
               edges=tuple((p, c, rng.uniform(1, 50)) for p, c in edges))


@pytest.mark.parametrize("case", range(8))
def test_no_plan_the_simulator_accepts_has_less_carbon(case):
    # every one of the 27 plans is timed by the simulator; the solver may only match or beat the best valid one
    rng = np.random.default_rng(case)
    job = tiny_job(rng, "chain" if case % 2 else "fork")
    intensity, alpha, e_net = rng.uniform(20, 600, 3), [1.0, 1.25, 1.5, 2.0][case % 4], [0.0, 0.008, 0.06][case % 3]
    limit = alpha * heft_makespan(job, TWO_CLOUDS)
    order = priority_order(job, TWO_CLOUDS)
    best = min(job_carbon(job, TWO_CLOUDS, np.array(x), intensity, e_net).total
               for x in itertools.product(range(3), repeat=3)
               if schedule(job, TWO_CLOUDS, np.array(x), order).makespan <= limit)
    result = exact_optimum(job, TWO_CLOUDS, intensity, e_net, alpha)
    assert result.proven_optimal
    assert job_carbon(job, TWO_CLOUDS, result.placement, intensity, e_net).total <= best * (1 + 1e-9)
    assert result.carbon_bound_g <= best * (1 + 1e-6)
