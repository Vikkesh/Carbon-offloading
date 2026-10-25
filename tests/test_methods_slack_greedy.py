"""Checks for slack-greedy (SCOPE.md 5.4 and section 6) on a platform small enough to time by hand."""
import numpy as np

from carbon_offloading.methods.heft import heft
from carbon_offloading.methods.slack_greedy import move_units, slack_greedy, visit_order
from carbon_offloading.workloads.job import Job
from toy import DIRTY_X, ONE, TWO_CLOUDS


def test_starts_from_heft_plan():
    assert list(heft(ONE, TWO_CLOUDS)) == [1]  # X finishes the step at 3.1 s, Y at 3.5 s, the device at 40 s


def test_moves_to_the_cleaner_site_within_the_allowance():
    # the allowance is 1.25 x 4.2 = 5.25 s, and Y returns the result at 5.0 s on a tenth of X's carbon intensity
    assert list(slack_greedy(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)) == [2]


def test_stays_when_the_move_breaks_the_allowance():
    assert list(slack_greedy(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.0)) == [1]  # Y's 5.0 s is over 4.2 s


def test_stays_when_no_site_is_strictly_cleaner():
    assert list(slack_greedy(ONE, TWO_CLOUDS, np.array([200.0, 500.0, 500.0]), 0.008, 1.25)) == [1]


def test_paired_steps_move_together():
    # a calling service (start step 0, finish step 2) around one callee (step 1). With no network energy and a
    # loose allowance, the pair moves to Y first (tie on slack, lower step number), then the callee follows
    job = Job(work=np.full(3, 2.0), input_bytes=np.array([10.0, 0.0, 0.0]), output_bytes=np.array([0.0, 0.0, 20.0]),
              edges=((0, 1, 1.0), (1, 2, 1.0)), pairs=((0, 2),))
    assert list(heft(job, TWO_CLOUDS)) == [1, 1, 1]
    assert list(slack_greedy(job, TWO_CLOUDS, DIRTY_X, 0.0, 2.0)) == [2, 2, 2]


def test_units_and_visit_order():
    job = Job(work=np.ones(5), input_bytes=np.ones(5), output_bytes=np.ones(5), edges=(), pairs=((1, 3),))
    units = move_units(job)
    assert units == [(0,), (1, 3), (2,), (4,)]
    # a unit's slack is the smallest of its steps'; ties go to the lower step number
    assert visit_order(units, np.array([0.5, 0.2, 0.2, 0.9, 0.1])) == [(4,), (1, 3), (2,), (0,)]


def test_rounding_error_does_not_break_ties():
    # 0.1 + 0.2 is 0.30000000000000004 in floating point; it still ties with 0.3 and goes by step number
    assert visit_order([(0,), (1,)], np.array([0.1 + 0.2, 0.3])) == [(0,), (1,)]
