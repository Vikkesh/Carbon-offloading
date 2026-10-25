"""Checks for the whole-job rule (SCOPE.md section 6) on a platform small enough to time by hand."""
import numpy as np

from carbon_offloading.methods.heft import heft
from carbon_offloading.methods.whole_job import whole_job
from carbon_offloading.workloads.job import Job
from toy import DIRTY_X, ONE, TWO_CLOUDS

# Two independent steps. Step 0 (0.1 operations, 100 B in) finishes on the device at 1 s but needs 10 s to
# upload; step 1 is ONE's step, which finishes on X at 3.1 s and on the device only at 40 s
SPLIT = Job(work=np.array([0.1, 4.0]), input_bytes=np.array([100.0, 10.0]), output_bytes=np.array([1.0, 20.0]),
            edges=())


def test_picks_the_lowest_carbon_site_that_meets_the_allowance():
    # X (4.2 s) and Y (5.0 s) both meet 1.25 x 4.2 = 5.25 s; Y's grid is a tenth as dirty
    assert list(whole_job(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)) == [2]


def test_only_sites_within_the_allowance_count():
    assert list(whole_job(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.0)) == [1]  # only X meets 4.2 s


def test_ties_go_to_the_lower_site_number():
    assert list(whole_job(ONE, TWO_CLOUDS, np.array([200.0, 500.0, 500.0]), 0.008, 1.25)) == [1]


def test_the_phone_counts_as_a_site():
    # two independent 0.1-operation steps; step 0 brings 100 B, which takes over 10 s to upload. HEFT keeps step 0
    # on the phone and sends step 1 to X (result back at 0.4 s), finishing at 1.0 s. Whole on the phone the job
    # also takes 1.0 s, within 1.25 s, while X and Y need over 10 s
    job = Job(work=np.array([0.1, 0.1]), input_bytes=np.array([100.0, 1.0]), output_bytes=np.array([1.0, 1.0]),
              edges=())
    assert list(heft(job, TWO_CLOUDS)) == [0, 1]
    assert list(whole_job(job, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)) == [0, 0]


def test_keeps_heft_plan_when_no_site_takes_the_whole_job_in_time():
    # HEFT splits the job (step 0 on the device, step 1 on X, result back at 4.2 s). Whole on the device it
    # takes 40 s, on X 10.3 s and on Y 11.1 s, all over 5.25 s
    assert list(heft(SPLIT, TWO_CLOUDS)) == [0, 1]
    assert list(whole_job(SPLIT, TWO_CLOUDS, DIRTY_X, 0.008, 1.25)) == [0, 1]
