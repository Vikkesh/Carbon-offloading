"""Checks for the job-type scaling (SCOPE.md 5.4, CCR)."""
import numpy as np
import pytest

from carbon_offloading.workloads import daggen, job_types
from carbon_offloading.workloads.job import Job

needs_binary = pytest.mark.skipif(not daggen.BINARY.exists(), reason="run scripts/build_daggen.py first")


def two_step_job():
    # each step computes for 1 s (2.8e9 operations); the arrow takes 1 s to upload at 15 Mbps
    return Job(work=np.array([2.8e9, 2.8e9]), input_bytes=np.array([4e5, 0.0]), output_bytes=np.array([0.0, 6e5]),
               edges=((0, 1, 15e6 / 8),))


def test_ccr_hand_computed():
    assert job_types.ccr(two_step_job()) == pytest.approx(1.0)


def test_scaling_multiplies_all_data_by_one_factor():
    job = two_step_job()
    scaled = job_types.scale_to_ccr(job, 0.1)
    assert job_types.ccr(scaled) == pytest.approx(0.1)
    assert scaled.edges[0][2] == pytest.approx(15e6 / 8 * 0.1)
    assert np.allclose(scaled.input_bytes, job.input_bytes * 0.1)
    assert np.allclose(scaled.output_bytes, job.output_bytes * 0.1)
    assert np.array_equal(scaled.work, job.work)


@needs_binary
def test_daggen_jobs_reach_every_type():
    job = daggen.generate(n=20, seed=1)
    sizes = np.array([size for _, _, size in job.edges])
    for target in job_types.JOB_TYPES.values():
        scaled = job_types.scale_to_ccr(job, target)
        assert job_types.ccr(scaled) == pytest.approx(target)
        # the relative differences between arrows are kept
        assert np.allclose(np.array([size for _, _, size in scaled.edges]) / sizes, scaled.edges[0][2] / sizes[0])
