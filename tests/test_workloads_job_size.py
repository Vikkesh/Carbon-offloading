"""Checks for the job-size multiplier (SCOPE.md 5.4)."""
import numpy as np
import pytest

from carbon_offloading.workloads import job_types
from carbon_offloading.workloads.job_size import scale
from toy import CHAIN


def test_scale_multiplies_work_and_all_data():
    scaled = scale(CHAIN, 3.0)
    assert np.array_equal(scaled.work, CHAIN.work * 3)
    assert np.array_equal(scaled.input_bytes, CHAIN.input_bytes * 3)
    assert np.array_equal(scaled.output_bytes, CHAIN.output_bytes * 3)
    assert scaled.edges == ((0, 1, 30.0),)


def test_scale_keeps_the_job_type():
    assert job_types.ccr(scale(CHAIN, 1e-3)) == pytest.approx(job_types.ccr(CHAIN))
