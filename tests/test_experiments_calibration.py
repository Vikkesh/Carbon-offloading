"""Check for the job-size multiplier calibration (SCOPE.md 5.4) on a case solvable by hand."""
import numpy as np
import pytest

from carbon_offloading.experiments.calibration import calibrate_multiplier
from carbon_offloading.workloads.job import Job
from toy import TOY


def test_calibration_finds_the_multiplier():
    # one step of 1 operation with (almost) no data: for k < 1 HEFT keeps it on the 1 op/s device, where it
    # finishes at k seconds (the cloud would need 0.5 s of round trip first), so a 0.5 s target needs k = 0.5
    job = Job(work=np.array([1.0]), input_bytes=np.array([1e-9]), output_bytes=np.array([1e-9]), edges=())
    assert calibrate_multiplier([job], TOY, target_s=0.5) == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(ValueError):
        calibrate_multiplier([job], TOY, target_s=5.0)  # outside the bracket
