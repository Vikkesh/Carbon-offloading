"""Calibration of the job-size multiplier (docs/SCOPE.md 5.4): the k at which HEFT's median makespan is 1 s."""
from typing import Sequence

import numpy as np

from ..env.platform import Platform
from ..methods.heft import heft_makespan
from ..workloads.job import Job
from ..workloads.job_size import scale


def median_heft_makespan(jobs: Sequence[Job], platform: Platform, k: float) -> float:
    return float(np.median([heft_makespan(scale(job, k), platform) for job in jobs]))


def calibrate_multiplier(jobs: Sequence[Job], platform: Platform, target_s: float = 1.0,
                         low: float = 1e-9, high: float = 1.0, iterations: int = 40) -> float:
    """Bisection on log k. HEFT's makespan grows with k (work and data scale, round trips don't), so a
    plain ratio would miss; the bracket [low, high] must contain the answer."""
    if not median_heft_makespan(jobs, platform, low) < target_s <= median_heft_makespan(jobs, platform, high):
        raise ValueError("the bracket does not contain the multiplier")
    for _ in range(iterations):
        middle = np.sqrt(low * high)
        if median_heft_makespan(jobs, platform, middle) < target_s:
            low = middle
        else:
            high = middle
    return float(np.sqrt(low * high))
