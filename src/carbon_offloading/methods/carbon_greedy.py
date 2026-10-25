"""Carbon-greedy: slack-greedy's rule with the time limit removed (docs/SCOPE.md section 6).

The same greedy pass from HEFT's plan, over the same steps in the same order, moving each step to the site that
gives the job the lowest carbon, with no allowance check. It is the carbon-only extreme; its makespans and
allowance violations are reported.
"""
import numpy as np

from ..env.platform import Platform
from ..workloads.job import Job
from .slack_greedy import slack_greedy


def carbon_greedy(job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float) -> np.ndarray:
    """Placement for one job in one hour; `intensity` is each site's grid carbon intensity in that hour."""
    return slack_greedy(job, platform, intensity, e_net_kwh_per_gb, alpha=None)
