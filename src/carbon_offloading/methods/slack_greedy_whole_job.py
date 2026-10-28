"""Slack-greedy from the whole-job plan: the same greedy pass, run on top of the whole-job rule's plan instead
of HEFT's (docs/SCOPE.md section 6).

The whole-job rule puts the job on one site (or keeps HEFT's plan if no site can take it in time); the greedy
pass then moves single steps where that lowers the job's carbon within the allowance. It can never end with
more carbon than the whole-job plan, because it only accepts moves that lower it.
"""
import numpy as np

from ..env.platform import Platform
from ..workloads.job import Job
from .slack_greedy import slack_greedy
from .whole_job import whole_job


def slack_greedy_whole_job(job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float,
                           alpha: float) -> np.ndarray:
    """Placement for one job in one hour; `intensity` is each site's grid carbon intensity in that hour."""
    start = whole_job(job, platform, intensity, e_net_kwh_per_gb, alpha)
    return slack_greedy(job, platform, intensity, e_net_kwh_per_gb, alpha, start=start)
