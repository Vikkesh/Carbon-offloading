"""Whole job -> greenest site: the job kept in one piece on the site where it emits least (docs/SCOPE.md section 6).

Every site is tried, the phone included, so the rule chooses from the same sites as slack-greedy and differs
only in not splitting the job. A site counts if the job, timed there, meets the latency allowance; among
those, the job's carbon (SCOPE.md 5.2) decides, ties to the lower site number. If no site can take the whole
job in time, HEFT's plan is kept, so a plan spread over several sites marks that fallback.
"""
import numpy as np

from ..env.carbon import job_carbon
from ..env.platform import Platform
from ..env.timing import schedule
from ..workloads.job import Job
from .heft import heft, priority_order


def whole_job(job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float,
              alpha: float) -> np.ndarray:
    """Placement for one job in one hour; `intensity` is each site's grid carbon intensity in that hour."""
    order = priority_order(job, platform)
    best = heft(job, platform)
    deadline = alpha * schedule(job, platform, best, order).makespan
    best_carbon = np.inf
    for site in range(platform.n_sites):
        trial = np.full(job.n_steps, site)
        if schedule(job, platform, trial, order).makespan > deadline:
            continue
        carbon = job_carbon(job, platform, trial, intensity, e_net_kwh_per_gb).total
        if carbon < best_carbon:
            best, best_carbon = trial, carbon
    return best
