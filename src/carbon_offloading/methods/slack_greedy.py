"""Slack-greedy: CaWoSched's greedy pass with its slack score (Schweisgut, Benoit, Robert, Meyerhenke, ICPP 2025,
section 5.2), choosing each step's site instead of its start time (docs/SCOPE.md section 6).

It starts from HEFT's plan, or from another plan it is given. Steps are visited once each, least slack first
(slack in the starting plan). Each step moves to the site that gives the job the lowest carbon while the
re-timed job still meets the allowance, α × HEFT's makespan; a move must strictly lower the carbon, and ties
go to the lower site number. The start and finish steps of a paired service move together. Without an
allowance the same pass is carbon-greedy (methods/carbon_greedy.py); from the whole-job plan it is
methods/slack_greedy_whole_job.py.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..env.carbon import job_carbon
from ..env.platform import Platform
from ..env.slack import slack
from ..env.timing import schedule
from ..workloads.job import Job
from .heft import heft, priority_order


def move_units(job: Job) -> List[Tuple[int, ...]]:
    """Steps that move together: a paired service's start and finish steps, every other step on its own."""
    finish_of = dict(job.pairs)
    finishes = set(finish_of.values())
    return [(step, finish_of[step]) if step in finish_of else (step,)
            for step in range(job.n_steps) if step not in finishes]


def visit_order(units: Sequence[Tuple[int, ...]], step_slack: np.ndarray) -> List[Tuple[int, ...]]:
    """Units by increasing slack (a unit's smallest), ties by step number. Slack is compared to the
    nanosecond, so slacks that differ only by rounding error tie."""
    return sorted(units, key=lambda unit: (round(min(step_slack[step] for step in unit), 9), unit[0]))


def slack_greedy(job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float,
                 alpha: Optional[float], start: Optional[np.ndarray] = None) -> np.ndarray:
    """Placement for one job in one hour; `intensity` is each site's grid carbon intensity in that hour.
    With `alpha` None the allowance isn't checked; `start` (default HEFT's plan) must meet the allowance."""
    order = priority_order(job, platform)
    reference = heft(job, platform)
    deadline = np.inf if alpha is None else alpha * schedule(job, platform, reference, order).makespan
    placement = reference if start is None else start.copy()
    timing = schedule(job, platform, placement, order)
    # A later deadline adds the same slack to every step, so slack against the starting plan's own makespan
    # gives the same visiting order as slack against the allowance (SCOPE.md 5.4)
    units = visit_order(move_units(job), slack(job, platform, placement, timing, timing.makespan))
    carbon = job_carbon(job, platform, placement, intensity, e_net_kwh_per_gb).total
    for unit in units:
        best = placement
        for site in range(platform.n_sites):
            if site == placement[unit[0]]:
                continue
            trial = placement.copy()
            trial[list(unit)] = site
            if schedule(job, platform, trial, order).makespan > deadline:
                continue
            trial_carbon = job_carbon(job, platform, trial, intensity, e_net_kwh_per_gb).total
            if trial_carbon < carbon:
                best, carbon = trial, trial_carbon
        placement = best
    return placement
