"""Latest start times and slack of a timed plan, for its steps and its arrows (docs/SCOPE.md 5.4, "Slack").

Earliest start is the step's start as timed by the environment. Latest start comes from a backward pass from
the deadline over the plan's run times and transfer times (critical-path method). The pass also follows the
order of steps on each core of a site with limited cores, as CaWoSched does on each processor (Schweisgut,
Benoit, Robert, Meyerhenke, ICPP 2025), so a step can't be delayed past the latest start of the next step on
its core.
"""
from typing import Dict, List, Tuple

import numpy as np

from ..workloads.job import Job
from .platform import Platform
from .timing import Timing

NANOSECOND = 1e-9  # slacks are compared to the nanosecond, so rounding error doesn't count (SCOPE.md 5.4)


def next_on_core(placement: np.ndarray, timing: Timing) -> np.ndarray:
    """Per step, the step that runs next on the same core (-1 if none, or if its site has unlimited cores)."""
    following = np.full(len(placement), -1)
    queues: Dict[Tuple[int, int], List[int]] = {}
    for step in np.argsort(timing.start, kind="stable"):
        if timing.core[step] >= 0:
            queues.setdefault((placement[step], timing.core[step]), []).append(step)
    for queue in queues.values():
        for earlier, later in zip(queue, queue[1:]):
            following[earlier] = later
    return following


def latest_starts(job: Job, platform: Platform, placement: np.ndarray, timing: Timing,
                  deadline: float) -> np.ndarray:
    """The latest each step can start with the job still finishing by `deadline`, its result back on the device."""
    children: List[List[Tuple[int, float]]] = [[] for _ in range(job.n_steps)]
    for parent, child, size in job.edges:
        children[parent].append((child, size))
    following = next_on_core(placement, timing)
    latest = np.full(job.n_steps, np.nan)
    for step in np.argsort(-timing.start, kind="stable"):  # children and later steps on a core start later
        site = placement[step]
        latest_finish = deadline
        if job.output_bytes[step] > 0:
            latest_finish -= platform.transfer_time(site, platform.device, job.output_bytes[step])
        for child, size in children[step]:
            latest_finish = min(latest_finish, latest[child] - platform.transfer_time(site, placement[child], size))
        if following[step] >= 0:
            latest_finish = min(latest_finish, latest[following[step]])
        latest[step] = latest_finish - (timing.finish[step] - timing.start[step])
    return latest


def slack(job: Job, platform: Platform, placement: np.ndarray, timing: Timing, deadline: float) -> np.ndarray:
    """slack(v) = latest start - earliest start; zero against the plan's own makespan means v is critical."""
    return latest_starts(job, platform, placement, timing, deadline) - timing.start


def critical_steps(job: Job, platform: Platform, placement: np.ndarray, timing: Timing) -> np.ndarray:
    """True for each step with zero slack against the plan's own makespan: the steps on its critical path."""
    return slack(job, platform, placement, timing, timing.makespan) <= NANOSECOND


def arrow_slack(job: Job, platform: Platform, placement: np.ndarray, timing: Timing, deadline: float) -> np.ndarray:
    """Per arrow, in job.edges order: its child's latest start - when its data arrives (the parent's finish plus the
    transfer time). Zero against the plan's own makespan means the arrow lies on a critical path."""
    latest = latest_starts(job, platform, placement, timing, deadline)
    arrival = [timing.finish[parent] + platform.transfer_time(placement[parent], placement[child], size)
               for parent, child, size in job.edges]
    return np.array([latest[child] for _, child, _ in job.edges]) - np.array(arrival)
