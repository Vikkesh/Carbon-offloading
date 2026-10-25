"""Start and finish times of a placed job, and its makespan (docs/SCOPE.md section 5.1).

Steps are processed in a fixed order (HEFT's priority order). A step is ready when all of its inputs have
arrived, and it starts at the earliest moment a core at its site is idle for its whole run, which may be a
gap between steps already booked (HEFT's insertion rule). Each step uses one core; cloud regions have
unlimited cores.
"""
from bisect import insort
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..workloads.job import Job
from .platform import Platform


class SiteCores:
    """Busy periods of one site's cores; `n` None means unlimited cores."""

    def __init__(self, n: Optional[int]):
        self.n = n
        self.busy: List[List[Tuple[float, float]]] = [[] for _ in range(n or 0)]

    def earliest_start(self, ready: float, duration: float) -> Tuple[float, int]:
        """Earliest start at or after `ready`, and the core to use (-1 when cores are unlimited)."""
        if self.n is None:
            return ready, -1
        best_start, best_core = float("inf"), -1
        for core, periods in enumerate(self.busy):
            start = _first_fit(periods, ready, duration)
            if start < best_start:
                best_start, best_core = start, core
        return best_start, best_core

    def book(self, core: int, start: float, duration: float) -> None:
        if core >= 0:
            insort(self.busy[core], (start, start + duration))


def _first_fit(periods: List[Tuple[float, float]], ready: float, duration: float) -> float:
    """Earliest start at or after `ready` in an idle gap long enough for `duration`."""
    start = ready
    for busy_start, busy_end in periods:
        if start + duration <= busy_start:
            return start
        start = max(start, busy_end)
    return start


def parents_of(job: Job) -> List[List[Tuple[int, float]]]:
    """Per step: its (parent, bytes) arrows."""
    parents: List[List[Tuple[int, float]]] = [[] for _ in range(job.n_steps)]
    for parent, child, size in job.edges:
        parents[child].append((parent, size))
    return parents


def ready_time(job: Job, platform: Platform, placement: np.ndarray, finish: np.ndarray,
               parents: List[List[Tuple[int, float]]], step: int, site: int) -> float:
    """When all of the step's inputs have arrived at `site`: the job's input from the device, or its parents'."""
    ready = platform.transfer_time(platform.device, site, job.input_bytes[step]) if job.input_bytes[step] > 0 else 0.0
    for parent, size in parents[step]:
        ready = max(ready, finish[parent] + platform.transfer_time(placement[parent], site, size))
    return ready


def makespan(job: Job, platform: Platform, placement: np.ndarray, finish: np.ndarray) -> float:
    """When the last result has arrived back on the device."""
    return max(finish[step] + platform.transfer_time(placement[step], platform.device, job.output_bytes[step])
               for step in range(job.n_steps) if job.output_bytes[step] > 0)


@dataclass(frozen=True)
class Timing:
    start: np.ndarray
    finish: np.ndarray
    core: np.ndarray  # per step, the core it ran on at its site; -1 where cores are unlimited
    makespan: float


def schedule(job: Job, platform: Platform, placement: np.ndarray, order: Sequence[int]) -> Timing:
    """Time a placement, processing steps in `order` (parents before children)."""
    if any(placement[start] != placement[finish] for start, finish in job.pairs):
        raise ValueError("paired steps must run on the same site")
    parents = parents_of(job)
    sites = [SiteCores(n) for n in platform.cores]
    start = np.full(job.n_steps, np.nan)
    finish = np.full(job.n_steps, np.nan)
    core_of = np.full(job.n_steps, -1)
    for step in order:
        if any(np.isnan(finish[parent]) for parent, _ in parents[step]):
            raise ValueError("order must put every parent before its children")
        site = placement[step]
        ready = ready_time(job, platform, placement, finish, parents, step, site)
        duration = job.work[step] / platform.ops_per_s[site]
        begin, core = sites[site].earliest_start(ready, duration)
        sites[site].book(core, begin, duration)
        start[step], finish[step], core_of[step] = begin, begin + duration, core
    return Timing(start=start, finish=finish, core=core_of, makespan=makespan(job, platform, placement, finish))
