"""HEFT (Topcuoglu, Hariri, Wu, IEEE TPDS 2002) in our setting (docs/SCOPE.md sections 5.1 and 5.4).

Phase 1 ranks steps by upward rank, using averages over the setup's sites because nothing is placed yet.
Phase 2 takes the steps in rank order and puts each on the site where it finishes earliest, using the
environment's exact timing. The finish step of a paired service goes where its start step went.
"""
from typing import List, Tuple

import numpy as np

from ..env.platform import Platform
from ..env.timing import SiteCores, parents_of, ready_time, schedule
from ..workloads.job import Job


def upward_ranks(job: Job, platform: Platform) -> np.ndarray:
    """rank(v) = mean compute time + the longest of (mean transfer + rank(child)); a last step adds the mean
    trip of its result to the device. Means are over sites, each counted once (SCOPE.md 5.4)."""
    mean_compute = np.array([np.mean([platform.run_time(w, s) for s in range(platform.n_sites)]) for w in job.work])
    other = ~np.eye(platform.n_sites, dtype=bool)
    mean_half_rtt = platform.half_rtt_s[other].mean()
    mean_bandwidth = platform.bytes_per_s[other].mean()
    children: List[List[Tuple[int, float]]] = [[] for _ in range(job.n_steps)]
    for parent, child, size in job.edges:
        children[parent].append((child, size))
    rank = np.zeros(job.n_steps)
    for step in reversed(range(job.n_steps)):  # steps are numbered in topological order
        if children[step]:
            tail = max(mean_half_rtt + size / mean_bandwidth + rank[child] for child, size in children[step])
        else:
            tail = np.mean([platform.transfer_time(site, platform.device, job.output_bytes[step])
                            for site in range(platform.n_sites)])
        rank[step] = mean_compute[step] + tail
    return rank


def priority_order(job: Job, platform: Platform) -> np.ndarray:
    """Steps by decreasing rank, ties by step number; parents always come before their children."""
    return np.lexsort((np.arange(job.n_steps), -upward_ranks(job, platform)))


def heft(job: Job, platform: Platform) -> np.ndarray:
    """HEFT's placement: each step, in priority order, on the site where it finishes earliest."""
    parents = parents_of(job)
    start_of = {finish: start for start, finish in job.pairs}
    sites = [SiteCores(n) for n in platform.cores]
    placement = np.full(job.n_steps, -1)
    finish = np.zeros(job.n_steps)
    for step in priority_order(job, platform):
        candidates = [placement[start_of[step]]] if step in start_of else range(platform.n_sites)
        best = None
        for site in candidates:
            duration = platform.run_time(job.work[step], site)
            begin, core = sites[site].earliest_start(
                ready_time(job, platform, placement, finish, parents, step, site), duration)
            if best is None or begin + duration < best[0]:
                best = (begin + duration, site, core, begin, duration)
        end, site, core, begin, duration = best
        sites[site].book(core, begin, duration)
        placement[step], finish[step] = site, end
    return placement


def heft_makespan(job: Job, platform: Platform) -> float:
    """Makespan of HEFT's plan, timed by the environment; the reference for the latency allowance."""
    return schedule(job, platform, heft(job, platform), priority_order(job, platform)).makespan
