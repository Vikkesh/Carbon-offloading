"""Fixed and random placements, the sanity baselines any useful method must beat (docs/SCOPE.md section 6).

They are placed as named, without checking the latency allowance; their makespans and allowance violations
are reported. A paired service's start and finish steps always share a site.
"""
import numpy as np

from ..env.platform import Platform
from ..workloads.job import Job


def nearest(platform: Platform, kind: str) -> int:
    """The site of this kind ("edge" or "cloud") with the shortest round trip from the device; ties go to the
    lower site number."""
    candidates = [s for s, site in enumerate(platform.sites) if site.kind == kind]
    return min(candidates, key=lambda s: (platform.half_rtt_s[platform.device, s], s))


def all_local(job: Job, platform: Platform) -> np.ndarray:
    return np.full(job.n_steps, platform.device)


def all_nearest_edge(job: Job, platform: Platform) -> np.ndarray:
    return np.full(job.n_steps, nearest(platform, "edge"))


def all_nearest_cloud(job: Job, platform: Platform) -> np.ndarray:
    return np.full(job.n_steps, nearest(platform, "cloud"))


def random_placement(job: Job, platform: Platform, seed: int) -> np.ndarray:
    """Each step on a site drawn uniformly from all sites, the device included; a finish step follows its start."""
    placement = np.random.default_rng(seed).integers(platform.n_sites, size=job.n_steps)
    for start, finish in job.pairs:
        placement[finish] = placement[start]
    return placement
