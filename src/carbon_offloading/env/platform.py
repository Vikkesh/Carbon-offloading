"""The sites a job can run on: their speed, cores and the links between them (docs/SCOPE.md 4.1, 5.1, 5.3)."""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..data.latency import RttTable
from ..data.sites import Site, rtt_between
from ..parameters import (DEVICE_CORES, DEVICE_DOWNLINK_BYTES_PER_S, DEVICE_SPEED_RATIO, DEVICE_UPLINK_BYTES_PER_S,
                          SERVER_OPS_PER_S, SITE_BANDWIDTH_BYTES_PER_S)


@dataclass(frozen=True)
class Platform:
    sites: Tuple[Site, ...]
    cores: Tuple[Optional[int], ...]  # per site; None for unlimited (cloud regions)
    ops_per_s: np.ndarray  # per site, one core's speed
    half_rtt_s: np.ndarray  # [from, to], half the round trip in seconds
    bytes_per_s: np.ndarray  # [from, to], link bandwidth
    device: int  # index of the user device

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def run_time(self, work: float, site: int) -> float:
        """Seconds one core of `site` takes for `work` operations (one core per step)."""
        return float(work / self.ops_per_s[site])

    def transfer_time(self, src: int, dst: int, nbytes: float) -> float:
        """0 on the same site, otherwise half the round trip + data / bandwidth; links are not shared."""
        if src == dst:
            return 0.0
        return float(self.half_rtt_s[src, dst] + nbytes / self.bytes_per_s[src, dst])


def build_platform(sites: Sequence[Site], rtt: RttTable, edge_cores: int) -> Platform:
    """Platform for a setup: the device with its 2 cores, edge sites with `edge_cores` cores, unlimited clouds."""
    n = len(sites)
    device = next(i for i, site in enumerate(sites) if site.kind == "device")
    cores = tuple(DEVICE_CORES if site.kind == "device" else edge_cores if site.kind == "edge" else None
                  for site in sites)
    ops = np.array([SERVER_OPS_PER_S * (DEVICE_SPEED_RATIO if site.kind == "device" else 1.0) for site in sites])
    half_rtt = np.array([[rtt_between(a, b, rtt) / 2000 for b in sites] for a in sites])
    bandwidth = np.full((n, n), SITE_BANDWIDTH_BYTES_PER_S)
    bandwidth[device, :] = DEVICE_UPLINK_BYTES_PER_S
    bandwidth[:, device] = DEVICE_DOWNLINK_BYTES_PER_S
    return Platform(sites=tuple(sites), cores=cores, ops_per_s=ops, half_rtt_s=half_rtt, bytes_per_s=bandwidth,
                    device=device)
