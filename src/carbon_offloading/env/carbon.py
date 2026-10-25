"""Energy and carbon of computing and of moving data, and the carbon of a placed job (docs/SCOPE.md 5.2).

Energy is in kWh, carbon intensity in gCO2e/kWh and carbon in grams. The formula functions also work
element-wise on numpy arrays.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..data.carbon import CarbonTrace
from ..parameters import DEVICE_CPU_W, DEVICE_RX_W, DEVICE_TX_W, SERVER_P_MAX_W, SERVER_P_MIN_W, UTILISATION
from ..workloads.job import Job
from .platform import Platform

J_PER_KWH = 3.6e6
BYTES_PER_GB = 1e9


def server_power_w(p_min_w, p_max_w, utilisation):
    """Per-vCPU power, Cloud Carbon Footprint's linear model: P_min + u (P_max - P_min)."""
    return p_min_w + utilisation * (p_max_w - p_min_w)


def server_energy_kwh(runtime_s, power_w, pue, vcpus=1):
    """Server energy of a step: runtime x per-vCPU power x vCPUs used x PUE of its site."""
    return runtime_s * power_w * vcpus * pue / J_PER_KWH


def network_energy_kwh(data_bytes, e_net_kwh_per_gb):
    """Network energy of a cross-site transfer: data (GB) x e_net (kWh/GB)."""
    return data_bytes / BYTES_PER_GB * e_net_kwh_per_gb


def network_intensity(intensity_a, intensity_b):
    """Carbon intensity of a transfer: the mean of its two end zones (approved simplification)."""
    return (intensity_a + intensity_b) / 2


def carbon_g(energy_kwh, intensity):
    """SCI operational carbon: energy x carbon intensity where and when it is used."""
    return energy_kwh * intensity


def device_energy_kwh(seconds, watts):
    """Energy of the user device drawing `watts` for `seconds`; no PUE, as it isn't in a data centre."""
    return seconds * watts / J_PER_KWH


def site_intensity(platform: Platform, trace: CarbonTrace, hour: int) -> np.ndarray:
    """Each site's grid carbon intensity (gCO2e/kWh) in the given hour of the trace."""
    return np.array([trace.intensity[hour, trace.zones.index(site.zone)] for site in platform.sites])


@dataclass(frozen=True)
class JobCarbon:
    """Carbon of one job run in one hour, in grams, by where the energy is used (SCOPE.md 5.2)."""
    servers: float
    device_cpu: float
    device_radio: float
    network: float

    @property
    def total(self) -> float:
        return self.servers + self.device_cpu + self.device_radio + self.network


def cross_site_transfers(job: Job, placement: np.ndarray, device: int) -> List[Tuple[int, int, float]]:
    """(from site, to site, bytes) for every transfer that leaves its site: arrows between steps on
    different sites, the job's input to first steps off the device, and results returning to it."""
    transfers = [(placement[p], placement[c], size) for p, c, size in job.edges if placement[p] != placement[c]]
    for step in range(job.n_steps):
        if job.input_bytes[step] > 0 and placement[step] != device:
            transfers.append((device, placement[step], job.input_bytes[step]))
        if job.output_bytes[step] > 0 and placement[step] != device:
            transfers.append((placement[step], device, job.output_bytes[step]))
    return transfers


def job_carbon(job: Job, platform: Platform, placement: np.ndarray, intensity: np.ndarray,
               e_net_kwh_per_gb: float) -> JobCarbon:
    """SCI operational carbon of a placed job: server and phone computing at their sites' intensity, network
    energy at the mean intensity of each transfer's two ends, and the phone's radio while its link carries
    data (data / link speed). `intensity` is per site, in the hour the job runs."""
    device = platform.device
    power = server_power_w(SERVER_P_MIN_W, SERVER_P_MAX_W, UTILISATION)
    servers = device_cpu = radio = network = 0.0
    for step in range(job.n_steps):
        site = placement[step]
        runtime = job.work[step] / platform.ops_per_s[site]
        if site == device:
            device_cpu += carbon_g(device_energy_kwh(runtime, DEVICE_CPU_W), intensity[device])
        else:
            servers += carbon_g(server_energy_kwh(runtime, power, platform.sites[site].pue), intensity[site])
    for src, dst, nbytes in cross_site_transfers(job, placement, device):
        network += carbon_g(network_energy_kwh(nbytes, e_net_kwh_per_gb),
                            network_intensity(intensity[src], intensity[dst]))
        if device in (src, dst):
            watts = DEVICE_TX_W if src == device else DEVICE_RX_W
            radio += carbon_g(device_energy_kwh(nbytes / platform.bytes_per_s[src, dst], watts), intensity[device])
    return JobCarbon(servers=servers, device_cpu=device_cpu, device_radio=radio, network=network)
