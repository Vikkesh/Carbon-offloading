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


def step_carbon(platform: Platform, site: int, work: float, intensity: np.ndarray) -> Tuple[float, float]:
    """(server, phone CPU) carbon in grams of a step of `work` operations run on `site`."""
    runtime = platform.run_time(work, site)
    if site == platform.device:
        return 0.0, carbon_g(device_energy_kwh(runtime, DEVICE_CPU_W), intensity[site])
    power = server_power_w(SERVER_P_MIN_W, SERVER_P_MAX_W, UTILISATION)
    return carbon_g(server_energy_kwh(runtime, power, platform.sites[site].pue), intensity[site]), 0.0


def transfer_carbon(platform: Platform, src: int, dst: int, nbytes: float, intensity: np.ndarray,
                    e_net_kwh_per_gb: float) -> Tuple[float, float]:
    """(network, phone radio) carbon in grams of moving `nbytes` between two different sites: network energy at
    the mean intensity of both ends, and the phone's radio while its link carries the data (data / link speed)."""
    network = carbon_g(network_energy_kwh(nbytes, e_net_kwh_per_gb), network_intensity(intensity[src], intensity[dst]))
    device = platform.device
    if device not in (src, dst):
        return network, 0.0
    watts = DEVICE_TX_W if src == device else DEVICE_RX_W
    return network, carbon_g(device_energy_kwh(nbytes / platform.bytes_per_s[src, dst], watts), intensity[device])


def job_carbon(job: Job, platform: Platform, placement: np.ndarray, intensity: np.ndarray,
               e_net_kwh_per_gb: float) -> JobCarbon:
    """SCI operational carbon of a placed job; `intensity` is per site, in the hour the job runs."""
    servers = device_cpu = radio = network = 0.0
    for step in range(job.n_steps):
        server, cpu = step_carbon(platform, placement[step], job.work[step], intensity)
        servers, device_cpu = servers + server, device_cpu + cpu
    for src, dst, nbytes in cross_site_transfers(job, placement, platform.device):
        net, air = transfer_carbon(platform, src, dst, nbytes, intensity, e_net_kwh_per_gb)
        network, radio = network + net, radio + air
    return JobCarbon(servers=servers, device_cpu=device_cpu, device_radio=radio, network=network)


def carbon_tables(job: Job, platform: Platform, intensity: np.ndarray,
                  e_net_kwh_per_gb: float) -> Tuple[np.ndarray, np.ndarray]:
    """The same carbon split into terms an optimiser can add up. `own[v, s]` is step v's carbon on site s, with its
    input from and result to the device; `arrow[k, a, b]` is job.edges[k]'s with its parent on a and its child
    on b (zero when a == b). For any placement x, job_carbon(...).total equals
    sum over v of own[v, x[v]] plus sum over k of arrow[k, x[parent_k], x[child_k]]."""
    device, n_sites = platform.device, platform.n_sites
    own = np.zeros((job.n_steps, n_sites))
    for step in range(job.n_steps):
        for site in range(n_sites):
            own[step, site] = sum(step_carbon(platform, site, job.work[step], intensity))
            if site != device and job.input_bytes[step] > 0:
                own[step, site] += sum(transfer_carbon(platform, device, site, job.input_bytes[step], intensity,
                                                       e_net_kwh_per_gb))
            if site != device and job.output_bytes[step] > 0:
                own[step, site] += sum(transfer_carbon(platform, site, device, job.output_bytes[step], intensity,
                                                       e_net_kwh_per_gb))
    arrow = np.zeros((len(job.edges), n_sites, n_sites))
    for k, (_, _, nbytes) in enumerate(job.edges):
        for src in range(n_sites):
            for dst in range(n_sites):
                if src != dst:
                    arrow[k, src, dst] = sum(transfer_carbon(platform, src, dst, nbytes, intensity, e_net_kwh_per_gb))
    return own, arrow
