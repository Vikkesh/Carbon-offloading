"""E0 quick checks (docs/SCOPE.md section 7; formulas in section 5.4).

Check A: how often moving one step alone, from the home site to its best other site, saves carbon
once the network carbon of its data is counted. Check B: which site is cleanest per second of
computing each hour, and how often that changes. Energy and carbon come from env.carbon.
"""
from typing import Sequence

import numpy as np

from ..data.carbon import CarbonTrace
from ..data.sites import Site
from ..env.carbon import carbon_g, network_energy_kwh, network_intensity, server_energy_kwh, server_power_w
from ..parameters import SERVER_OPS_PER_S, SERVER_P_MAX_W, SERVER_P_MIN_W, UTILISATION
from ..workloads.job import Job


def _carbon_per_compute_second(site: Site, intensity: np.ndarray) -> np.ndarray:
    power = server_power_w(SERVER_P_MIN_W, SERVER_P_MAX_W, UTILISATION)
    return carbon_g(server_energy_kwh(1.0, power, site.pue), intensity)


def data_per_compute_second(job: Job) -> np.ndarray:
    """Per step: bytes on its incoming and outgoing arrows per second of its compute time.

    These arrows cross sites if the step moves alone. The user's input and output are left out, because
    they travel whether or not the step moves.
    """
    moved = np.zeros(job.n_steps)
    for parent, child, size in job.edges:
        moved[parent] += size
        moved[child] += size
    return moved / (job.work / SERVER_OPS_PER_S)


def break_even(home: Site, destinations: Sequence[Site], carbon: CarbonTrace, selected: np.ndarray,
               e_net_kwh_per_gb: float) -> np.ndarray:
    """Per selected hour (`selected` masks the trace's hours): the most bytes per compute second a step may
    move and still save carbon by moving from home to its best destination. inf if moving data is free,
    -inf if no site is cleaner."""
    home_intensity = carbon.column(home.zone)[selected]
    home_rate = _carbon_per_compute_second(home, home_intensity)
    best = np.full(home_rate.shape, -np.inf)
    for site in destinations:
        intensity = carbon.column(site.zone)[selected]
        saving_per_s = home_rate - _carbon_per_compute_second(site, intensity)
        cost_per_byte = carbon_g(network_energy_kwh(1.0, e_net_kwh_per_gb),
                                 network_intensity(home_intensity, intensity))
        with np.errstate(divide="ignore"):
            limit = np.where(saving_per_s <= 0, -np.inf,
                             np.where(cost_per_byte == 0, np.inf, saving_per_s / cost_per_byte))
        best = np.maximum(best, limit)
    return best


def moving_pays_share(ratios: np.ndarray, limits: np.ndarray) -> float:
    """Share of step-hours in which a step's bytes per compute second are below that hour's break-even."""
    ordered = np.sort(ratios)
    return float(np.mean(np.searchsorted(ordered, limits, side="left") / len(ordered)))


def cleanest_sites(sites: Sequence[Site], carbon: CarbonTrace, selected: np.ndarray) -> np.ndarray:
    """Per selected hour (`selected` masks the trace's hours): index of the site with the least carbon per
    second of computing."""
    rates = np.stack([_carbon_per_compute_second(site, carbon.column(site.zone)[selected]) for site in sites],
                     axis=1)
    return np.argmin(rates, axis=1)


def changes(cleanest: np.ndarray, hours: np.ndarray) -> int:
    """How often the cleanest site changes between consecutive selected hours (datetime64[h]); only
    pairs exactly one hour apart count."""
    adjacent = np.diff(hours).astype(int) == 1
    return int(np.sum((np.diff(cleanest) != 0) & adjacent))
