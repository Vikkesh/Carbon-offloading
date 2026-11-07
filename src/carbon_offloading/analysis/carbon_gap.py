"""E6b: savings against the carbon gap within reach (docs/SCOPE.md 5.4, "Carbon gap within reach").

A case's gap is 1 - (its setup's cleanest server's carbon per second of computing) / (the user's own edge site's),
in the case's hour: Sukprasert et al.'s reduction potential (EuroSys 2024) in our model's carbon terms, buildings'
overhead (PUE) included. The phone is left out, as it says nothing about geography. Savings are summarised in five
equal groups of cases by gap, and by Spearman's rank correlation: the correlation of the two variables' ranks, ties
sharing their average rank.
"""
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from ..data.carbon import CarbonTrace
from ..data.latency import RttTable
from ..data.sites import Site
from ..env.carbon import carbon_per_second, site_intensity
from ..env.platform import Platform, build_platform

GROUPS = 5


def carbon_gap(platform: Platform, intensity: np.ndarray) -> float:
    """How much less carbon per second of computing the setup's cleanest server emits than the user's own edge
    site, as a fraction of the edge site's."""
    servers = [site for site in range(platform.n_sites) if site != platform.device]
    own_zone = platform.sites[platform.device].zone
    own_edge = next(site for site in servers
                    if platform.sites[site].kind == "edge" and platform.sites[site].zone == own_zone)
    cleanest = min(carbon_per_second(platform, site, intensity) for site in servers)
    return 1 - cleanest / carbon_per_second(platform, own_edge, intensity)


def with_gaps(rows: pd.DataFrame, setups: Sequence[Tuple[Site, ...]], trace: CarbonTrace, rtt: RttTable,
              edge_cores: int) -> pd.DataFrame:
    """Result rows of random-setup cases, each with its case's gap; `setups` are the cases' random setups."""
    pairs = rows[["setup", "hour"]].drop_duplicates()
    gaps = {}
    for setup, hour in pairs.itertuples(index=False):
        platform = build_platform(setups[setup], rtt, edge_cores)
        gaps[(setup, hour)] = carbon_gap(platform, site_intensity(platform, trace, hour))
    return rows.assign(gap=[gaps[pair] for pair in zip(rows["setup"], rows["hour"])])


def savings_by_gap(rows: pd.DataFrame) -> pd.DataFrame:
    """Per test set, job type (also all pooled) and method: the median saving in each of five equal groups of
    cases ordered by gap, with each group's gap range, and Spearman's rank correlation of gap and saving."""
    cases = rows[["setup", "hour", "gap"]].drop_duplicates()
    edges = np.quantile(cases["gap"], np.linspace(0, 1, GROUPS + 1))
    rows = rows.assign(group=np.clip(np.searchsorted(edges, rows["gap"], side="right") - 1, 0, GROUPS - 1))
    out = []
    for keys, group in pd.concat([rows, rows.assign(job_type="all")]).groupby(["test_set", "job_type", "method"]):
        row = dict(zip(["test_set", "job_type", "method"], keys), cases=len(group),
                   spearman=group["gap"].rank().corr(group["saving"].rank()))
        for g in range(GROUPS):
            row["median_saving_{}".format(g + 1)] = group.loc[group["group"] == g, "saving"].median()
        out.append(row)
    table = pd.DataFrame(out)
    for g in range(GROUPS):
        table["gap_{}".format(g + 1)] = "{:.2f}-{:.2f}".format(edges[g], edges[g + 1])
    return table
