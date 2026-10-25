"""Measured round-trip times between European Google Cloud regions (docs/SCOPE.md section 5.3).

Source: inter-region latency published in the EuroSys'24 artifact of Sukprasert et al.
(data/raw/latency/raw_gcp_latency.csv). The two directions of a pair differ by at most 1 ms,
so the round-trip time of a pair is the mean of both directions.
"""
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

REGIONS = ("europe-west2", "europe-west9", "europe-west1", "europe-west4", "europe-west3",
           "europe-west6", "europe-north1", "europe-west8", "europe-central2", "europe-southwest1")

# Round trip within one region or metro, as used by Sukprasert et al. (EuroSys'24 code,
# prep_latency_matrix.py). Used for device <-> local edge and edge <-> cloud in the same metro.
SAME_METRO_RTT_MS = 5.0

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "latency" / "raw_gcp_latency.csv"


@dataclass(frozen=True)
class RttTable:
    """Symmetric round-trip times in milliseconds between regions."""

    regions: Tuple[str, ...]
    rtt_ms: np.ndarray  # shape (len(regions), len(regions)); diagonal = SAME_METRO_RTT_MS

    def between(self, region_a: str, region_b: str) -> float:
        return float(self.rtt_ms[self.regions.index(region_a), self.regions.index(region_b)])


def load_rtt(path: Path = DEFAULT_PATH, regions: Sequence[str] = REGIONS) -> RttTable:
    """Load the measured round-trip times for the given regions; every pair must be present."""
    index = {region: i for i, region in enumerate(regions)}
    n = len(regions)
    directed = np.full((n, n), np.nan)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            a, b = row["sending_region"], row["receiving_region"]
            if a in index and b in index:
                directed[index[a], index[b]] = float(row["milliseconds"])

    off_diagonal = ~np.eye(n, dtype=bool)
    if np.isnan(directed[off_diagonal]).any():
        raise ValueError("latency data is missing pairs among the requested regions")
    rtt = (directed + directed.T) / 2.0
    np.fill_diagonal(rtt, SAME_METRO_RTT_MS)
    return RttTable(regions=tuple(regions), rtt_ms=rtt)
