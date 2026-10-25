"""Hourly grid carbon intensity per zone (docs/SCOPE.md sections 5.2 and 5.3).

Source: Electricity Maps lifecycle (LCA) carbon intensity, hourly, UTC, as published in the
EuroSys'24 artifact of Sukprasert et al. (data/raw/carbon/combined_carbon.csv).
"""
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

ZONES = ("GB", "FR", "BE", "NL", "DE", "CH", "FI", "IT-NO", "PL", "ES")
YEAR = 2022
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "carbon" / "combined_carbon.csv"


@dataclass(frozen=True)
class CarbonTrace:
    """Carbon intensity in gCO2e/kWh, one row per UTC hour and one column per zone."""

    hours: np.ndarray  # datetime64[h], UTC
    zones: Tuple[str, ...]
    intensity: np.ndarray  # shape (len(hours), len(zones))

    def column(self, zone: str) -> np.ndarray:
        return self.intensity[:, self.zones.index(zone)]


def load_carbon(path: Path = DEFAULT_PATH, zones: Sequence[str] = ZONES, year: int = YEAR) -> CarbonTrace:
    """Load one year of hourly carbon intensity for the given zones and check it is complete."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        columns = [header.index(zone) for zone in zones]
        prefix = str(year)
        rows = [row for row in reader if row[0].startswith(prefix)]

    hours = np.array([row[0] for row in rows], dtype="datetime64[h]")
    intensity = np.array([[float(row[c]) for c in columns] for row in rows])

    expected = np.arange(np.datetime64("{}-01-01T00".format(year)),
                         np.datetime64("{}-01-01T00".format(year + 1)), dtype="datetime64[h]")
    if hours.shape != expected.shape or not np.array_equal(hours, expected):
        raise ValueError("carbon trace for {} is not a complete hourly series".format(year))
    if not np.all(np.isfinite(intensity)) or np.any(intensity <= 0):
        raise ValueError("carbon trace contains missing or non-positive values")
    return CarbonTrace(hours=hours, zones=tuple(zones), intensity=intensity)
