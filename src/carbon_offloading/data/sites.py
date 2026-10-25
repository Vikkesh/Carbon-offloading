"""Site catalogue: the user device, edge sites and cloud regions (docs/SCOPE.md sections 4.1, 4.2, 5.3).

Each site belongs to an Electricity Maps grid zone (for carbon) and is anchored to the Google
Cloud region of that zone (for latency). Edge metros have no published latency, so the
measured latency of the same-zone region stands in for them.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

from .latency import SAME_METRO_RTT_MS, RttTable

# Edge PUE: Uptime Institute 2025 industry average. Cloud PUE: Google regional trailing
# 12-month values where published, otherwise the fleet average (Cloud Carbon Footprint GCP constants).
EDGE_PUE = 1.54
CLOUD_PUE_DEFAULT = 1.1
CLOUD_PUE = {"europe-west1": 1.09, "europe-west4": 1.07, "europe-north1": 1.09}


@dataclass(frozen=True)
class Site:
    name: str
    kind: str  # "device", "edge" or "cloud"
    zone: str  # Electricity Maps zone code
    anchor: str  # Google Cloud region whose measured latency represents this site
    pue: Optional[float]  # None for the device


# zone -> (Google Cloud region, edge metro in that zone)
ZONE_CATALOGUE = {
    "GB": ("europe-west2", "London"),
    "FR": ("europe-west9", "Paris"),
    "BE": ("europe-west1", "Brussels"),
    "NL": ("europe-west4", "Amsterdam"),
    "DE": ("europe-west3", "Frankfurt"),
    "CH": ("europe-west6", "Zurich"),
    "FI": ("europe-north1", "Helsinki"),
    "IT-NO": ("europe-west8", "Milan"),
    "PL": ("europe-central2", "Warsaw"),
    "ES": ("europe-southwest1", "Madrid"),
}


def edge_site(zone: str) -> Site:
    region, metro = ZONE_CATALOGUE[zone]
    return Site(name="edge-" + metro.lower(), kind="edge", zone=zone, anchor=region, pue=EDGE_PUE)


def cloud_site(zone: str) -> Site:
    region, _ = ZONE_CATALOGUE[zone]
    return Site(name="cloud-" + region, kind="cloud", zone=zone, anchor=region,
                pue=CLOUD_PUE.get(region, CLOUD_PUE_DEFAULT))


DEVICE = Site(name="device-london", kind="device", zone="GB", anchor="europe-west2", pue=None)

# Main setup (SCOPE.md section 4.1).
MAIN_EDGE_ZONES = ("GB", "FR", "BE", "NL", "DE")
MAIN_CLOUD_ZONES = ("FR", "BE", "DE", "FI", "CH")


def main_setup() -> Tuple[Site, ...]:
    """Device first, then edge sites, then cloud regions."""
    return ((DEVICE,) + tuple(edge_site(z) for z in MAIN_EDGE_ZONES)
            + tuple(cloud_site(z) for z in MAIN_CLOUD_ZONES))


def rtt_between(a: Site, b: Site, table: RttTable) -> float:
    """Round-trip time in ms between two sites (SCOPE.md section 5.1, "Round-trip time between two sites")."""
    if a == b:
        return 0.0
    if a.anchor == b.anchor:
        return SAME_METRO_RTT_MS
    return table.between(a.anchor, b.anchor)
