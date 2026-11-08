"""Checks for the carbon, latency and site loaders against the values recorded in docs/SCOPE.md."""
import numpy as np
import pytest

from carbon_offloading.data import carbon, latency, sites

needs_carbon = pytest.mark.skipif(not carbon.DEFAULT_PATH.exists(),
                                  reason="run scripts/fetch_data.py first")
needs_latency = pytest.mark.skipif(not latency.DEFAULT_PATH.exists(),
                                   reason="run scripts/fetch_data.py first")


@needs_carbon
def test_carbon_trace_is_complete_2022():
    trace = carbon.load_carbon()
    assert trace.intensity.shape == (8760, 10)
    assert trace.hours[0] == np.datetime64("2022-01-01T00")
    assert trace.hours[-1] == np.datetime64("2022-12-31T23")


@needs_carbon
def test_carbon_annual_means_match_scope():
    # 2022 yearly averages recorded in SCOPE.md section 4.1.
    expected = {"FR": 99, "FI": 147, "CH": 152, "BE": 171, "GB": 235, "NL": 398, "DE": 481}
    trace = carbon.load_carbon()
    for zone, mean in expected.items():
        assert round(trace.column(zone).mean()) == mean, zone


@needs_latency
def test_rtt_table_is_symmetric_with_same_metro_diagonal():
    table = latency.load_rtt()
    assert np.allclose(table.rtt_ms, table.rtt_ms.T)
    assert np.all(np.diag(table.rtt_ms) == latency.SAME_METRO_RTT_MS)


@needs_latency
def test_rtt_from_london_matches_scope():
    # Round trips from London recorded in SCOPE.md section 5.3.
    table = latency.load_rtt()
    expected = {"europe-west9": 7, "europe-west1": 6, "europe-west4": 9,
                "europe-west3": 13, "europe-west6": 18, "europe-north1": 39}
    for region, ms in expected.items():
        assert table.between("europe-west2", region) == pytest.approx(ms, abs=0.5), region


def test_main_setup_composition_and_pue():
    setup = sites.main_setup()
    kinds = [s.kind for s in setup]
    assert kinds == ["device"] + ["edge"] * 5 + ["cloud"] * 5
    assert all(s.pue == sites.EDGE_PUE for s in setup if s.kind == "edge")
    cloud_pue = {s.anchor: s.pue for s in setup if s.kind == "cloud"}
    assert cloud_pue == {"europe-west9": 1.1, "europe-west1": 1.09, "europe-west3": 1.1,
                         "europe-north1": 1.09, "europe-west6": 1.1}


def test_catalogue_zones_have_carbon_and_latency_coverage():
    assert set(sites.ZONE_CATALOGUE) == set(carbon.ZONES)
    assert {region for region, _ in sites.ZONE_CATALOGUE.values()} == set(latency.REGIONS)


@needs_latency
def test_rtt_between_sites():
    table = latency.load_rtt()
    london_edge = sites.edge_site("GB")
    paris_cloud = sites.cloud_site("FR")
    assert sites.rtt_between(sites.DEVICE, sites.DEVICE, table) == 0.0
    assert sites.rtt_between(sites.DEVICE, london_edge, table) == latency.SAME_METRO_RTT_MS
    assert sites.rtt_between(sites.DEVICE, paris_cloud, table) == pytest.approx(7.0)


def test_random_setups_have_the_main_setups_size_and_differ():
    from carbon_offloading.data.sites import draw_setups
    setups = draw_setups(200, seed=1)
    assert len(set(setups)) == 200
    for setup in setups:
        kinds = [site.kind for site in setup]
        assert kinds == ["device"] + ["edge"] * 5 + ["cloud"] * 5
        assert setup[1].name == "edge-london"  # the user's own-city edge site is always there
    assert draw_setups(200, seed=1) == setups  # fixed seed, same setups
    clouds = {site.name for setup in setups for site in setup if site.kind == "cloud"}
    assert "cloud-europe-west2" in clouds  # Google's London region can be drawn


def test_removing_zones_takes_their_edge_sites_and_cloud_regions_but_never_the_device():
    names = [site.name for site in sites.without_zones(sites.main_setup(), ["FR", "FI", "CH"])]
    assert names == ["device-london", "edge-london", "edge-brussels", "edge-amsterdam", "edge-frankfurt",
                     "cloud-europe-west1", "cloud-europe-west3"]
    assert len(sites.without_zones(sites.main_setup(), ["FR"])) == 9  # Paris edge and Paris cloud go
    without_gb = [site.name for site in sites.without_zones(sites.main_setup(), ["GB"])]
    assert without_gb[:2] == ["device-london", "edge-paris"]


def test_random_setups_of_other_sizes():
    small = sites.random_setup(np.random.default_rng(0), 2)
    assert [s.kind for s in small].count("edge") == 2 and [s.kind for s in small].count("cloud") == 2
    assert any(s.name == "edge-london" for s in small) and small[0].kind == "device"
    every = sites.random_setup(np.random.default_rng(0), 10)  # the whole catalogue: an edge site and a region per zone
    assert len(every) == 21 and len({s.zone for s in every if s.kind == "edge"}) == 10
