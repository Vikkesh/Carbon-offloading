"""Hand-computed checks for the energy and carbon formulas and the carbon of a placed job (SCOPE.md 5.2)."""
import numpy as np
import pytest

from carbon_offloading.data.carbon import CarbonTrace
from carbon_offloading.env import carbon
from toy import CHAIN, TOY


def test_server_power_linear_model():
    # Cascade Lake per vCPU: idle 0.69 W, full load 3.75 W
    assert carbon.server_power_w(0.69, 3.75, 0.0) == pytest.approx(0.69)
    assert carbon.server_power_w(0.69, 3.75, 0.5) == pytest.approx(2.22)
    assert carbon.server_power_w(0.69, 3.75, 1.0) == pytest.approx(3.75)


def test_server_energy():
    # one hour at 3.75 W with PUE 1.1 = 4.125 Wh
    assert carbon.server_energy_kwh(3600, 3.75, 1.1) == pytest.approx(0.004125)
    # two vCPUs for 10 s at 2 W and PUE 1.5 = 60 J
    assert carbon.server_energy_kwh(10, 2.0, 1.5, vcpus=2) == pytest.approx(60 / 3.6e6)


def test_network_energy_and_path_intensity():
    assert carbon.network_energy_kwh(2e9, 0.008) == pytest.approx(0.016)  # 2 GB at 0.008 kWh/GB
    assert carbon.network_energy_kwh(5e8, 0.0) == 0.0
    assert carbon.network_intensity(100.0, 300.0) == 200.0


def test_carbon_and_arrays():
    assert carbon.carbon_g(0.5, 200.0) == pytest.approx(100.0)
    energy = carbon.server_energy_kwh(np.array([3600.0, 7200.0]), 1000.0, 1.0)  # 1 kWh, 2 kWh
    assert np.allclose(carbon.carbon_g(energy, np.array([100.0, 50.0])), [100.0, 100.0])


def test_job_carbon_hand_computed():
    # toy chain: step 0 on the device (zone 100 g/kWh), step 1 in the cloud (50 g/kWh, PUE 1.1), e_net 0.008
    breakdown = carbon.job_carbon(CHAIN, TOY, np.array([0, 1]), np.array([100.0, 50.0]), 0.008)
    # phone CPU: 2 operations at 1 op/s = 2 s at 1.5 W = 3 J
    assert breakdown.device_cpu == pytest.approx(3 / 3.6e6 * 100)
    # server: 4 operations at 2 ops/s = 2 s at 3.75 W x PUE 1.1 = 8.25 J
    assert breakdown.servers == pytest.approx(8.25 / 3.6e6 * 50)
    # radio: arrow up 10 B / 10 B/s = 1 s at 1.536 W; result down 20 B / 20 B/s = 1 s at 1.25 W
    assert breakdown.device_radio == pytest.approx((1.536 + 1.25) / 3.6e6 * 100)
    # network: (10 + 20) B at 0.008 kWh/GB, at the mean of the two ends (75 g/kWh)
    assert breakdown.network == pytest.approx(30 / 1e9 * 0.008 * 75)
    assert breakdown.total == pytest.approx(breakdown.device_cpu + breakdown.servers + breakdown.device_radio
                                            + breakdown.network)
    assert carbon.job_carbon(CHAIN, TOY, np.array([0, 1]), np.array([100.0, 50.0]), 0.0).network == 0.0


def test_job_kept_on_the_device_moves_no_data():
    breakdown = carbon.job_carbon(CHAIN, TOY, np.array([0, 0]), np.array([100.0, 50.0]), 0.06)
    assert breakdown.device_radio == 0.0 and breakdown.network == 0.0 and breakdown.servers == 0.0
    assert breakdown.device_cpu == pytest.approx((2 + 4) * 1.5 / 3.6e6 * 100)  # 6 s on the phone at 1.5 W


def test_site_intensity_reads_each_sites_zone():
    trace = CarbonTrace(hours=np.array(["2022-01-01T00", "2022-01-01T01"], dtype="datetime64[h]"),
                        zones=("B", "A"), intensity=np.array([[50.0, 100.0], [60.0, 110.0]]))
    assert list(carbon.site_intensity(TOY, trace, 1)) == [110.0, 60.0]  # device in zone A, cloud in zone B


def test_carbon_tables_add_up_to_job_carbon():
    # a real 20-step job in the main setup, at random placements and in a real hour
    from carbon_offloading.data.carbon import load_carbon
    from carbon_offloading.data.latency import load_rtt
    from carbon_offloading.data.sites import main_setup
    from carbon_offloading.env.platform import build_platform
    from carbon_offloading.workloads import daggen
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    intensity = carbon.site_intensity(platform, load_carbon(), 12)
    job = daggen.generate(20, 900000)
    own, arrow = carbon.carbon_tables(job, platform, intensity, 0.008)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(platform.n_sites, size=job.n_steps)
        total = own[np.arange(job.n_steps), x].sum() + sum(arrow[k, x[p], x[c]] for k, (p, c, _) in enumerate(job.edges))
        assert total == pytest.approx(carbon.job_carbon(job, platform, x, intensity, 0.008).total, rel=1e-12)
