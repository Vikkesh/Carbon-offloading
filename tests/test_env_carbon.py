"""Hand-computed checks for the energy and carbon formulas and the carbon of a placed job (SCOPE.md 5.2)."""
import numpy as np
import pytest

from carbon_offloading.data.carbon import CarbonTrace
from carbon_offloading.env import carbon
from needs import needs_daggen, needs_data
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


@needs_data
@needs_daggen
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


def test_saving_split_by_step_by_hand():
    # The chain on two clouds (device 200, X 500, Y 50 gCO2e/kWh; 0.008 kWh/GB). HEFT-like reference: both steps on X.
    # Step 1 (4 operations at 2 ops/s = 2 s at 3.75 W, PUE 1.0) is the last step: its result (20 B) goes to the device
    # at 20 B/s, so the phone's radio receives for 1 s at 1.25 W; the network carries 20 B at the mean of both ends.
    from toy import DIRTY_X, TWO_CLOUDS
    kwh = 1 / 3.6e6
    step_1_on_x = 7.5 * kwh * 500 + 20e-9 * 0.008 * (500 + 200) / 2 + 1.25 * kwh * 200
    step_1_on_y = 7.5 * kwh * 50 + 20e-9 * 0.008 * (50 + 200) / 2 + 1.25 * kwh * 200
    arrow_x_to_y = 10e-9 * 0.008 * (500 + 50) / 2  # step 0's 10 B to step 1, between two clouds: network only
    reference = np.array([1, 1])
    # only step 1 moves to Y: it gets its own saving minus the new arrow; step 0 didn't move and gets nothing
    share = carbon.saving_by_step(CHAIN, TWO_CLOUDS, reference, np.array([1, 2]), DIRTY_X, 0.008)
    assert share[0] == 0.0
    assert share[1] == pytest.approx(step_1_on_x - step_1_on_y - arrow_x_to_y)
    # both move to Y: the arrow stays on one site, so each step gets exactly its own term's change
    step_0_on_x = 3.75 * kwh * 500 + 10e-9 * 0.008 * (200 + 500) / 2 + 1.536 * kwh * 200  # 1 s; input up at 10 B/s
    step_0_on_y = 3.75 * kwh * 50 + 10e-9 * 0.008 * (200 + 50) / 2 + 1.536 * kwh * 200
    share = carbon.saving_by_step(CHAIN, TWO_CLOUDS, reference, np.array([2, 2]), DIRTY_X, 0.008)
    assert share == pytest.approx([step_0_on_x - step_0_on_y, step_1_on_x - step_1_on_y])


@needs_data
@needs_daggen
def test_saving_split_adds_up_and_leaves_unmoved_steps_out():
    from carbon_offloading.data.latency import load_rtt
    from carbon_offloading.data.sites import main_setup
    from carbon_offloading.env.platform import build_platform
    from carbon_offloading.experiments.cases import sized
    from carbon_offloading.workloads import daggen
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    job = sized(daggen.generate(20, 900000), "balanced")  # an E0 design-time job
    intensity = np.linspace(50, 500, platform.n_sites)
    rng = np.random.default_rng(0)
    reference = rng.integers(platform.n_sites, size=job.n_steps)
    placement = reference.copy()
    moved = rng.choice(job.n_steps, 8, replace=False)
    placement[moved] = rng.integers(platform.n_sites, size=8)
    share = carbon.saving_by_step(job, platform, reference, placement, intensity, 0.06)
    total = (carbon.job_carbon(job, platform, reference, intensity, 0.06).total
             - carbon.job_carbon(job, platform, placement, intensity, 0.06).total)
    assert share.sum() == pytest.approx(total, rel=1e-12)
    assert all(share[step] == 0.0 for step in range(job.n_steps) if placement[step] == reference[step])


def test_carbon_per_second_of_computing():
    # one second on one core: the phone at 1.5 W on a 200 g/kWh grid; X and Y at 3.75 W x PUE 1.0, on 500 and 50
    from toy import DIRTY_X, TWO_CLOUDS
    rates = [carbon.carbon_per_second(TWO_CLOUDS, site, DIRTY_X) for site in range(3)]
    assert rates == pytest.approx([1.5 / 3.6e6 * 200, 3.75 / 3.6e6 * 500, 3.75 / 3.6e6 * 50])
