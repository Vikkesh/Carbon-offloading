"""Hand-computed checks for GiPH's graph and its inputs (SCOPE.md 6.2, change 3). Run in GiPH's environment."""
import numpy as np
import pytest

pytest.importorskip("dgl")

from carbon_offloading.env.carbon import carbon_tables  # noqa: E402
from carbon_offloading.env.timing import schedule  # noqa: E402
from carbon_offloading.methods.giph.graph import EDGE_FEATURES, NODE_FEATURES, OptionGraph, rescale  # noqa: E402
from toy import DIRTY_X, FORK, TWO_CLOUDS  # noqa: E402

# Step 0 on X (input lands at 0.1 + 10/10 = 1.1 s, runs 1.1-2.1 s), step 1 on X (2.1-4.1 s, result back at 5.2 s),
# step 2 on Y (its arrow takes 0.4 + 10/100 = 0.5 s: runs 2.6-3.6 s, result back at 3.6 + 0.5 + 20/20 = 5.1 s)
PLACEMENT = np.array([1, 1, 2])
E_NET = 0.008


@pytest.fixture
def raw():
    timing = schedule(FORK, TWO_CLOUDS, PLACEMENT, [0, 1, 2])
    assert timing.makespan == pytest.approx(5.2)
    return OptionGraph(FORK, TWO_CLOUDS, DIRTY_X, E_NET).features(PLACEMENT, timing)


def test_edges_follow_giph(raw):
    _, src, dst, _ = raw
    # into every option of steps 1 and 2 (nodes 3-5, 6-8) from step 0's current option (node 1 = step 0 on X);
    # from step 0's other options (nodes 0, 2) to each child's current option (node 4 = 1 on X, node 8 = 2 on Y)
    assert list(zip(src, dst)) == [(1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (0, 4), (2, 4), (0, 8), (2, 8)]


def test_start_time_potential(raw):
    node = raw[0][:, NODE_FEATURES.index("start_time_potential")]
    # step 0: on the device its input is already there (0 - 1.1); on Y it lands at 0.5 + 1.0 = 1.5 s (1.5 - 1.1).
    # step 1: step 0 finishes at 2.1 s on X; to the device 0.1 + 10/20 = 0.6 s, to Y 0.4 + 0.1 = 0.5 s (start 2.1 s).
    # step 2: to the device at 2.7 s, on X at once (2.1 s), against its start at 2.6 s. Current options are 0
    assert np.allclose(node, [-1.1, 0.0, 0.4, 0.6, 0.0, 0.5, 0.1, -0.5, 0.0])


def test_criticality_is_zero_slack_in_the_current_plan(raw):
    node, _, _, edge = raw
    # against 5.2 s, step 2 could finish by 5.2 - 1.5 = 3.7 s: 0.1 s of slack, and so does its arrow
    assert np.allclose(node[:, NODE_FEATURES.index("criticality")], [1, 1, 1, 1, 1, 1, 0, 0, 0])
    assert np.allclose(edge[:, EDGE_FEATURES.index("criticality")], [1, 1, 1, 0, 0, 0, 1, 1, 0, 0])


def test_timing_features_of_one_option_and_one_edge(raw):
    node, _, _, edge = raw
    # node 3 = step 1 (4 operations) on the device (0.1 op/s, 2 cores)
    assert dict(zip(NODE_FEATURES, node[3]))["comp_time"] == pytest.approx(40.0)
    assert dict(zip(NODE_FEATURES, node[3]))["comp_rate"] == pytest.approx(10.0)
    assert dict(zip(NODE_FEATURES, node[3]))["inverse_cores"] == pytest.approx(0.5)
    # edge 6 = step 0's arrow to step 1 with step 0 on the device and step 1 on X: 0.1 s + 10 B at 10 B/s
    values = dict(zip(EDGE_FEATURES, edge[6]))
    assert (values["bytes"], values["comm_delay"], values["comm_rate"]) == pytest.approx((10.0, 0.1, 0.1))
    assert values["comm_time"] == pytest.approx(1.1)
    # edge 1 = the same arrow on one site: nothing moves
    assert dict(zip(EDGE_FEATURES, edge[1]))["comm_time"] == 0.0


def test_carbon_features(raw):
    node, _, _, edge = raw
    own, arrow = carbon_tables(FORK, TWO_CLOUDS, DIRTY_X, E_NET)
    assert np.allclose(node[:, NODE_FEATURES.index("own_carbon")], own.ravel())
    # one second of computing: the phone at 1.5 W on a 200 g/kWh grid; X at 3.75 W x PUE 1.0 on 500 g/kWh
    rate = node[:3, NODE_FEATURES.index("carbon_per_s")]
    assert rate == pytest.approx([1.5 / 3.6e6 * 200, 3.75 / 3.6e6 * 500, 3.75 / 3.6e6 * 50])
    values = dict(zip(EDGE_FEATURES, edge[6]))  # step 0 on the device, step 1 on X
    assert values["arrow_carbon"] == pytest.approx(arrow[0, 0, 1])
    assert values["carbon_per_gb"] == pytest.approx(E_NET * (200 + 500) / 2)  # 1 GB at the mean of both ends


def test_rescaling():
    scaled = rescale(np.array([[1.0, 7.0], [3.0, 7.0], [5.0, 7.0]]))
    assert np.allclose(scaled, [[-1, 0], [0, 0], [1, 0]])


def test_graph_holds_rescaled_features():
    timing = schedule(FORK, TWO_CLOUDS, PLACEMENT, [0, 1, 2])
    g = OptionGraph(FORK, TWO_CLOUDS, DIRTY_X, E_NET).graph(PLACEMENT, timing)
    assert (g.num_nodes(), g.num_edges()) == (9, 10)
    assert tuple(g.ndata["x"].shape) == (9, len(NODE_FEATURES))
    assert tuple(g.edata["x"].shape) == (10, len(EDGE_FEATURES))
    assert float(g.ndata["x"].abs().max()) == pytest.approx(1.0)
    assert float(g.edata["x"].abs().max()) == pytest.approx(1.0)


def exact_changes(job, platform, intensity, placement):
    """The change in the job's carbon for every move, each a full job_carbon before and after."""
    from carbon_offloading.env.carbon import job_carbon
    pairs = dict(job.pairs)
    pairs.update({finish: start for start, finish in job.pairs})
    before = job_carbon(job, platform, placement, intensity, E_NET).total
    change = np.zeros((job.n_steps, platform.n_sites))
    for step in range(job.n_steps):
        for site in range(platform.n_sites):
            trial = placement.copy()
            trial[[step] + ([pairs[step]] if step in pairs else [])] = site
            change[step, site] = job_carbon(job, platform, trial, intensity, E_NET).total - before
    return change


def test_carbon_what_if_is_the_exact_change_in_the_jobs_carbon():
    graph = OptionGraph(FORK, TWO_CLOUDS, DIRTY_X, E_NET)
    assert np.allclose(graph.carbon_change_of_moves(PLACEMENT), exact_changes(FORK, TWO_CLOUDS, DIRTY_X, PLACEMENT),
                       rtol=1e-12, atol=1e-18)
    assert np.all(graph.carbon_change_of_moves(PLACEMENT)[np.arange(3), PLACEMENT] == 0)  # staying put changes nothing


def test_carbon_what_if_on_a_real_job_and_a_paired_service():
    from carbon_offloading.data.latency import load_rtt
    from carbon_offloading.data.sites import main_setup
    from carbon_offloading.env.platform import build_platform
    from carbon_offloading.experiments.cases import sized
    from carbon_offloading.workloads import daggen
    from carbon_offloading.workloads.job import Job
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    intensity = np.linspace(50, 500, platform.n_sites)
    job = sized(daggen.generate(20, 900000), "balanced")  # an E0 design-time job
    placement = np.random.default_rng(0).integers(platform.n_sites, size=job.n_steps)
    change = OptionGraph(job, platform, intensity, E_NET).carbon_change_of_moves(placement)
    assert np.allclose(change, exact_changes(job, platform, intensity, placement), rtol=1e-9, atol=1e-15)
    # a service (steps 0 and 2) calling another (step 1): moving either half means moving both
    paired = Job(work=np.array([1.0, 2.0, 1.0]), input_bytes=np.array([10.0, 0.0, 0.0]),
                 output_bytes=np.array([0.0, 0.0, 20.0]), edges=((0, 1, 10.0), (1, 2, 10.0)), pairs=((0, 2),))
    at = np.array([1, 2, 1])
    change = OptionGraph(paired, TWO_CLOUDS, DIRTY_X, E_NET).carbon_change_of_moves(at)
    assert np.allclose(change, exact_changes(paired, TWO_CLOUDS, DIRTY_X, at), rtol=1e-12, atol=1e-18)
    assert np.allclose(change[0], change[2])


def test_the_comparison_graph_leaves_the_input_out():
    timing = schedule(FORK, TWO_CLOUDS, PLACEMENT, [0, 1, 2])
    with_input = OptionGraph(FORK, TWO_CLOUDS, DIRTY_X, E_NET).graph(PLACEMENT, timing)
    without = OptionGraph(FORK, TWO_CLOUDS, DIRTY_X, E_NET, carbon_change=False).graph(PLACEMENT, timing)
    assert tuple(with_input.ndata["x"].shape) == (9, 9) and tuple(without.ndata["x"].shape) == (9, 8)
