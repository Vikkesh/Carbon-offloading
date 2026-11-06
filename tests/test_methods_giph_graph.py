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
