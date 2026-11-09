"""Checks GiPH's agent with its return normalisation switched on (SCOPE.md 6.2, change 9). Run in GiPH's environment.

By hand, for rewards 1, 0 and 2 at GiPH's discount of 0.97: the discounted returns are 1 + 0.97 x 1.94 = 2.8818,
0 + 0.97 x 2 = 1.94 and 2. GiPH's baseline, the mean of the rewards so far (1, 0.5 and 1), leaves 1.8818, 1.44 and
1.0. Their mean is 1.4406 and their spread (sample standard deviation) 0.440900, so normalised they are 1.000677,
-0.001361 and -0.999317.
"""
import pytest

pytest.importorskip("dgl")

import torch  # noqa: E402

from carbon_offloading.data.carbon import load_carbon  # noqa: E402
from carbon_offloading.data.latency import load_rtt  # noqa: E402
from carbon_offloading.data.sites import main_setup  # noqa: E402
from carbon_offloading.env.carbon import site_intensity  # noqa: E402
from carbon_offloading.env.platform import build_platform  # noqa: E402
from carbon_offloading.experiments.cases import sized  # noqa: E402
from carbon_offloading.methods.giph import agent as agents  # noqa: E402
from carbon_offloading.methods.giph.episode import run  # noqa: E402
from carbon_offloading.methods.giph.graph import EDGE_FEATURES, node_inputs  # noqa: E402
from carbon_offloading.methods.giph.method import GAMMA, HIDDEN_DIM, OUTPUT_DIM  # noqa: E402
from carbon_offloading.methods.interface import Context  # noqa: E402
from carbon_offloading.workloads import daggen  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def case():
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    job = sized(daggen.generate(10, 900000), "balanced")  # an E0 design-time job, in a training hour
    return job, Context(platform, site_intensity(platform, load_carbon(), 12), 0.008, 1.25, seed=7)


def new(kind):
    """GiPH's agent or ours, at the same starting weights."""
    torch.manual_seed(0)
    return kind(node_inputs(True), len(EDGE_FEATURES), OUTPUT_DIM, CPU, hidden_dim=HIDDEN_DIM, lr=0.01, gamma=GAMMA)


def after_one_learning_run(agent, case):
    job, context = case
    torch.manual_seed(5)
    run(agent, job, context, "carbon", learn=True, device=CPU)
    return [p.detach().clone() for p in list(agent.embedding.parameters()) + list(agent.policy.parameters())]


def test_normalise_by_hand():
    assert agents.normalise(torch.tensor([1.8818, 1.44, 1.0])).tolist() == pytest.approx(
        [1.000677, -0.001361, -0.999317], abs=1e-5)
    assert agents.normalise(torch.zeros(4)).tolist() == [0.0] * 4  # a run whose moves were all refused


def test_the_update_is_giphs_own_apart_from_the_normalisation(case, monkeypatch):
    giphs = after_one_learning_run(new(agents.PlacementAgent), case)
    assert any(not torch.equal(a, b) for a, b in zip(giphs, after_one_learning_run(new(agents.Agent), case)))
    monkeypatch.setattr(agents, "normalise", lambda returns: returns)  # without it, ours is GiPH's update exactly
    assert all(torch.equal(a, b) for a, b in zip(giphs, after_one_learning_run(new(agents.Agent), case)))
