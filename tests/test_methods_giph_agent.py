"""Checks GiPH's agent with its return normalisation switched on and its entropy bonus (SCOPE.md 6.2, changes 9 and
10). Run in GiPH's environment.

By hand, for rewards 1, 0 and 2 at GiPH's discount of 0.97: the discounted returns are 1 + 0.97 x 1.94 = 2.8818,
0 + 0.97 x 2 = 1.94 and 2. GiPH's baseline, the mean of the rewards so far (1, 0.5 and 1), leaves 1.8818, 1.44 and
1.0. Their mean is 1.4406 and their spread (sample standard deviation) 0.440900, so normalised they are 1.000677,
-0.001361 and -0.999317.
"""
import numpy as np
import pytest

pytest.importorskip("dgl")

import torch  # noqa: E402

from carbon_offloading.data.carbon import load_carbon  # noqa: E402
from carbon_offloading.data.latency import load_rtt  # noqa: E402
from carbon_offloading.data.sites import main_setup  # noqa: E402
from carbon_offloading.env.carbon import site_intensity  # noqa: E402
from carbon_offloading.env.platform import build_platform  # noqa: E402
from carbon_offloading.env.timing import schedule  # noqa: E402
from carbon_offloading.experiments.cases import sized  # noqa: E402
from carbon_offloading.methods.giph import agent as agents  # noqa: E402
from carbon_offloading.methods.giph.episode import run  # noqa: E402
from carbon_offloading.methods.giph.graph import EDGE_FEATURES, OptionGraph, node_inputs  # noqa: E402
from carbon_offloading.methods.giph.method import GAMMA, HIDDEN_DIM, OUTPUT_DIM, GiPH  # noqa: E402
from carbon_offloading.methods.heft import priority_order  # noqa: E402
from carbon_offloading.methods.interface import Context  # noqa: E402
from carbon_offloading.methods.whole_job import whole_job  # noqa: E402
from carbon_offloading.workloads import daggen  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def case():
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    job = sized(daggen.generate(10, 900000), "balanced")  # an E0 design-time job, in a training hour
    return job, Context(platform, site_intensity(platform, load_carbon(), 12), 0.008, 1.25, seed=7)


def new(kind, **switches):
    """GiPH's agent or ours, at the same starting weights."""
    torch.manual_seed(0)
    return kind(node_inputs(True), len(EDGE_FEATURES), OUTPUT_DIM, CPU, hidden_dim=HIDDEN_DIM, lr=0.01, gamma=GAMMA,
                **switches)


def after_one_learning_run(agent, case):
    job, context = case
    torch.manual_seed(5)
    run(agent, job, context, "carbon", learn=True, device=CPU)
    return [p.detach().clone() for p in list(agent.embedding.parameters()) + list(agent.policy.parameters())]


def start_graph(case):
    """The graph of the case's starting plan, with staying put blocked, as in a run's first edit."""
    job, context = case
    platform = context.platform
    placement = whole_job(job, platform, context.intensity, context.e_net_kwh_per_gb, context.alpha)
    graph = OptionGraph(job, platform, context.intensity, context.e_net_kwh_per_gb)
    g = graph.graph(placement, schedule(job, platform, placement, priority_order(job, platform)))
    mask = torch.ones(job.n_steps * platform.n_sites)
    mask[torch.as_tensor(np.arange(job.n_steps) * platform.n_sites + placement)] = 0
    return g, graph.options, mask


def spread(agent, g, mask):
    """The entropy of the agent's move probabilities on graph g."""
    with torch.no_grad():
        return float(torch.distributions.Categorical(probs=agent.policy(agent.embedding(g), mask)).entropy())


def test_normalise_by_hand():
    assert agents.normalise(torch.tensor([1.8818, 1.44, 1.0])).tolist() == pytest.approx(
        [1.000677, -0.001361, -0.999317], abs=1e-5)
    assert agents.normalise(torch.zeros(4)).tolist() == [0.0] * 4  # a run whose moves were all refused


def test_with_both_changes_off_the_update_is_giphs_own(case):
    giphs = after_one_learning_run(new(agents.PlacementAgent), case)
    original = new(agents.Agent, normalise_returns=False, entropy_weight=0.0)
    assert all(torch.equal(a, b) for a, b in zip(giphs, after_one_learning_run(original, case)))
    for switches in ({}, {"entropy_weight": 0.0}, {"normalise_returns": False}):  # both changes on, or either alone
        changed = after_one_learning_run(new(agents.Agent, **switches), case)
        assert any(not torch.equal(a, b) for a, b in zip(giphs, changed))


def test_the_wrapper_passes_the_switches_on():
    default = GiPH("carbon").agent
    assert (default.normalise_returns, default.entropy_weight) == (True, agents.ENTROPY_WEIGHT)
    agent = GiPH("carbon", normalise_returns=False, entropy_weight=0.0).agent
    assert (agent.normalise_returns, agent.entropy_weight) == (False, 0.0)


def test_each_move_keeps_the_entropy_of_its_probabilities(case):
    agent = new(agents.Agent)
    drawn = []
    agent.policy.register_forward_hook(
        lambda policy, inputs, probabilities: drawn.append(probabilities.detach().numpy()))
    g, options, mask = start_graph(case)
    for _ in range(3):
        agent.op_dev_selection(g, options, mask)
    assert len(agent.entropies) == 3
    for probabilities, entropy in zip(drawn, agent.entropies):
        p = probabilities[probabilities > 0]  # blocked options have probability 0 and add nothing
        assert len(p) < len(probabilities) and float(entropy) == pytest.approx(-(p * np.log(p)).sum(), rel=1e-5)


def test_the_bonus_spreads_the_probabilities(case):
    agent = new(agents.Agent)
    with torch.no_grad():  # a policy that has narrowed, so the bonus has something to undo
        [m for m in agent.policy.modules() if isinstance(m, torch.nn.Linear)][-1].weight.mul_(20)
    g, options, mask = start_graph(case)
    before = spread(agent, g, mask)
    torch.manual_seed(5)
    for _ in range(10):
        agent.op_dev_selection(g, options, mask)
        agent.saved_rewards.append(0.0)  # no rewards, so only the bonus moves the network
    agent.finish_episode()
    assert spread(agent, g, mask) > before
