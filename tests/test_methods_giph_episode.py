"""Checks for GiPH's run loop and its method wrapper (SCOPE.md 6.2). Run in GiPH's environment.

On the fork job with two clouds (toy.py) at 0.008 kWh/GB: HEFT puts every step on X (5.2 s, 2.3077 mg), so the
allowance is 1.25 x 5.2 = 6.5 s, and the whole-job plan puts every step on clean Y (6.0 s, 0.4326 mg). Moving step 0
to the device takes 25 s, step 1 43.5 s and step 2 23.5 s, so those moves break the allowance.
"""
import numpy as np
import pytest

pytest.importorskip("dgl")

import torch  # noqa: E402

from carbon_offloading.data.carbon import load_carbon  # noqa: E402
from carbon_offloading.data.latency import load_rtt  # noqa: E402
from carbon_offloading.data.sites import main_setup  # noqa: E402
from carbon_offloading.env.carbon import job_carbon, site_intensity  # noqa: E402
from carbon_offloading.env.platform import build_platform  # noqa: E402
from carbon_offloading.env.timing import schedule  # noqa: E402
from carbon_offloading.experiments.cases import sized  # noqa: E402
from carbon_offloading.methods.giph.episode import run  # noqa: E402
from carbon_offloading.methods.giph.method import GiPH, InvalidNumbers  # noqa: E402
from carbon_offloading.methods.heft import heft, priority_order  # noqa: E402
from carbon_offloading.methods.interface import Context  # noqa: E402
from carbon_offloading.methods.whole_job import whole_job  # noqa: E402
from carbon_offloading.workloads import daggen  # noqa: E402
from carbon_offloading.workloads.job import Job  # noqa: E402
from toy import DIRTY_X, FORK, TWO_CLOUDS  # noqa: E402

CONTEXT = Context(TWO_CLOUDS, DIRTY_X, 0.008, 1.25, seed=0)
CPU = torch.device("cpu")


class Scripted:
    """Stands in for GiPH's agent: draws the given moves and keeps what the run hands it."""

    def __init__(self, moves):
        self.moves, self.saved_rewards, self.masks, self.rewards = list(moves), [], [], None

    def op_dev_selection(self, g, options, mask):
        self.masks.append(set(np.flatnonzero(mask.numpy() == 0)))
        return self.moves.pop(0)

    def finish_episode(self, update_network, use_baseline):
        self.rewards, self.updated = list(self.saved_rewards), update_network
        self.saved_rewards.clear()


def carbon(placement):
    return job_carbon(FORK, TWO_CLOUDS, np.array(placement), DIRTY_X, 0.008).total


# Option node step * 3 + site. Edit 0: step 0 to the device (refused). Edit 1: step 1 to X. Edit 2: step 0 to X.
# Edit 3: step 2 to X, reaching HEFT's plan. Edits 4 and 5: steps 1 and 2 to the device (refused).
MOVES = [(0, 0), (1, 1), (0, 1), (2, 1), (1, 0), (2, 0)]


def test_refused_moves_rewards_and_the_best_plan():
    agent = Scripted(MOVES)
    result = run(agent, FORK, CONTEXT, "carbon", learn=True, device=CPU)
    assert result.refused == 3
    assert [agent.rewards[i] for i in (0, 4, 5)] == [0.0, 0.0, 0.0]
    # rewards add up to the points of HEFT's carbon gained over the start: (0.4326 - 2.3077) / 2.3077 mg
    assert sum(agent.rewards) == pytest.approx(100 * (carbon([2, 2, 2]) - carbon([1, 1, 1])) / carbon([1, 1, 1]))
    assert agent.rewards[1] == pytest.approx(100 * (carbon([2, 2, 2]) - carbon([2, 1, 2])) / carbon([1, 1, 1]))
    assert list(result.placement) == [2, 2, 2] and result.value == pytest.approx(carbon([2, 2, 2]))
    assert agent.updated


def test_blocked_options_follow_giph():
    agent = Scripted(MOVES)
    run(agent, FORK, CONTEXT, "carbon", learn=False, device=CPU)
    assert agent.masks[0] == {2, 5, 8}  # every step's current option (all on Y)
    assert agent.masks[1] == {0, 1, 2, 5, 8}  # and the step drawn last, even though its move was refused
    assert agent.masks[3] == {0, 1, 2, 4, 8}  # edit n = 3 is the last refresh: plan [1, 1, 2], step 0 drawn last
    assert agent.masks[4] == agent.masks[5] == agent.masks[3]  # kept as it was, though the plan has moved on


def test_twin_rewards_makespan_in_points_of_heft():
    agent = Scripted(MOVES)
    run(agent, FORK, CONTEXT, "makespan", learn=False, device=CPU)
    heft_makespan = schedule(FORK, TWO_CLOUDS, np.array([1, 1, 1]), [0, 1, 2]).makespan
    assert sum(agent.rewards) == pytest.approx(100 * (6.0 - heft_makespan) / heft_makespan)  # from 6.0 s to 5.2 s


def test_finish_steps_move_only_with_their_start_step():
    # a service (steps 0 and 2) calling another (step 1); its finish step's options (6-8) are never offered
    job = Job(work=np.array([1.0, 2.0, 1.0]), input_bytes=np.array([10.0, 0.0, 0.0]),
              output_bytes=np.array([0.0, 0.0, 20.0]), edges=((0, 1, 10.0), (1, 2, 10.0)), pairs=((0, 2),))
    agent = Scripted([(0, 1), (1, 1), (0, 2), (1, 2), (0, 1), (1, 1)])
    result = run(agent, job, CONTEXT, "carbon", learn=False, device=CPU)  # schedule() rejects split pairs
    assert all({6, 7, 8} <= mask for mask in agent.masks)
    assert result.placement[0] == result.placement[2]


@pytest.fixture(scope="module")
def main_case():
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    job = sized(daggen.generate(10, 900000), "balanced")  # an E0 design-time job, in a training hour
    return job, Context(platform, site_intensity(platform, load_carbon(), 12), 0.008, 1.25, seed=7)


def test_giph_plans_within_the_allowance_and_never_above_the_whole_job_plan(main_case):
    job, context = main_case
    torch.manual_seed(0)
    plan = GiPH("carbon").predict(job, context)
    order = priority_order(job, context.platform)
    limit = 1.25 * schedule(job, context.platform, heft(job, context.platform), order).makespan
    assert schedule(job, context.platform, plan.placement, order).makespan <= limit
    start = whole_job(job, context.platform, context.intensity, 0.008, 1.25)
    assert (job_carbon(job, context.platform, plan.placement, context.intensity, 0.008).total
            <= job_carbon(job, context.platform, start, context.intensity, 0.008).total)


def test_predict_repeats_and_learning_changes_the_policy(main_case, tmp_path):
    job, context = main_case
    torch.manual_seed(0)
    giph = GiPH("carbon")
    first = giph.predict(job, context).placement
    assert list(giph.predict(job, context).placement) == list(first)  # seeded from the case
    giph.save(tmp_path / "model.pt")
    before = [p.detach().clone() for p in giph.agent.policy.parameters()]
    giph.train([(job, context)])
    assert any(not torch.equal(a, b) for a, b in zip(before, giph.agent.policy.parameters()))
    giph.load(tmp_path / "model.pt")
    assert all(torch.equal(a, b) for a, b in zip(before, giph.agent.policy.parameters()))


def test_debugging_mode_is_off_and_invalid_networks_are_not_saved(tmp_path):
    giph = GiPH("carbon")
    assert not torch.is_anomaly_enabled()
    with torch.no_grad():
        next(giph.agent.policy.parameters())[0] = float("nan")
    with pytest.raises(ValueError):
        giph.save(tmp_path / "model.pt")


def test_comparison_model_runs_without_the_input_and_models_dont_mix(main_case, tmp_path):
    job, context = main_case
    torch.manual_seed(0)
    without = GiPH("carbon", carbon_change=False)
    assert without.train([(job, context)])[0].refused >= 0
    without.save(tmp_path / "without.pt")
    with pytest.raises(ValueError):
        GiPH("carbon").load(tmp_path / "without.pt")


def test_invalid_probabilities_stop_before_a_move_is_drawn(main_case):
    job, context = main_case
    giph = GiPH("carbon")
    with torch.no_grad():
        next(giph.agent.policy.parameters())[0] = float("nan")
    with pytest.raises(InvalidNumbers, match="probabilities"):
        giph.predict(job, context)


def test_an_update_that_leaves_an_invalid_number_stops_training(main_case):
    job, context = main_case
    torch.manual_seed(0)
    giph = GiPH("carbon")
    step = giph.agent.optim.step

    def overflowing_step():  # stands in for an update whose numbers overflow
        step()
        with torch.no_grad():
            next(giph.agent.policy.parameters())[0] = float("inf")

    giph.agent.optim.step = overflowing_step
    with pytest.raises(InvalidNumbers, match="update"):
        giph.train([(job, context)])


def test_the_first_two_of_ten_runs_are_the_test_procedures_two(main_case):
    job, context = main_case
    giph = GiPH("carbon")
    ten, two = giph.runs(job, context, 10), giph.runs(job, context, 2)
    assert all(np.array_equal(a.placement, b.placement) and a.value == b.value for a, b in zip(two, ten[:2]))
    best_of_two = min(ten[:2], key=lambda result: result.value)
    assert list(giph.predict(job, context).placement) == list(best_of_two.placement)
    drawn = []
    select = giph.agent.op_dev_selection
    giph.agent.op_dev_selection = lambda g, options, mask: drawn.append(select(g, options, mask)) or drawn[-1]
    giph.runs(job, context, 2)
    edits = 2 * job.n_steps
    assert len(drawn) == 2 * edits and drawn[:edits] != drawn[edits:]  # seeded once, so run 2 draws its own moves
