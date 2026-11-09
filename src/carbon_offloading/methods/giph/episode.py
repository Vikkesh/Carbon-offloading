"""One GiPH run on one job: GiPH's edit loop (experiment.py, run_episodes) with our changes (docs/SCOPE.md 6.2).

As in GiPH: a run makes 2 edits per step, each moving one step to one site, drawn at random from the policy's
probabilities. An edit can't leave a step where it is or move the step drawn last; these blocked options are
refreshed only for the first n + 1 edits of a run with n steps, and kept as they were after that. The policy is
updated once, at the end of the run (REINFORCE with GiPH's baseline).
Our changes: the run starts from the whole-job plan (change 6). Each edit's reward is the carbon it saved, in
points of HEFT's carbon for the job and hour, or for the carbon-blind twin the makespan it saved, in points of
HEFT's makespan (change 1, SCOPE.md 5.4). A drawn move that would break the latency allowance is refused: the plan
stays, the edit is used up and the reward is 0 (change 2). A paired service's finish step moves only with its
start step (change 5). The result is the best plan seen, the starting plan included (change 6).
"""
from dataclasses import dataclass

import numpy as np
import torch

from ...env.carbon import job_carbon
from ...env.timing import Timing, schedule
from ...workloads.job import Job
from ..heft import heft, priority_order
from ..interface import Context
from ..whole_job import whole_job
from .graph import OptionGraph

EDITS_PER_STEP = 2  # GiPH's samples_to_ops_ratio (main.py)
OBJECTIVES = ("carbon", "makespan")  # GiPH-carbon and its carbon-blind twin


@dataclass(frozen=True)
class Run:
    placement: np.ndarray  # the best plan seen, the starting plan included
    value: float  # its carbon in grams, or for the twin its makespan in seconds
    start: float  # the same for the starting plan
    reference: float  # and for HEFT's plan
    refused: int  # drawn moves refused because they would break the allowance


def run(agent, job: Job, context: Context, objective: str, learn: bool, device: torch.device,
        carbon_change: bool = True) -> Run:
    """One run of `agent` (GiPH's PlacementAgent, agent.py) on one job; with `learn`, the policy is updated at the end.
    `carbon_change` False leaves out the carbon "what if" input (the one comparison training)."""
    platform = context.platform
    order = priority_order(job, platform)

    def measure(placement: np.ndarray, timing: Timing) -> float:
        if objective == "carbon":
            return job_carbon(job, platform, placement, context.intensity, context.e_net_kwh_per_gb).total
        return timing.makespan

    reference_plan = heft(job, platform)
    reference_timing = schedule(job, platform, reference_plan, order)
    deadline = context.alpha * reference_timing.makespan
    reference = measure(reference_plan, reference_timing)
    placement = whole_job(job, platform, context.intensity, context.e_net_kwh_per_gb, context.alpha)
    timing = schedule(job, platform, placement, order)
    start = value = measure(placement, timing)
    best, best_value, refused = placement, value, 0

    graph = OptionGraph(job, platform, context.intensity, context.e_net_kwh_per_gb, carbon_change)
    n, s = job.n_steps, platform.n_sites
    finish_of = dict(job.pairs)
    mask = torch.ones(n * s, device=device)
    last = None
    with torch.set_grad_enabled(learn):
        for edit in range(EDITS_PER_STEP * n):
            g = graph.graph(placement, timing).to(device)
            if edit <= n:
                mask[:] = 1
                mask[torch.as_tensor(np.arange(n) * s + placement, device=device)] = 0  # staying put
                if last is not None:
                    mask[last * s:(last + 1) * s] = 0  # the step drawn last
                for finish in finish_of.values():
                    mask[finish * s:(finish + 1) * s] = 0
            step, site = agent.op_dev_selection(g, graph.options, mask)
            last = step
            trial = placement.copy()
            trial[[step, finish_of[step]] if step in finish_of else [step]] = site
            trial_timing = schedule(job, platform, trial, order)
            if trial_timing.makespan > deadline:
                refused += 1
                reward = 0.0
            else:
                trial_value = measure(trial, trial_timing)
                reward = 100 * (value - trial_value) / reference
                placement, timing, value = trial, trial_timing, trial_value
                if value < best_value:
                    best, best_value = placement, value
            agent.saved_rewards.append(reward)
        agent.finish_episode(update_network=learn, use_baseline=True)
    return Run(placement=best, value=best_value, start=start, reference=reference, refused=refused)
