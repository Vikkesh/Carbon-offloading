"""Training GiPH on the training mix and checking it on the validation slice (docs/SCOPE.md 6.2 change 4, section 7).

As in GiPH's own loop (experiment.py, train), every run on a training job ends with one policy update, and at
regular intervals the model is saved and run on fixed validation cases without learning (GiPH: every 5 runs, on
20 cases). Each validation case gets one run, seeded with its position in the slice, so checks are comparable.
The model kept is the check with the highest mean gain over the starting plan, and training stops once a number
of checks in a row bring no new best. Seed 0 is trained at several learning rates, and each model's other seeds
at the rate whose kept check gained most (approved 2026-11-01).
"""
import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch

from ...data.carbon import CarbonTrace
from ...data.latency import RttTable
from ...env.carbon import site_intensity
from ...env.platform import build_platform
from ...experiments.training_cases import Draw
from ...workloads.job import Job
from ..interface import Context
from .episode import run
from .method import GiPH


def run_name(objective: str, learning_rate: float, seed: int, carbon_change: bool = True) -> str:
    """The folder one training's results go to."""
    return "{}-lr{}-seed{}{}".format(objective, learning_rate, seed, "" if carbon_change else "-without-carbon-change")


def best_rate(gains: Dict[float, float]) -> float:
    """The learning rate whose kept check has the highest mean gain; ties go to the lower rate."""
    return max(sorted(gains), key=lambda rate: gains[rate])


def case_of(draw: Draw, trace: CarbonTrace, rtt: RttTable, seed: int) -> Tuple[Job, Context]:
    """The draw's job, and what GiPH may know about it."""
    platform = build_platform(draw.sites, rtt, draw.edge_cores)
    return draw.job, Context(platform, site_intensity(platform, trace, draw.hour), draw.e_net_kwh_per_gb, draw.alpha,
                             seed)


def validate(giph: GiPH, cases: Sequence[Tuple[Job, Context]]) -> Dict[str, float]:
    """One run per case without learning. Points are of HEFT's carbon (of HEFT's makespan for the twin): the
    median saving of the best plan against HEFT's, and how many points it gained over the starting plan."""
    clock = time.perf_counter()
    saving, gain = [], []
    with torch.random.fork_rng(devices=[giph.device] if giph.device.type == "cuda" else []):
        for job, context in cases:
            torch.manual_seed(context.seed)
            result = run(giph.agent, job, context, giph.objective, learn=False, device=giph.device,
                         carbon_change=giph.carbon_change)
            saving.append(100 * (1 - result.value / result.reference))
            gain.append(100 * (result.start - result.value) / result.reference)
    return {"median_saving": float(np.median(saving)), "mean_gain": float(np.mean(gain)),
            "improved": float(np.mean(np.array(gain) > 0)), "validation_seconds": time.perf_counter() - clock}


def train(giph: GiPH, draws: Iterator[Draw], validation: Sequence[Draw], trace: CarbonTrace, rtt: RttTable,
          runs: int, check_every: int, patience: int, out: Path) -> Dict:
    """Up to `runs` training runs. The model is saved and checked before the first and after every `check_every`;
    training stops once `patience` checks in a row bring no higher mean gain. Writes out/log.jsonl (one line per
    training run and per check) and out/checkpoints/run_<n>.pt; returns the best check and the runs made."""
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    cases: List[Tuple[Job, Context]] = [case_of(draw, trace, rtt, seed=i) for i, draw in enumerate(validation)]
    best: Dict = {}
    since_best = 0
    with open(out / "log.jsonl", "w") as log:
        def check(done: int) -> None:
            nonlocal best, since_best
            giph.save(out / "checkpoints" / "run_{}.pt".format(done))
            result = dict(run=done, **validate(giph, cases))
            if not best or result["mean_gain"] > best["mean_gain"]:
                best, since_best = result, 0
            else:
                since_best += 1
            log.write(json.dumps(dict(result, best=best["run"] == done)) + "\n")
            log.flush()

        check(0)
        done = 0
        while done < runs and since_best < patience:
            done += 1
            draw = next(draws)
            job, context = case_of(draw, trace, rtt, seed=done)
            clock = time.perf_counter()
            result, = giph.train([(job, context)])
            log.write(json.dumps({
                "run": done, "seconds": time.perf_counter() - clock, "source": draw.source, "steps": job.n_steps,
                "job_type": draw.job_type, "hour": draw.hour, "sites": [site.name for site in draw.sites],
                "edge_cores": draw.edge_cores, "e_net": draw.e_net_kwh_per_gb, "alpha": draw.alpha,
                "refused": result.refused, "gain": 100 * (result.start - result.value) / result.reference}) + "\n")
            if done % check_every == 0:
                check(done)
    return {"best": best, "runs": done}
