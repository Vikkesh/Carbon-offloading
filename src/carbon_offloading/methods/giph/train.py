"""Training GiPH on the training mix and checking it on the validation slice (docs/SCOPE.md 6.2 change 4, section 7).

As in GiPH's own loop (experiment.py, train), every run on a training job ends with one policy update, and at
regular intervals the model is saved and run on fixed validation cases without learning (GiPH: every 5 runs, on
20 cases). Each validation case gets one run, seeded with its position in the slice, so checks are comparable.
The model kept is the check with the highest mean gain over the starting plan, and training stops once a number
of checks in a row bring no new best, or at the first invalid number in GiPH's move probabilities or network
(approved 2026-11-09), keeping its best check so far; nothing after it is saved. Seed 0 is trained at several
learning rates, and each model's other seeds at the rate whose kept check gained most (approved 2026-11-01).

A training can be stopped at any point, for example by switching the laptop off, and carry on exactly (approved
2026-11-09). After the first check and every `resume_every` runs, it saves to out/resume.pt everything it needs
to carry on: the network, Adam's state, the random-number states and its progress. This is ported from the old
TAMPO repo's _save_checkpoint and load (algorithms/rl/tampo.py, Apache-2.0), as SCOPE.md section 9 planned.
Carrying on puts those back, replays the training draws up to the saved run and drops the log lines after it, so
the training ends as if it had never stopped. This holds on the CPU, where GiPH runs.
"""
import json
import os
import random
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
from .method import GiPH, InvalidNumbers

RESUME_FILE = "resume.pt"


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


def save_progress(path: Path, giph: GiPH, progress: Dict) -> None:
    """Saves the network, Adam's state, the random-number states (Python's, NumPy's and PyTorch's) and `progress`.
    The save is written under a temporary name and everything written so far is flushed to disk before it is
    swapped in, so a shutdown leaves the last save whole, with the log and checkpoints at least as far on."""
    agent = giph.agent
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"embedding": agent.embedding.state_dict(), "policy": agent.policy.state_dict(),
                "optimiser": agent.optim.state_dict(), "progress": progress,
                "random": {"python": random.getstate(), "numpy": np.random.get_state(),
                           "torch": torch.get_rng_state()}}, temporary)
    os.sync()
    os.replace(temporary, path)


def load_progress(path: Path, giph: GiPH) -> Tuple[Dict, Dict]:
    """Puts the saved network and Adam's state back into `giph`. Returns the progress, and the random-number
    states, which are put back only when training carries on, as in TAMPO."""
    saved = torch.load(path)
    giph.agent.embedding.load_state_dict(saved["embedding"])
    giph.agent.policy.load_state_dict(saved["policy"])
    giph.agent.optim.load_state_dict(saved["optimiser"])
    return saved["progress"], saved["random"]


def restore_random(states: Dict) -> None:
    """Puts back the random-number states that save_progress saved."""
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])


def keep_log(path: Path, done: int) -> None:
    """Keeps the log's lines up to run `done`, also dropping a last line that a shutdown cut off mid-write."""
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(line for line in lines if json.loads(line)["run"] <= done))
    os.replace(temporary, path)


def train(giph: GiPH, draws: Iterator[Draw], validation: Sequence[Draw], trace: CarbonTrace, rtt: RttTable,
          runs: int, check_every: int, patience: int, resume_every: int, out: Path, settings: Dict,
          session: Dict) -> Dict:
    """Up to `runs` training runs. The model is saved and checked before the first and after every `check_every`;
    training stops once `patience` checks in a row bring no higher mean gain, or at GiPH's first invalid number.
    Writes out/log.jsonl (one line per training run and per check, and a last line if numbers went invalid) and
    out/checkpoints/run_<n>.pt. If out/resume.pt is there, training carries on from it, provided it was saved with
    the same `settings`. `session` (when this part started, the code version) is kept with the run it started from
    and its seconds. Returns the best check, the runs made, where numbers went invalid (or None) and the sessions."""
    if check_every % resume_every:
        raise ValueError("every check must fall on a save")
    clock = time.perf_counter()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    cases: List[Tuple[Job, Context]] = [case_of(draw, trace, rtt, seed=i) for i, draw in enumerate(validation)]
    log_path, resume_path = out / "log.jsonl", out / RESUME_FILE
    fresh = not resume_path.exists()
    if fresh:
        progress = {"settings": settings, "done": 0, "best": {}, "since_best": 0, "sessions": []}
        log_path.write_text("")
    else:
        progress, states = load_progress(resume_path, giph)
        changed = sorted(key for key in set(settings) | set(progress["settings"])
                         if settings.get(key) != progress["settings"].get(key))
        if changed:
            raise ValueError("{} was saved with other settings: {}".format(resume_path, ", ".join(changed)))
        keep_log(log_path, progress["done"])
        for _ in range(progress["done"]):
            next(draws)
        restore_random(states)
    progress["sessions"].append(dict(session, from_run=progress["done"], seconds=0.0))

    with open(log_path, "a") as log:
        stage = "the first check"

        def check() -> None:
            done = progress["done"]
            giph.save(out / "checkpoints" / "run_{}.pt".format(done))
            result = dict(run=done, **validate(giph, cases))
            if not progress["best"] or result["mean_gain"] > progress["best"]["mean_gain"]:
                progress["best"], progress["since_best"] = result, 0
            else:
                progress["since_best"] += 1
            log.write(json.dumps(dict(result, best=progress["best"]["run"] == done)) + "\n")

        def save() -> None:
            log.flush()
            progress["sessions"][-1]["seconds"] = time.perf_counter() - clock
            save_progress(resume_path, giph, progress)

        try:
            if fresh:
                check()
                save()
            while progress["done"] < runs and progress["since_best"] < patience:
                progress["done"] += 1
                done = progress["done"]
                stage = "a training run"
                draw = next(draws)
                job, context = case_of(draw, trace, rtt, seed=done)
                started = time.perf_counter()
                result, = giph.train([(job, context)])
                log.write(json.dumps({
                    "run": done, "seconds": time.perf_counter() - started, "source": draw.source,
                    "steps": job.n_steps, "job_type": draw.job_type, "hour": draw.hour,
                    "sites": [site.name for site in draw.sites], "edge_cores": draw.edge_cores,
                    "e_net": draw.e_net_kwh_per_gb, "alpha": draw.alpha, "refused": result.refused,
                    "gain": 100 * (result.start - result.value) / result.reference}) + "\n")
                if done % check_every == 0:
                    stage = "a check"
                    check()
                if done % resume_every == 0:
                    save()
        except InvalidNumbers as error:
            progress["invalid_numbers"] = {"run": progress["done"], "during": stage, "in": str(error)}
            log.write(json.dumps({"run": progress["done"], "invalid_numbers": progress["invalid_numbers"]}) + "\n")
    progress["sessions"][-1]["seconds"] = time.perf_counter() - clock
    return {"best": progress["best"], "runs": progress["done"], "invalid_numbers": progress.get("invalid_numbers"),
            "sessions": progress["sessions"]}
