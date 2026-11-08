"""Running methods on test cases and scoring their plans (docs/SCOPE.md sections 5.4, 6 and 7).

For each case every method plans with the condition's network-energy value, and the environment times each plan
with HEFT's order and scores its carbon with the same value. Savings are against HEFT's plan for the same case,
and every plan is reported as it is, with the seconds the method took to plan (GiPH's come with its stored plans,
as it plans in its own environment). Each saving is also split between the steps on and off HEFT's critical path
(SCOPE.md 5.4, "Saving split by step").
"""
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..data.carbon import load_carbon
from ..data.latency import load_rtt
from ..env.carbon import job_carbon, saving_by_step, site_intensity
from ..env.platform import Platform, build_platform
from ..env.slack import critical_steps
from ..env.timing import schedule
from ..methods.heft import heft, priority_order
from ..methods.interface import Context, Method
from ..methods.registry import METHODS
from .cases import MAIN_SETUP, Case, case_setups, case_sites


@dataclass(frozen=True)
class Condition:
    alpha: float
    e_net: float  # kWh/GB, which methods plan with and carbon is scored with
    edge_cores: int
    removed_zones: Tuple[str, ...] = ()  # zones whose sites the setups go without (E6a)
    setup_size: Optional[int] = None  # edge sites and cloud regions per random setup, if not the main setup's (E9)


def score_case(case: Case, platform: Platform, intensity: np.ndarray, condition: Condition,
               methods: Sequence[Method]) -> List[Dict]:
    """One result row per method for one case."""
    job = case.job
    order = priority_order(job, platform)
    reference = heft(job, platform)
    reference_timing = schedule(job, platform, reference, order)
    reference_makespan = reference_timing.makespan
    critical = critical_steps(job, platform, reference, reference_timing)
    limit = condition.alpha * reference_makespan
    reference_carbon = job_carbon(job, platform, reference, intensity, condition.e_net).total
    context = Context(platform, intensity, condition.e_net, condition.alpha, case.seed)
    rows = []
    for method in methods:
        clock = time.perf_counter()
        plan = method.predict(job, context)
        seconds = time.perf_counter() - clock
        makespan = schedule(job, platform, plan.placement, order).makespan
        carbon = job_carbon(job, platform, plan.placement, intensity, condition.e_net).total
        share = saving_by_step(job, platform, reference, plan.placement, intensity, condition.e_net)
        row = dict(
            test_set=case.test_set, position=case.position, hour=case.hour, job_type=case.job_type,
            source=case.source, setup=case.setup, method=method.name,
            carbon_g=carbon, heft_carbon_g=reference_carbon, saving=1 - carbon / reference_carbon,
            saving_critical=share[critical].sum() / reference_carbon,
            saving_off_critical=share[~critical].sum() / reference_carbon,
            makespan_s=makespan, heft_makespan_s=reference_makespan, within_allowance=makespan <= limit,
            seconds=seconds)
        row.update(plan.notes)
        rows.append(row)
    return rows


_worker: Dict = {}


def _start_worker(method_names: Sequence[str], condition: Condition, plans: Path) -> None:
    methods = [METHODS[name]() for name in method_names]
    for method in methods:
        method.load(plans / "{}.jsonl".format(method.name))  # only methods with stored plans read anything
    _worker.update(trace=load_carbon(), rtt=load_rtt(), condition=condition, platforms={}, setups=[], methods=methods)


def _platform(case: Case) -> Platform:
    if case.setup not in _worker["platforms"]:
        if case.setup != MAIN_SETUP and not _worker["setups"]:
            _worker["setups"] = case_setups(_worker["trace"], _worker["condition"].setup_size)
        condition = _worker["condition"]
        _worker["platforms"][case.setup] = build_platform(case_sites(case, _worker["setups"], condition.removed_zones),
                                                          _worker["rtt"], condition.edge_cores)
    return _worker["platforms"][case.setup]


def _score(case: Case) -> List[Dict]:
    platform = _platform(case)
    return score_case(case, platform, site_intensity(platform, _worker["trace"], case.hour), _worker["condition"],
                      _worker["methods"])


def run(cases: Sequence[Case], method_names: Sequence[str], condition: Condition, workers: int,
        plans: Path) -> Iterator[List[Dict]]:
    """Each case's result rows, in case order, from `workers` processes; stored plans are read from `plans`."""
    with Pool(workers, initializer=_start_worker, initargs=(method_names, condition, plans)) as pool:
        yield from pool.imap(_score, cases, chunksize=4)
