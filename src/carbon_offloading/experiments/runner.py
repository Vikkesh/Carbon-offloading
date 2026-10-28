"""Running methods on test cases and scoring their plans (docs/SCOPE.md sections 5.4, 6 and 7).

For each case every method plans with the network-energy value it assumes. The environment times each plan with
HEFT's order and scores its carbon with the value under test; the two values differ only in the wrong-guess
test (E7). Savings are against HEFT's plan for the same case, and every plan is reported as it is.
"""
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Dict, Iterator, List, Sequence

import numpy as np

from ..data.carbon import load_carbon
from ..data.latency import load_rtt
from ..data.sites import main_setup
from ..env.carbon import job_carbon, site_intensity
from ..env.platform import Platform, build_platform
from ..env.timing import schedule
from ..methods.heft import heft, priority_order
from ..methods.interface import Context, Method
from ..methods.registry import METHODS
from .cases import MAIN_SETUP, Case, case_setups


@dataclass(frozen=True)
class Condition:
    alpha: float
    plan_e_net: float  # kWh/GB the methods assume
    score_e_net: float  # kWh/GB the carbon is scored with
    edge_cores: int


def score_case(case: Case, platform: Platform, intensity: np.ndarray, condition: Condition,
               methods: Sequence[Method]) -> List[Dict]:
    """One result row per method for one case."""
    job = case.job
    order = priority_order(job, platform)
    reference = heft(job, platform)
    reference_makespan = schedule(job, platform, reference, order).makespan
    limit = condition.alpha * reference_makespan
    reference_carbon = job_carbon(job, platform, reference, intensity, condition.score_e_net).total
    context = Context(platform, intensity, condition.plan_e_net, condition.alpha, case.seed)
    rows = []
    for method in methods:
        plan = method.predict(job, context)
        makespan = schedule(job, platform, plan.placement, order).makespan
        carbon = job_carbon(job, platform, plan.placement, intensity, condition.score_e_net).total
        rows.append(dict(
            test_set=case.test_set, position=case.position, hour=case.hour, job_type=case.job_type,
            source=case.source, setup=case.setup, method=method.name,
            carbon_g=carbon, heft_carbon_g=reference_carbon, saving=1 - carbon / reference_carbon,
            makespan_s=makespan, heft_makespan_s=reference_makespan, within_allowance=makespan <= limit,
            **plan.notes))
    return rows


_worker: Dict = {}


def _start_worker(method_names: Sequence[str], condition: Condition) -> None:
    _worker.update(trace=load_carbon(), rtt=load_rtt(), condition=condition, platforms={}, setups=[],
                   methods=[METHODS[name]() for name in method_names])


def _platform(setup: int) -> Platform:
    if setup not in _worker["platforms"]:
        if setup == MAIN_SETUP:
            sites = main_setup()
        else:
            if not _worker["setups"]:
                _worker["setups"] = case_setups(_worker["trace"])
            sites = _worker["setups"][setup]
        _worker["platforms"][setup] = build_platform(sites, _worker["rtt"], _worker["condition"].edge_cores)
    return _worker["platforms"][setup]


def _score(case: Case) -> List[Dict]:
    platform = _platform(case.setup)
    return score_case(case, platform, site_intensity(platform, _worker["trace"], case.hour), _worker["condition"],
                      _worker["methods"])


def run(cases: Sequence[Case], method_names: Sequence[str], condition: Condition,
        workers: int) -> Iterator[List[Dict]]:
    """Each case's result rows, in case order, from `workers` processes."""
    with Pool(workers, initializer=_start_worker, initargs=(method_names, condition)) as pool:
        yield from pool.imap(_score, cases, chunksize=4)
