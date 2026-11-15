"""C4: the share of the optimum's saving that the steps passing the practical rule carry (docs/SCOPE.md 5.4, "The
rule's share of the optimum's saving").

A step the optimum moved, from its site h in HEFT's plan to x, passes the rule when (1) its slack in HEFT's plan
against the latency allowance is larger than the round trip between h and x, and (2) its compute-to-data ratio, its
compute seconds at a server core's speed per byte on its arrows (the user's input and result left out), is above
rho*; a step without arrows passes (2). rho* is one number: the median over the test hours of the break-even ratio
for moving a step alone from the London edge site to its best other server, 1 / E0's break-even data rate (E0
check A). The optimum's saving is split between steps (SCOPE.md 5.4, "Saving split by step"), and R is the mean over
cases of the passing steps' shares divided by the mean over cases of the optimum's saving, both as fractions of each
case's HEFT carbon, as for C3's share.
"""
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from ..data.carbon import CarbonTrace
from ..data.sites import Site
from ..env.carbon import job_carbon, saving_by_step
from ..env.platform import Platform
from ..env.slack import slack
from ..env.timing import Timing, schedule
from ..experiments.cases import Case
from ..experiments.e0 import break_even, data_per_compute_second
from ..methods.heft import heft, priority_order
from ..workloads.job import Job


def break_even_ratio(home: Site, destinations: Sequence[Site], trace: CarbonTrace, selected: np.ndarray,
                     e_net_kwh_per_gb: float) -> np.ndarray:
    """Per selected hour: the compute seconds per byte above which moving a step alone from home to its best
    destination saves carbon; +inf in an hour with no cleaner destination, 0 if moving data is free."""
    limit = break_even(home, destinations, trace, selected, e_net_kwh_per_gb)
    with np.errstate(divide="ignore"):
        return np.where(limit > 0, 1 / limit, np.inf)


def compute_per_byte(job: Job) -> np.ndarray:
    """Per step: compute seconds at a server core's speed per byte on its incoming and outgoing arrows; +inf for a
    step without arrows."""
    with np.errstate(divide="ignore"):
        return 1 / data_per_compute_second(job)


def rule_tests(job: Job, platform: Platform, reference: np.ndarray, timing: Timing, allowance: float,
               placement: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per step of `reference` (HEFT's plan, timed by `timing`) that `placement` moves: whether it passes the time
    test and the carbon test. Steps that don't move pass neither."""
    moved = placement != reference
    round_trip = 2 * platform.half_rtt_s[reference, placement]
    ratio = compute_per_byte(job)
    time_ok = moved & (slack(job, platform, reference, timing, allowance) > round_trip)
    carbon_ok = moved & ((ratio > rho) | np.isinf(ratio))
    return time_ok, carbon_ok


def case_row(case: Case, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float, alpha: float,
             placement: np.ndarray, rho: float) -> Dict:
    """One case: the optimum's saving and the passing steps' shares of it, as fractions of HEFT's carbon, and how
    many of the steps it moved pass each test."""
    job = case.job
    reference = heft(job, platform)
    timing = schedule(job, platform, reference, priority_order(job, platform))
    time_ok, carbon_ok = rule_tests(job, platform, reference, timing, alpha * timing.makespan, placement, rho)
    share = saving_by_step(job, platform, reference, placement, intensity, e_net_kwh_per_gb)
    heft_carbon = job_carbon(job, platform, reference, intensity, e_net_kwh_per_gb).total
    return dict(test_set=case.test_set, position=case.position, job_type=case.job_type, setup=case.setup,
                optimum_saving=share.sum() / heft_carbon, rule_saving=share[time_ok & carbon_ok].sum() / heft_carbon,
                moved=int((placement != reference).sum()), time_test=int(time_ok.sum()),
                carbon_test=int(carbon_ok.sum()), both=int((time_ok & carbon_ok).sum()))


def rule_share(rows: pd.DataFrame) -> pd.DataFrame:
    """Per test set and job type (also all pooled): the cases, the steps the optimum moved and how many pass each
    test, the mean saving of the optimum and of the passing steps, and R, the second as a share of the first."""
    out = []
    for keys, group in pd.concat([rows, rows.assign(job_type="all")]).groupby(["test_set", "job_type"]):
        optimum, rule = group["optimum_saving"].mean(), group["rule_saving"].mean()
        out.append(dict(zip(["test_set", "job_type"], keys), cases=len(group), moved=int(group["moved"].sum()),
                        time_test=int(group["time_test"].sum()), carbon_test=int(group["carbon_test"].sum()),
                        both=int(group["both"].sum()), mean_optimum_saving=optimum, mean_rule_saving=rule,
                        rule_share=rule / optimum if optimum else float("nan")))
    return pd.DataFrame(out)
