"""C2: the network energy above which moving a step on its own raises carbon (docs/SCOPE.md 5.4, "Break-even
network energy").

E0 check A's inequality (SCOPE.md 5.4) solved for the network energy. Moving a step alone from the user's own edge
site to its best other server saves carbon exactly when e_net < e* = K(t) / r, where r is the step's bytes per
compute second and K(t) is E0's break-even data rate at 1 kWh/GB in the case's hour t, as that break-even scales
as 1 / e_net. A call's start and finish steps count as one step, as they always share a site, so the arrows
between them stay on it. A step without arrows has e* = +inf, and in an hour with no cleaner server every step has
e* = -inf.
"""
from typing import List, Sequence

import numpy as np
import pandas as pd

from ..data.carbon import CarbonTrace
from ..data.sites import Site
from ..experiments.cases import Case
from ..experiments.e0 import break_even
from ..parameters import SERVER_OPS_PER_S
from ..workloads.job import Job

QUARTILES = (0.25, 0.5, 0.75)


def moving_units(job: Job) -> List[List[int]]:
    """The job's steps as they move: each call's start and finish steps together, every other step alone."""
    finish_of = dict(job.pairs)
    finishes = set(finish_of.values())
    return [[step, finish_of[step]] if step in finish_of else [step]
            for step in range(job.n_steps) if step not in finishes]


def data_per_compute_second(job: Job) -> np.ndarray:
    """Per moving unit: bytes on the arrows between it and the rest of the job, per second of its compute time.

    The user's input and output are left out, as in E0 check A: they travel whether or not the unit moves."""
    units = moving_units(job)
    unit_of = {step: i for i, unit in enumerate(units) for step in unit}
    moved = np.zeros(len(units))
    for parent, child, size in job.edges:
        if unit_of[parent] != unit_of[child]:
            moved[unit_of[parent]] += size
            moved[unit_of[child]] += size
    return moved / (np.array([job.work[unit].sum() for unit in units]) / SERVER_OPS_PER_S)


def break_even_network_energy(cases: Sequence[Case], home: Site, destinations: Sequence[Site],
                              trace: CarbonTrace) -> pd.DataFrame:
    """One row per case and moving unit: the case's test set and job type, whether the unit has arrows, and its
    e* in kWh/GB."""
    per_hour = break_even(home, destinations, trace, np.ones(len(trace.hours), dtype=bool), 1.0)
    test_sets, job_types, arrows, values = [], [], [], []
    for case in cases:
        rates, limit = data_per_compute_second(case.job), per_hour[case.hour]
        with np.errstate(divide="ignore"):
            e_star = np.where(rates > 0, limit / rates, np.inf if limit > 0 else -np.inf)
        test_sets += [case.test_set] * len(rates)
        job_types += [case.job_type] * len(rates)
        arrows.append(rates > 0)
        values.append(e_star)
    return pd.DataFrame({"test_set": test_sets, "job_type": job_types, "arrows": np.concatenate(arrows),
                         "e_star": np.concatenate(values)})


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Per test set and job type: the number of steps (moving units), the share without arrows, and e*'s quartiles
    in kWh/GB. The quartiles are empirical (the smallest e* with at least that share of steps at or below it), as
    interpolating next to an infinite e* gives no number."""
    out = []
    for (test_set, job_type), group in rows.groupby(["test_set", "job_type"], sort=False):
        q25, median, q75 = np.quantile(group["e_star"], QUARTILES, method="inverted_cdf")
        out.append({"test_set": test_set, "job_type": job_type, "steps": len(group),
                    "without_arrows": 1 - group["arrows"].mean(),
                    "e_star_q25": q25, "e_star_median": median, "e_star_q75": q75})
    return pd.DataFrame(out)
