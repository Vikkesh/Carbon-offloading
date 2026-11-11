"""Plans made in another Python environment, read back so the runner scores them like any method's.

GiPH plans in its own Python 3.8 environment (docs/SCOPE.md 6.2) and writes one JSON line per case. Each line is
keyed by a fingerprint of everything the method was given: the job, the setup, the hour's carbon intensity, the
assumed network energy, the allowance and the case's seed. A plan is found only if the runner gives the method
exactly the same problem, so a plan can never be scored against the wrong case. Each line also says which case
it is (test set, position, job type and setup), so planning can carry on after a stop.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np

from ..workloads.job import Job
from .interface import Context, Method, Plan

CASE_FIELDS = ("test_set", "position", "job_type", "setup")  # what identifies a test case
# GiPH's tested models (docs/SCOPE.md section 18, test plans approved 2026-11-11): GiPH-carbon, its carbon-blind twin
# and the original GiPH-carbon (GiPH's own update), each at seeds 0, 1 and 2
GIPH_METHODS = tuple("{}-seed{}".format(model, seed) for model in ("giph", "giph-carbon-blind", "giph-original")
                     for seed in (0, 1, 2))


def fingerprint(job: Job, context: Context) -> str:
    platform = context.platform
    digest = hashlib.sha256()
    for array in (job.work, job.input_bytes, job.output_bytes, np.array(job.edges, dtype=float).ravel(),
                  np.array(job.pairs, dtype=float).ravel(), platform.ops_per_s, platform.half_rtt_s,
                  platform.bytes_per_s, context.intensity,
                  np.array([context.e_net_kwh_per_gb, context.alpha, context.seed], dtype=float)):
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    digest.update(repr([(site.name, cores) for site, cores in zip(platform.sites, platform.cores)]).encode())
    return digest.hexdigest()


def plan_line(job: Job, context: Context, plan: Plan, about: Dict) -> str:
    """One stored plan; `about` says which case it is, for whoever reads the file."""
    return json.dumps(dict(about, key=fingerprint(job, context), placement=[int(site) for site in plan.placement],
                           notes=plan.notes))


def planned_cases(path: Path) -> Set[Tuple]:
    """The cases a plans file already holds, by CASE_FIELDS; a last line that a stop cut off mid-write is dropped
    from the file, so planning can carry on by appending."""
    if not path.exists():
        return set()
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(lines))
        os.replace(temporary, path)
    return {tuple(json.loads(line)[field] for field in CASE_FIELDS) for line in lines}


class StoredPlans(Method):
    """A method whose plans were made elsewhere; load() reads them, predict() looks each case up."""

    def __init__(self):
        self.plans: Dict[str, Dict] = {}

    def load(self, path: Path) -> None:
        with open(path) as lines:
            for line in lines:
                row = json.loads(line)
                self.plans[row["key"]] = row

    def predict(self, job: Job, context: Context) -> Plan:
        row = self.plans[fingerprint(job, context)]
        return Plan(np.array(row["placement"]), notes=row["notes"])
