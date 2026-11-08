"""GiPH's training runs and validation slice, from training material only (docs/SCOPE.md section 7).

Each training run draws, at random: a job (half the time a new daggen job of 10-50 steps with seed 500000 + the
run's number, otherwise one of the held-back Alibaba requests not set aside for validation), a job type, a
training hour (days 1-21), a setup, a network-energy value, an edge capacity and an allowance. The setup is the
main one half the time; otherwise one of the other kinds tested, equally often: a random setup of the main
setup's size that is not one of the test setups (E6b), the main setup without France or without France, Finland
and Switzerland (E6a), or a random setup of 2, 4, 6, 8 or 10 edge sites and as many cloud regions (E9). Training
seed k draws with numpy's generator seeded (500000, k).
The validation slice is 300 daggen jobs (seeds 600000-600299, 10-50 steps) and 300 held-back requests chosen at
random, with conditions drawn the same way; all of it comes from one generator seeded 3.
"""
from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np

from ..data.carbon import CarbonTrace
from ..data.sites import Site, main_setup, random_setup, without_zones
from ..parameters import E_NET_KWH_PER_GB
from ..workloads import alibaba, daggen
from ..workloads.job import Job
from ..workloads.job_types import JOB_TYPES
from .cases import ALIBABA_SIZE_SEED, case_setups, held_out_hours, requests_by_start, sized
from .split import is_training_hour

DAGGEN_STEPS = (10, 50)
TRAINING_SEEDS = (500000, 599999)  # daggen seeds, one per training run
VALIDATION_FIRST_SEED = 600000
VALIDATION_JOBS = 300  # per workload
VALIDATION_SEED = 3
DAGGEN_SHARE = 0.5  # as in testing, where both workloads have the same number of cases
MAIN_SETUP_SHARE = 0.5
REMOVED_ZONES = (("FR",), ("FR", "FI", "CH"))  # E6a's setups
SETUP_SIZES = (2, 4, 6, 8, 10)  # E9's random setups: this many edge sites and as many cloud regions
EDGE_CORES = (2, 8, 32)
ALPHAS = (1.0, 1.1, 1.25, 1.5, 2.0)


@dataclass(frozen=True)
class Draw:
    """One job, sized to one job type, in one training hour, setup and condition."""
    job: Job
    job_type: str
    source: str  # "daggen <seed>" or the Alibaba trace id
    hour: int
    sites: Tuple[Site, ...]
    edge_cores: int
    e_net_kwh_per_gb: float
    alpha: float


class TrainingMaterial:
    """The training hours, the held-back Alibaba requests split into training and validation, the test setups
    that training setups must avoid, and the validation slice."""

    def __init__(self, trace: CarbonTrace):
        self.hours = np.flatnonzero(is_training_hour(trace.hours))
        self.test_setups = set(case_setups(trace))
        self.jobs = alibaba.load_jobs(seed=ALIBABA_SIZE_SEED)
        held_back = requests_by_start(self.jobs, alibaba.start_times())[:-len(held_out_hours(trace))]
        rng = np.random.default_rng(VALIDATION_SEED)
        chosen = set(rng.choice(len(held_back), VALIDATION_JOBS, replace=False).tolist())
        self.training_requests = [t for i, t in enumerate(held_back) if i not in chosen]
        validation_requests = [t for i, t in enumerate(held_back) if i in chosen]
        self.validation: List[Draw] = []
        for i in range(VALIDATION_JOBS):
            seed = VALIDATION_FIRST_SEED + i
            steps = int(rng.integers(DAGGEN_STEPS[0], DAGGEN_STEPS[1] + 1))
            self.validation.append(self._draw(rng, daggen.generate(steps, seed), "daggen {}".format(seed)))
        for trace_id in validation_requests:
            self.validation.append(self._draw(rng, self.jobs[trace_id], trace_id))

    def _draw(self, rng: np.random.Generator, job: Job, source: str) -> Draw:
        job_type = list(JOB_TYPES)[int(rng.integers(len(JOB_TYPES)))]
        hour = int(rng.choice(self.hours))
        if rng.random() < MAIN_SETUP_SHARE:
            sites = main_setup()
        else:
            kind = int(rng.integers(1 + len(REMOVED_ZONES) + len(SETUP_SIZES)))
            if kind == 0:
                sites = random_setup(rng)
                while sites in self.test_setups:
                    sites = random_setup(rng)
            elif kind <= len(REMOVED_ZONES):
                sites = without_zones(main_setup(), REMOVED_ZONES[kind - 1])
            else:
                sites = random_setup(rng, SETUP_SIZES[kind - 1 - len(REMOVED_ZONES)])
        return Draw(job=sized(job, job_type), job_type=job_type, source=source, hour=hour, sites=sites,
                    edge_cores=int(rng.choice(EDGE_CORES)), e_net_kwh_per_gb=float(rng.choice(E_NET_KWH_PER_GB)),
                    alpha=float(rng.choice(ALPHAS)))

    def training_draws(self, seed: int) -> Iterator[Draw]:
        """Training seed `seed`'s runs, in order; at most one per daggen training seed."""
        rng = np.random.default_rng((TRAINING_SEEDS[0], seed))
        for daggen_seed in range(TRAINING_SEEDS[0], TRAINING_SEEDS[1] + 1):
            if rng.random() < DAGGEN_SHARE:
                steps = int(rng.integers(DAGGEN_STEPS[0], DAGGEN_STEPS[1] + 1))
                yield self._draw(rng, daggen.generate(steps, daggen_seed), "daggen {}".format(daggen_seed))
            else:
                trace_id = self.training_requests[int(rng.integers(len(self.training_requests)))]
                yield self._draw(rng, self.jobs[trace_id], trace_id)
