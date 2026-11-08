"""The test cases every method runs on (docs/SCOPE.md section 7).

- daggen: every test hour once; the i-th test hour gets a new 20-step job with seed 100000 + i.
- Alibaba: the latest 2,712 usable requests (10-50 steps) by start time, matched to the test hours in a random
  order (seed 0); sizes from size seed 0. The earlier requests are held back for GiPH's training.
- Random setups: one per test hour, 2,712 different ones (seed 1), shared by that hour's cases. E9's setups of
  k edge sites and k cloud regions are drawn independently per test hour (seed 100 + k), so they may repeat.
- The exact optimum's small-job set: 300 test hours (seed 2), each with a new 10-step job (seeds 200000-) and a
  new 15-step job (seeds 300000-), in the main setup.
- E9's job sizes: every test hour once at 10, 30, 40 and 50 steps, the i-th test hour with seed 710000 + i,
  730000 + i, 740000 + i and 750000 + i (the 20-step jobs are daggen's).
Every job is scaled to all three job types and by the job-size multiplier.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.carbon import CarbonTrace
from ..data.sites import Site, draw_setups, main_setup, random_setup, without_zones
from ..parameters import JOB_SIZE_MULTIPLIER
from ..workloads import alibaba, daggen
from ..workloads.job import Job
from ..workloads.job_size import scale
from ..workloads.job_types import JOB_TYPES, scale_to_ccr
from .split import is_training_hour

DAGGEN_STEPS = 20
DAGGEN_FIRST_SEED = 100000
ALIBABA_STEPS = (10, 50)
ALIBABA_SIZE_SEED = 0
ALIBABA_MATCH_SEED = 0
SETUP_SEED = 1
SIZE_SETUP_SEED = 100  # E9's setups of k edge sites and k cloud regions use seed 100 + k
SMALL_HOURS = 300
SMALL_HOURS_SEED = 2
SMALL_FIRST_SEEDS = {10: 200000, 15: 300000}
SIZE_FIRST_SEEDS = {10: 710000, 30: 730000, 40: 740000, 50: 750000}  # E9's daggen sizes
TEST_SETS = ("daggen", "alibaba", "small-10", "small-15", "daggen-10", "daggen-30", "daggen-40", "daggen-50")
MAIN_SETUP = -1


@dataclass(frozen=True)
class Case:
    """One job, sized to one job type, in one test hour and one setup."""
    test_set: str  # one of TEST_SETS
    position: int  # the test hour's position among the 2,712 test hours
    hour: int  # index into the 2022 carbon trace
    job_type: str
    job: Job
    source: str  # the daggen seed or the Alibaba trace id
    setup: int  # MAIN_SETUP, or the index of the test hour's random setup

    @property
    def seed(self) -> int:
        """The random baseline's seed: fixed per case, so it gets the same random plan in every condition."""
        return (TEST_SETS.index(self.test_set) * 10 ** 6 + self.position * len(JOB_TYPES)
                + list(JOB_TYPES).index(self.job_type))


def held_out_hours(trace: CarbonTrace) -> np.ndarray:
    """Indices of the test hours (days 22 to the end of each month), in time order."""
    return np.flatnonzero(~is_training_hour(trace.hours))


def sized(job: Job, job_type: str) -> Job:
    return scale(scale_to_ccr(job, JOB_TYPES[job_type]), JOB_SIZE_MULTIPLIER)


def requests_by_start(jobs: Dict[str, Job], starts: Dict[str, float]) -> List[str]:
    """The usable requests (10-50 steps) in order of start time."""
    usable = [t for t, job in jobs.items() if ALIBABA_STEPS[0] <= job.n_steps <= ALIBABA_STEPS[1]]
    return sorted(usable, key=lambda t: (starts[t], t))


def latest_requests(jobs: Dict[str, Job], starts: Dict[str, float], n: int) -> List[str]:
    """The n usable requests that start last, in the random order that matches them to the test hours."""
    latest = requests_by_start(jobs, starts)[-n:]
    return [latest[i] for i in np.random.default_rng(ALIBABA_MATCH_SEED).permutation(n)]


def small_job_positions(n_test_hours: int) -> np.ndarray:
    """Positions of the exact optimum's 300 test hours, in time order."""
    return np.sort(np.random.default_rng(SMALL_HOURS_SEED).choice(n_test_hours, SMALL_HOURS, replace=False))


def _typed(test_set: str, position: int, hour: int, job: Job, source: str, setup: int) -> List[Case]:
    return [Case(test_set, position, hour, job_type, sized(job, job_type), source, setup) for job_type in JOB_TYPES]


def build_cases(test_set: str, random_setups: bool, trace: CarbonTrace) -> List[Case]:
    """All cases of one test set, in the main setup or each in its test hour's random setup."""
    hours = held_out_hours(trace)
    cases: List[Case] = []
    if test_set == "daggen" or test_set.startswith("daggen-"):
        steps = DAGGEN_STEPS if test_set == "daggen" else int(test_set.split("-")[1])
        first = DAGGEN_FIRST_SEED if test_set == "daggen" else SIZE_FIRST_SEEDS[steps]
        for i, hour in enumerate(hours):
            seed = first + i
            cases += _typed(test_set, i, int(hour), daggen.generate(steps, seed), str(seed),
                            i if random_setups else MAIN_SETUP)
    elif test_set == "alibaba":
        jobs = alibaba.load_jobs(seed=ALIBABA_SIZE_SEED)
        for i, trace_id in enumerate(latest_requests(jobs, alibaba.start_times(), len(hours))):
            cases += _typed(test_set, i, int(hours[i]), jobs[trace_id], trace_id,
                            i if random_setups else MAIN_SETUP)
    else:
        if random_setups:
            raise ValueError("the small-job set runs in the main setup only")
        steps = int(test_set.split("-")[1])
        for j, position in enumerate(small_job_positions(len(hours))):
            seed = SMALL_FIRST_SEEDS[steps] + j
            cases += _typed(test_set, int(position), int(hours[position]), daggen.generate(steps, seed), str(seed),
                            MAIN_SETUP)
    return cases


def case_setups(trace: CarbonTrace, size: Optional[int] = None) -> List[Tuple[Site, ...]]:
    """The random setups, one per test hour position: the main setup's size, all different; or E9's setups of
    `size` edge sites and `size` cloud regions, drawn independently."""
    n = len(held_out_hours(trace))
    if size is None:
        return draw_setups(n, SETUP_SEED)
    rng = np.random.default_rng(SIZE_SETUP_SEED + size)
    return [random_setup(rng, size) for _ in range(n)]


def case_sites(case: Case, setups: Sequence[Tuple[Site, ...]], removed_zones: Sequence[str]) -> Tuple[Site, ...]:
    """The case's setup: the main one, or its test hour's random setup (from case_setups), without the sites in
    `removed_zones`."""
    return without_zones(main_setup() if case.setup == MAIN_SETUP else setups[case.setup], removed_zones)

