"""The exact optimum: the lowest-carbon plan for which some timetable meets the latency allowance, solved with
OR-Tools CP-SAT (Perron and Didier, Google) (docs/SCOPE.md sections 5.4 and 6).

The solver picks every step's site and start time together, under the environment's rules (SCOPE.md 5.1): a
step starts once its parents have finished and their data has arrived (the transfer time between the two
sites), first steps once the job's input has arrived, and every result must be back on the device by the
deadline. Each core runs one step at a time (cloud regions have unlimited cores) and paired steps share a
site. Carbon depends only on the sites (SCOPE.md 5.2), so the objective is the environment's per-step and
per-arrow carbon terms. The choice of the arrow's two sites is linearised with one 0/1 variable per site
pair, each row and column summing to the endpoints' site choice.

Solvers need whole numbers. Times are rounded down to the nanosecond and the deadline up, so every plan the
simulator accepts stays feasible; carbon is counted in picograms. Any plan that meets the allowance in the
simulator is feasible here, so no method can emit less carbon than this plan. The simulator re-times the
returned plan with HEFT's order, and may find it over the allowance; the caller reports how often.

Eight threads in CP-SAT's repeatable parallel mode (interleaved search) return the same plan on every run;
callers solve two jobs at a time to use all 16 cores. CP-SAT's work counter doesn't track the clock on these
models, so the only limit is a 10-minute wall-clock cap, a safety net: a job it stops is reported as not
proven, with its gap, and could stop at a different point on another machine (SCOPE.md 5.3).
"""
import math
from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from ..env.carbon import carbon_tables
from ..env.platform import Platform
from ..env.timing import schedule
from ..workloads.job import Job
from .heft import heft, priority_order

TICKS_PER_S = 1e9  # nanoseconds
PICOGRAMS_PER_G = 1e12
THREADS = 8
WALL_CAP_S = 600.0


@dataclass(frozen=True)
class ExactResult:
    placement: np.ndarray
    proven_optimal: bool  # False only when the wall-clock cap stopped the search
    carbon_bound_g: float  # no plan meeting the allowance under any timetable emits less


def _ticks(seconds: float) -> int:
    return math.floor(seconds * TICKS_PER_S)


def exact_optimum(job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float,
                  alpha: float) -> ExactResult:
    """Placement for one job in one hour; `intensity` is each site's grid carbon intensity in that hour."""
    n, sites = job.n_steps, range(platform.n_sites)
    order = priority_order(job, platform)
    heft_plan = heft(job, platform)
    heft_timing = schedule(job, platform, heft_plan, order)
    deadline = math.ceil(alpha * heft_timing.makespan * TICKS_PER_S)
    run = [[_ticks(platform.run_time(job.work[v], s)) for s in sites] for v in range(n)]
    own, arrow = carbon_tables(job, platform, intensity, e_net_kwh_per_gb)

    model = cp_model.CpModel()
    on = [[model.new_bool_var("on_{}_{}".format(v, s)) for s in sites] for v in range(n)]
    for v in range(n):
        model.add_exactly_one(on[v])
    for start_step, finish_step in job.pairs:
        for s in sites:
            model.add(on[start_step][s] == on[finish_step][s])
    start = [model.new_int_var(0, deadline, "start_{}".format(v)) for v in range(n)]
    end = [start[v] + sum(run[v][s] * on[v][s] for s in sites) for v in range(n)]
    for v in range(n):
        if job.input_bytes[v] > 0:
            model.add(start[v] >= sum(_ticks(platform.transfer_time(platform.device, s, job.input_bytes[v])) * on[v][s]
                                      for s in sites))
        if job.output_bytes[v] > 0:
            model.add(end[v] + sum(_ticks(platform.transfer_time(s, platform.device, job.output_bytes[v])) * on[v][s]
                                   for s in sites) <= deadline)
    pair = []  # pair[k][a][b]: arrow k's parent on site a and child on site b
    for k, (parent, child, nbytes) in enumerate(job.edges):
        both = [[model.new_bool_var("arrow_{}_{}_{}".format(k, a, b)) for b in sites] for a in sites]
        for a in sites:
            model.add(sum(both[a]) == on[parent][a])
        for b in sites:
            model.add(sum(both[a][b] for a in sites) == on[child][b])
        model.add(start[child] >= end[parent] + sum(_ticks(platform.transfer_time(a, b, nbytes)) * both[a][b]
                                                    for a in sites for b in sites))
        pair.append(both)
    for s in sites:
        if platform.cores[s] is not None:
            runs = [model.new_optional_fixed_size_interval_var(start[v], run[v][s], on[v][s], "run_{}_{}".format(v, s))
                    for v in range(n)]
            model.add_cumulative(runs, [1] * n, platform.cores[s])
    model.minimize(sum(round(own[v, s] * PICOGRAMS_PER_G) * on[v][s] for v in range(n) for s in sites)
                   + sum(round(arrow[k, a, b] * PICOGRAMS_PER_G) * pair[k][a][b]
                         for k in range(len(job.edges)) for a in sites for b in sites if a != b))

    for v in range(n):  # HEFT's plan and timetable as the first solution; rounding down keeps it feasible
        for s in sites:
            model.add_hint(on[v][s], int(heft_plan[v] == s))
        model.add_hint(start[v], _ticks(heft_timing.start[v]))
    for k, (parent, child, _) in enumerate(job.edges):
        for a in sites:
            for b in sites:
                model.add_hint(pair[k][a][b], int(heft_plan[parent] == a and heft_plan[child] == b))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = THREADS
    solver.parameters.interleave_search = True
    solver.parameters.max_time_in_seconds = WALL_CAP_S
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("CP-SAT found no plan, although HEFT's is feasible: " + solver.status_name(status))
    placement = np.array([next(s for s in sites if solver.value(on[v][s])) for v in range(n)])
    return ExactResult(placement=placement, proven_optimal=status == cp_model.OPTIMAL,
                       carbon_bound_g=solver.best_objective_bound / PICOGRAMS_PER_G)
