"""Store the exact optimum's plans for an experiment's cases, for C4's test (docs/SCOPE.md 5.4, "The rule's share
of the optimum's saving").

Runs the exact optimum on each case with exactly what scripts/run_experiment.py gives it (the job, its setup, the
hour's carbon intensity, the network energy, the allowance and the case's seed) and writes one line per case to
results/<name>/plans/exact-optimum.jsonl in the stored-plans format (methods/stored.py), with exact-optimum.json
recording the run. The optimum returns the same plan on every run (methods/exact.py), so these are the plans behind
the experiment's results. Run again after a stop, it carries on: the cases already planned are kept.

Usage:  .venv/bin/python scripts/optimum_plans.py --config configs/<name>-optimum.json
"""
import argparse
import datetime
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict

import numpy as np
import ortools

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.env.carbon import site_intensity
from carbon_offloading.env.platform import build_platform
from carbon_offloading.experiments.cases import Case, build_cases, case_setups, case_sites
from carbon_offloading.experiments.record import ROOT, run_record
from carbon_offloading.methods.interface import Context
from carbon_offloading.methods.registry import METHODS
from carbon_offloading.methods.stored import CASE_FIELDS, planned_cases, plan_line

METHOD = "exact-optimum"
_worker: Dict = {}


def _start_worker(config: Dict) -> None:
    trace = load_carbon()
    _worker.update(optimum=METHODS[METHOD](), trace=trace, rtt=load_rtt(),
                   setups=case_setups(trace, config.get("setup_size")), config=config)


def _plan(case: Case) -> str:
    config = _worker["config"]
    platform = build_platform(case_sites(case, _worker["setups"], config.get("removed_zones", ())), _worker["rtt"],
                              config["edge_cores"])
    context = Context(platform, site_intensity(platform, _worker["trace"], case.hour), config["e_net"],
                      config["alpha"], case.seed)
    return plan_line(case.job, context, _worker["optimum"].predict(case.job, context),
                     dict(test_set=case.test_set, position=case.position, job_type=case.job_type, setup=case.setup))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_args().config.read_text())
    if config["methods"] != [METHOD]:
        raise SystemExit("the config must run the exact optimum alone")
    out = ROOT / "results" / config["name"] / "plans"
    out.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()

    trace = load_carbon()
    cases = [case for test_set in config["test_sets"] for setting in config["setups"]
             for case in build_cases(test_set, setting == "random", trace)]
    planned = planned_cases(out / "{}.jsonl".format(METHOD))
    todo = [case for case in cases if tuple(getattr(case, field) for field in CASE_FIELDS) not in planned]
    print("{}: {} cases, {} already planned, {} on {} workers".format(METHOD, len(cases), len(cases) - len(todo),
                                                                     len(todo), config["workers"]), flush=True)
    if not todo and (out / "{}.json".format(METHOD)).exists():
        return  # finished in an earlier session
    with Pool(config["workers"], initializer=_start_worker, initargs=(config,)) as pool, \
            open(out / "{}.jsonl".format(METHOD), "a") as plans:
        for done, line in enumerate(pool.imap(_plan, todo, chunksize=4), start=1):
            plans.write(line + "\n")
            plans.flush()
            if done % 100 == 0 or done == len(todo):
                print("  {}/{} cases, {:.0f} s".format(done, len(todo), time.perf_counter() - clock), flush=True)

    record = run_record(dict(config, method=METHOD, cases=len(cases), already_planned=len(cases) - len(todo)),
                        started, time.perf_counter() - clock, {"numpy": np.__version__, "ortools": ortools.__version__})
    (out / "{}.json".format(METHOD)).write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", (out / "{}.jsonl".format(METHOD)).relative_to(ROOT))


if __name__ == "__main__":
    main()
