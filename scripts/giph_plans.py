"""Make GiPH's plans, or its carbon-blind twin's, for an experiment's cases, in GiPH's environment.

Each case gets two runs of the trained model, seeded from the case, and keeps the better plan (docs/SCOPE.md
6.2, change 7). Each plan is made from exactly what scripts/run_experiment.py gives every method (the job, its
setup, the hour's carbon intensity, the assumed network energy, the allowance and the case's seed). Plans go to
results/<name>/plans/<method>.jsonl, keyed so the runner scores each on the case it was made for, with
<method>.json recording the model and the run (config, parameters, software, code and data versions).

Usage:  DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_plans.py --config configs/<name>.json \\
            --model results/giph/<objective>-lr<rate>-seed<k>/model.pt --objective carbon|makespan --workers <k>
"""
import argparse
import datetime
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict

import dgl
import numpy as np
import torch

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.env.carbon import site_intensity
from carbon_offloading.env.platform import build_platform
from carbon_offloading.experiments.cases import Case, build_cases, case_setups, case_sites
from carbon_offloading.experiments.record import ROOT, run_record
from carbon_offloading.methods.giph.episode import OBJECTIVES
from carbon_offloading.methods.giph.method import GiPH
from carbon_offloading.methods.interface import Context
from carbon_offloading.methods.stored import plan_line

_worker: Dict = {}


def _start_worker(model: Path, objective: str, config: Dict) -> None:
    torch.set_num_threads(1)
    giph = GiPH(objective)
    giph.load(model)
    trace = load_carbon()
    _worker.update(giph=giph, trace=trace, rtt=load_rtt(), setups=case_setups(trace, config.get("setup_size")),
                   config=config)


def _plan(case: Case) -> str:
    config = _worker["config"]
    platform = build_platform(case_sites(case, _worker["setups"], config.get("removed_zones", ())), _worker["rtt"],
                              config["edge_cores"])
    context = Context(platform, site_intensity(platform, _worker["trace"], case.hour), config["e_net"],
                      config["alpha"], case.seed)
    return plan_line(case.job, context, _worker["giph"].predict(case.job, context),
                     dict(test_set=case.test_set, position=case.position, job_type=case.job_type, setup=case.setup))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    name = GiPH(args.objective).name
    out = ROOT / "results" / config["name"] / "plans"
    out.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()

    trace = load_carbon()
    cases = [case for test_set in config["test_sets"] for setting in config["setups"]
             for case in build_cases(test_set, setting == "random", trace)]
    print("{} cases on {} workers".format(len(cases), args.workers), flush=True)
    with Pool(args.workers, initializer=_start_worker, initargs=(args.model, args.objective, config)) as pool, \
            open(out / "{}.jsonl".format(name), "w") as plans:
        for done, line in enumerate(pool.imap(_plan, cases, chunksize=4), start=1):
            plans.write(line + "\n")
            if done % 500 == 0 or done == len(cases):
                print("  {}/{} cases, {:.0f} s".format(done, len(cases), time.perf_counter() - clock), flush=True)

    record = run_record(dict(config, model=str(args.model), objective=args.objective, workers=args.workers), started,
                        time.perf_counter() - clock,
                        {"numpy": np.__version__, "torch": torch.__version__, "dgl": dgl.__version__})
    (out / "{}.json".format(name)).write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", (out / "{}.jsonl".format(name)).relative_to(ROOT))


if __name__ == "__main__":
    main()
