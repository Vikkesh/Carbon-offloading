"""GiPH's runs-per-job check on the validation slice (docs/SCOPE.md 6.2, change 7; plan approved 2026-11-11).

For one trained model and each validation case, ten runs without learning (GiPH.runs, seeded once from the case,
so runs 1 and 2 are the test procedure's two runs). For 1, 2, 5 and 10 runs, the best of the first that many is
kept by the model's own objective (the lowest carbon for GiPH-carbon, the shortest makespan for the twin), as the
test procedure keeps the better of its two. Writes results/<name>/runs-per-job/<training>.csv, one row per case
and number of runs with the kept plan's carbon and makespan and HEFT's and the starting plan's, and
<training>.json, the run's record. scripts/summarise_runs_per_job.py summarises them.

Usage:  DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_runs_per_job.py --config configs/giph.json \\
            --training <objective>-lr<rate>-seed<k>
"""
import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import dgl
import numpy as np
import torch

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.env.timing import schedule
from carbon_offloading.experiments.record import ROOT, run_record
from carbon_offloading.experiments.training_cases import VALIDATION_JOBS, TrainingMaterial
from carbon_offloading.methods.giph.method import GiPH
from carbon_offloading.methods.giph.train import case_of
from carbon_offloading.methods.heft import heft, priority_order
from carbon_offloading.methods.whole_job import whole_job

COUNTS = (1, 2, 5, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--training", required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    folder = ROOT / "results" / config["name"] / args.training
    settings = json.loads((folder / "run.json").read_text())["config"]
    out = ROOT / "results" / config["name"] / "runs-per-job"
    out.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()

    torch.set_num_threads(config["threads"])
    trace, rtt = load_carbon(), load_rtt()
    material = TrainingMaterial(trace)
    per_workload = config["validation_per_workload"]
    validation = (material.validation[:per_workload]
                  + material.validation[VALIDATION_JOBS:VALIDATION_JOBS + per_workload])
    giph = GiPH(settings["objective"], carbon_change=settings["carbon_change"])
    giph.load(folder / "model.pt")
    with open(out / (args.training + ".csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "source", "runs", "carbon", "makespan", "heft_carbon", "heft_makespan",
                         "start_carbon", "start_makespan"])
        for position, draw in enumerate(validation):
            job, context = case_of(draw, trace, rtt, seed=position)  # seeded as in the training's checks
            platform, order = context.platform, priority_order(job, context.platform)

            def carbon(plan):
                return job_carbon(job, platform, plan, context.intensity, context.e_net_kwh_per_gb).total

            def makespan(plan):
                return schedule(job, platform, plan, order).makespan

            reference = heft(job, platform)
            start = whole_job(job, platform, context.intensity, context.e_net_kwh_per_gb, context.alpha)
            runs = giph.runs(job, context, max(COUNTS))
            for count in COUNTS:
                kept = min(runs[:count], key=lambda result: result.value).placement
                writer.writerow([position, draw.source, count, carbon(kept), makespan(kept), carbon(reference),
                                 makespan(reference), carbon(start), makespan(start)])
            file.flush()

    record = run_record(dict(config, training=args.training, counts=list(COUNTS), model_config=settings), started,
                        time.perf_counter() - clock,
                        {"numpy": np.__version__, "torch": torch.__version__, "dgl": dgl.__version__})
    (out / (args.training + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", (out / (args.training + ".csv")).relative_to(ROOT))


if __name__ == "__main__":
    main()
