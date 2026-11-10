"""Train GiPH, or its carbon-blind twin, on the training mix and check it on the validation slice.

The config gives the most training runs, how often the model is saved and checked, how many validation cases of each
workload the checks use, after how many checks without a new best training stops (docs/SCOPE.md section 7), how
often the training saves its progress, and whether our two training changes are on (return_normalisation,
entropy_weight; off for the original version, configs/giph-before-return-normalisation.json). The check with the
highest mean gain over the starting plan is kept as model.pt. Results go to
results/<name>/<objective>-lr<rate>-seed<seed>/ (with -without-carbon-change for the comparison training that leaves
out the carbon "what if" input): log.jsonl (a line per training run and per check), checkpoints/run_<n>.pt, model.pt
and run.json (config, the kept check, the sessions the training ran in, parameters, software, code and data
versions, and under invalid_numbers where GiPH's numbers went invalid, if they did: the training ends there and
keeps its best check). A stopped training (the laptop switched off, say) carries on from its last save when the same
command is run again, and ends as if it had never stopped; a finished training is skipped. Runs on a GPU with
--device cuda. scripts/train_giph_rounds.py runs the approved set of trainings.

Usage:  DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph.py --config configs/<name>.json \\
            --objective carbon|makespan --learning-rate <rate> --seed <k> [--without-carbon-change] [--device cuda]
"""
import argparse
import datetime
import json
import shutil
from pathlib import Path

import dgl
import numpy as np
import torch

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.experiments.record import ROOT, code_version, run_record
from carbon_offloading.experiments.training_cases import VALIDATION_JOBS, TrainingMaterial
from carbon_offloading.methods.giph.episode import OBJECTIVES
from carbon_offloading.methods.giph.method import GiPH
from carbon_offloading.methods.giph.train import RESUME_FILE, run_name, train


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--without-carbon-change", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    carbon_change = not args.without_carbon_change
    out = ROOT / "results" / config["name"] / run_name(args.objective, args.learning_rate, args.seed, carbon_change)
    if (out / "run.json").exists():
        print("already trained:", out.relative_to(ROOT))
        return
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now(datetime.timezone.utc)

    torch.set_num_threads(config["threads"])
    trace = load_carbon()
    material = TrainingMaterial(trace)
    per_workload = config["validation_per_workload"]
    validation = (material.validation[:per_workload]
                  + material.validation[VALIDATION_JOBS:VALIDATION_JOBS + per_workload])
    settings = dict(config, objective=args.objective, learning_rate=args.learning_rate, seed=args.seed,
                    carbon_change=carbon_change, device=args.device)
    torch.manual_seed(args.seed)
    giph = GiPH(args.objective, args.device, args.learning_rate, carbon_change,
                normalise_returns=config["return_normalisation"], entropy_weight=config["entropy_weight"])
    outcome = train(giph, material.training_draws(args.seed), validation, trace, load_rtt(), config["runs"],
                    config["check_every"], config["patience"], config["resume_every"], out, settings,
                    {"started_utc": started.isoformat(timespec="seconds"), "code": code_version()})
    shutil.copyfile(out / "checkpoints" / "run_{}.pt".format(outcome["best"]["run"]), out / "model.pt")

    sessions = outcome["sessions"]
    record = run_record(settings, datetime.datetime.fromisoformat(sessions[0]["started_utc"]),
                        sum(session["seconds"] for session in sessions),
                        {"numpy": np.__version__, "torch": torch.__version__, "dgl": dgl.__version__})
    record["kept"] = dict(outcome["best"], training_runs=outcome["runs"])
    record["invalid_numbers"] = outcome["invalid_numbers"]
    record["sessions"] = sessions
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / RESUME_FILE).unlink()
    print("saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
