"""Run GiPH's trainings in the two approved rounds (docs/SCOPE.md 5.3).

Round 1 trains seed 0 of GiPH-carbon and of its carbon-blind twin at each learning rate in the config. Round 2
picks each model's learning rate, the one whose kept check had the highest mean gain on the validation slice
(ties to the lower rate), writes the choice to results/<name>/learning_rates.json, and trains the other seeds
at it. Each training is its own process (scripts/train_giph.py, one CPU thread), at most --processes at a time.

Usage:  DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph_rounds.py --config configs/giph.json \\
            --round 1|2 --processes <n>
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

from carbon_offloading.experiments.record import ROOT
from carbon_offloading.methods.giph.episode import OBJECTIVES
from carbon_offloading.methods.giph.train import best_rate, run_name


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--processes", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = ROOT / "results" / config["name"]
    first, others = config["seeds"][0], config["seeds"][1:]

    if args.round == 1:
        trainings = [(objective, rate, first) for objective in OBJECTIVES for rate in config["learning_rates"]]
    else:
        choice = {}
        for objective in OBJECTIVES:
            gains = {rate: json.loads((out / run_name(objective, rate, first) / "run.json").read_text())["kept"]
                     ["mean_gain"] for rate in config["learning_rates"]}
            choice[objective] = {"learning_rate": best_rate(gains), "kept_mean_gain_by_rate": gains}
        (out / "learning_rates.json").write_text(json.dumps(choice, indent=2) + "\n")
        trainings = [(objective, choice[objective]["learning_rate"], seed) for objective in OBJECTIVES
                     for seed in others]

    def train(training: Tuple[str, float, int]) -> int:
        objective, rate, seed = training
        command = [sys.executable, str(ROOT / "scripts" / "train_giph.py"), "--config", str(args.config),
                   "--objective", objective, "--learning-rate", str(rate), "--seed", str(seed)]
        return subprocess.run(command, cwd=ROOT).returncode

    print("{} trainings, {} at a time: {}".format(len(trainings), args.processes,
                                                 ", ".join(run_name(*training) for training in trainings)), flush=True)
    with ThreadPoolExecutor(args.processes) as pool:
        failed = [run_name(*training) for training, code in zip(trainings, pool.map(train, trainings)) if code]
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
