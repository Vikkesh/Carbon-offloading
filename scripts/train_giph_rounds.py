"""Run GiPH's trainings in the two approved rounds (docs/SCOPE.md 5.3).

Round 1 trains seed 0 of GiPH-carbon and of its carbon-blind twin at each learning rate in the config, plus the
config's one comparison training without the carbon "what if" input. Round 2 first checks that comparison: if the
training without the input kept a higher mean gain than the same training with it, it stops for the author to
decide, unless the config records the author's decision. It then picks each model's learning rate, the one whose
kept check had the highest mean gain on the validation slice (ties to the lower rate), writes the choice to
results/<name>/learning_rates.json, and trains the other seeds at it, together with GiPH-carbon's seed 0 at its
chosen rate without the input, unless that is the comparison already trained (approved 2026-11-10). At the end it
compares that training with seed 0 at the same rate with the input; if the one without kept a higher mean gain,
it says so and exits with an error, for the author to decide before round 2's models are used. Each training is
its own process (scripts/train_giph.py, one CPU thread), at most --processes at a time (4 on the development
laptop, approved 2026-11-09; 5 for round 2, approved 2026-11-10). Running a round again after a stop skips the
finished trainings and carries on the others from their last save.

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

    comparison = config["comparison_without_carbon_change"]
    if args.round == 1:
        trainings = [(objective, rate, first, True) for objective in OBJECTIVES for rate in config["learning_rates"]]
        trainings.append((comparison["objective"], comparison["learning_rate"], comparison["seed"], False))
    else:
        kept = [json.loads((out / run_name(comparison["objective"], comparison["learning_rate"], comparison["seed"],
                                           carbon_change) / "run.json").read_text())["kept"]["mean_gain"]
                for carbon_change in (True, False)]
        print("comparison at learning rate {}: mean gain {:.3f} with the carbon \"what if\", {:.3f} without".format(
            comparison["learning_rate"], *kept), flush=True)
        if kept[1] > kept[0]:
            if "author_decision" not in comparison:
                raise SystemExit("the training without the input kept a higher mean gain: the author decides first")
            print("the author's decision:", comparison["author_decision"], flush=True)
        choice = {}
        for objective in OBJECTIVES:
            gains = {rate: json.loads((out / run_name(objective, rate, first) / "run.json").read_text())["kept"]
                     ["mean_gain"] for rate in config["learning_rates"]}
            choice[objective] = {"learning_rate": best_rate(gains), "kept_mean_gain_by_rate": gains}
        (out / "learning_rates.json").write_text(json.dumps(choice, indent=2) + "\n")
        trainings = [(objective, choice[objective]["learning_rate"], seed, True) for objective in OBJECTIVES
                     for seed in others]
        chosen = (comparison["objective"], choice[comparison["objective"]]["learning_rate"], first)
        if chosen[1:] != (comparison["learning_rate"], comparison["seed"]):
            trainings.append(chosen + (False,))

    def train(training: Tuple[str, float, int, bool]) -> int:
        objective, rate, seed, carbon_change = training
        command = [sys.executable, str(ROOT / "scripts" / "train_giph.py"), "--config", str(args.config),
                   "--objective", objective, "--learning-rate", str(rate), "--seed", str(seed)]
        return subprocess.run(command + ([] if carbon_change else ["--without-carbon-change"]), cwd=ROOT).returncode

    print("{} trainings, {} at a time: {}".format(len(trainings), args.processes,
                                                 ", ".join(run_name(*training) for training in trainings)), flush=True)
    with ThreadPoolExecutor(args.processes) as pool:
        failed = [run_name(*training) for training, code in zip(trainings, pool.map(train, trainings)) if code]
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))
    if args.round == 2 and chosen[1:] != (comparison["learning_rate"], comparison["seed"]):
        kept = [json.loads((out / run_name(*chosen, carbon_change) / "run.json").read_text())["kept"]["mean_gain"]
                for carbon_change in (True, False)]
        print("at GiPH-carbon's chosen rate, {}: mean gain {:.3f} with the carbon \"what if\", {:.3f} without".format(
            chosen[1], *kept), flush=True)
        if kept[1] > kept[0]:
            raise SystemExit("the training without the input kept a higher mean gain: the author decides before "
                             "round 2's models are used")


if __name__ == "__main__":
    main()
