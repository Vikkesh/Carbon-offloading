"""Make GiPH's approved test plans one after another (docs/SCOPE.md section 18, approved 2026-11-11 and 2026-11-13).

configs/giph-test-plans.json lists each plan: the experiment's config, the method's name, the trained model and its
objective. Each is made by scripts/giph_plans.py on the config's number of worker processes. Run again after a stop,
it carries on: finished plans are skipped, and a plan that was stopped carries on from the cases already planned.

Usage:  DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_test_plans.py --config configs/giph-test-plans.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from carbon_offloading.experiments.record import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_args().config.read_text())
    for number, plan in enumerate(config["plans"], start=1):
        print("plan {} of {}: {} for {}".format(number, len(config["plans"]), plan["name"], plan["config"]), flush=True)
        command = [sys.executable, str(ROOT / "scripts" / "giph_plans.py"), "--config", plan["config"],
                   "--model", plan["model"], "--objective", plan["objective"], "--name", plan["name"],
                   "--workers", str(config["workers"])]
        if subprocess.run(command, cwd=ROOT).returncode:
            raise SystemExit("failed: {} for {}".format(plan["name"], plan["config"]))


if __name__ == "__main__":
    main()
