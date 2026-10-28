"""Run an experiment's methods on its test cases and save every case's result with the exact config.

The config names the test sets, the setups (main and/or random), the methods and the condition (allowance,
assumed and scored network energy, edge cores). Results go to results/<name>/: cases.csv (one row per case and
method), summary.csv (docs/SCOPE.md 5.4) and run.json (config, parameters, software, data and code versions).

Usage:  .venv/bin/python scripts/run_experiment.py --config configs/<name>.json
"""
import argparse
import datetime
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import ortools
import pandas as pd

from carbon_offloading import parameters
from carbon_offloading.analysis.summary import summarise
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.experiments.cases import build_cases
from carbon_offloading.experiments.runner import Condition, run

ROOT = Path(__file__).resolve().parents[1]


def code_version() -> str:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return commit + (" with uncommitted changes" if dirty else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_args().config.read_text())
    out = ROOT / "results" / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now(datetime.timezone.utc)

    trace = load_carbon()
    cases = [case for test_set in config["test_sets"] for setting in config["setups"]
             for case in build_cases(test_set, setting == "random", trace)]
    condition = Condition(alpha=config["alpha"], plan_e_net=config["plan_e_net"], score_e_net=config["score_e_net"],
                          edge_cores=config["edge_cores"])
    print("{} cases x {} methods on {} workers".format(len(cases), len(config["methods"]), config["workers"]), flush=True)

    rows, clock = [], time.perf_counter()
    for done, case_rows in enumerate(run(cases, config["methods"], condition, config["workers"]), start=1):
        rows.extend(case_rows)
        if done % 500 == 0 or done == len(cases):
            print("  {}/{} cases, {:.0f} s".format(done, len(cases), time.perf_counter() - clock), flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(out / "cases.csv", index=False)
    summary = summarise(results)
    summary.to_csv(out / "summary.csv", index=False)
    run_info = {
        "started_utc": started.isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - clock, 1),
        "config": config,
        "parameters": {name: getattr(parameters, name) for name in dir(parameters) if name.isupper()},
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "ortools": ortools.__version__, "machine": platform.processor() or platform.machine()},
        "code": code_version(),
        "data": json.loads((ROOT / "data" / "raw" / "provenance.json").read_text()),
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print("saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
