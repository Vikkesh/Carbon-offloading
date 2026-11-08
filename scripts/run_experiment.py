"""Run an experiment's methods on its test cases and save every case's result with the exact config.

The config names the test sets, the setups (main and/or random), the methods and the condition (allowance,
network energy, edge cores, any zones whose sites the setups go without, and E9's random-setup size). Results go
to results/<name>/: cases.csv (one row per case and method), summary.csv (docs/SCOPE.md 5.4) and run.json
(config, parameters, software, data and code versions).
GiPH's plans are made first, in its own environment, into results/<name>/plans/ (scripts/giph_plans.py).

Usage:  .venv/bin/python scripts/run_experiment.py --config configs/<name>.json
"""
import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import ortools
import pandas as pd

from carbon_offloading.analysis.summary import summarise
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.experiments.cases import build_cases
from carbon_offloading.experiments.record import ROOT, run_record
from carbon_offloading.experiments.runner import Condition, run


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
    condition = Condition(alpha=config["alpha"], e_net=config["e_net"], edge_cores=config["edge_cores"],
                          removed_zones=tuple(config.get("removed_zones", ())),
                          setup_size=config.get("setup_size"))
    print("{} cases x {} methods on {} workers".format(len(cases), len(config["methods"]), config["workers"]), flush=True)

    rows, clock = [], time.perf_counter()
    for done, case_rows in enumerate(run(cases, config["methods"], condition, config["workers"], out / "plans"),
                                     start=1):
        rows.extend(case_rows)
        if done % 500 == 0 or done == len(cases):
            print("  {}/{} cases, {:.0f} s".format(done, len(cases), time.perf_counter() - clock), flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(out / "cases.csv", index=False)
    summary = summarise(results)
    summary.to_csv(out / "summary.csv", index=False)
    record = run_record(config, started, time.perf_counter() - clock,
                        {"numpy": np.__version__, "pandas": pd.__version__, "ortools": ortools.__version__})
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
