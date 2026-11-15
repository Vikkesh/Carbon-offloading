"""C2: the break-even network energy on E2's daggen and Alibaba test cases (docs/SCOPE.md 5.4, "Break-even network
energy").

For each step of each test case in the main setup, in the case's hour: the network energy above which moving it on
its own, from the user's own edge site (London) to its best other server, raises carbon. Writes
results/break-even/summary.csv (per test set and job type: the number of steps, the share without arrows and e*'s
quartiles, in kWh/GB) and run.json, the run's record.

Usage:  .venv/bin/python scripts/break_even.py
"""
import datetime
import json
import time

import numpy as np
import pandas as pd

from carbon_offloading.analysis.break_even import break_even_network_energy, summarise
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.sites import DEVICE, main_setup
from carbon_offloading.experiments.cases import build_cases
from carbon_offloading.experiments.record import ROOT, run_record

TEST_SETS = ("daggen", "alibaba")  # E2's headline test sets


def main():
    started, clock = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()
    trace = load_carbon()
    servers = [site for site in main_setup() if site.kind != "device"]
    home = next(site for site in servers if site.kind == "edge" and site.zone == DEVICE.zone)
    cases = [case for test_set in TEST_SETS for case in build_cases(test_set, False, trace)]
    rows = break_even_network_energy(cases, home, [site for site in servers if site != home], trace)
    out = ROOT / "results" / "break-even"
    out.mkdir(parents=True, exist_ok=True)
    summarise(rows).to_csv(out / "summary.csv", index=False)
    config = {"name": "break-even", "test_sets": list(TEST_SETS), "setup": "main", "home": home.name}
    record = run_record(config, started, time.perf_counter() - clock,
                        {"numpy": np.__version__, "pandas": pd.__version__})
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
