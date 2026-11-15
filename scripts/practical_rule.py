"""C4: the share of the optimum's saving that the steps passing the practical rule carry, on an optimum run's
small-job set (docs/SCOPE.md 5.4, "The rule's share of the optimum's saving").

Reads the optimum's stored plans and their record (scripts/optimum_plans.py), and writes
results/<name>/practical_rule.csv (per test set and job type: the cases, the steps the optimum moved and how many
pass each test, the mean savings and R) and practical_rule.json (the run's record, with rho*'s quartiles over the
test hours in compute seconds per MB).

Usage:  .venv/bin/python scripts/practical_rule.py --results results/e2-optimum
"""
import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from carbon_offloading.analysis.break_even import QUARTILES
from carbon_offloading.analysis.practical_rule import break_even_ratio, case_row, rule_share
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import DEVICE, main_setup
from carbon_offloading.env.carbon import site_intensity
from carbon_offloading.env.platform import build_platform
from carbon_offloading.experiments.cases import build_cases, case_sites, held_out_hours
from carbon_offloading.experiments.record import ROOT, run_record
from carbon_offloading.methods.stored import CASE_FIELDS

BYTES_PER_MB = 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    folder = parser.parse_args().results
    started, clock = datetime.datetime.now(datetime.timezone.utc), time.perf_counter()
    config = json.loads((folder / "plans" / "exact-optimum.json").read_text())["config"]
    if config["setups"] != ["main"]:
        raise SystemExit("the rule's threshold is for the main setup")

    trace, rtt = load_carbon(), load_rtt()
    servers = [site for site in main_setup() if site.kind != "device"]
    home = next(site for site in servers if site.kind == "edge" and site.zone == DEVICE.zone)
    test_hours = np.zeros(len(trace.hours), dtype=bool)
    test_hours[held_out_hours(trace)] = True
    ratios = break_even_ratio(home, [site for site in servers if site != home], trace, test_hours, config["e_net"])
    q25, rho, q75 = np.quantile(ratios, QUARTILES, method="inverted_cdf")

    with open(folder / "plans" / "exact-optimum.jsonl") as lines:
        plans = {tuple(plan[field] for field in CASE_FIELDS): np.array(plan["placement"])
                 for plan in map(json.loads, lines)}
    rows = []
    for test_set in config["test_sets"]:
        for case in build_cases(test_set, False, trace):
            platform = build_platform(case_sites(case, [], ()), rtt, config["edge_cores"])
            plan = plans[(case.test_set, case.position, case.job_type, case.setup)]
            rows.append(case_row(case, platform, site_intensity(platform, trace, case.hour), config["e_net"],
                                 config["alpha"], plan, rho))
    rule_share(pd.DataFrame(rows)).to_csv(folder / "practical_rule.csv", index=False)
    record = run_record(dict(config, analysis="practical-rule", home=home.name), started, time.perf_counter() - clock,
                        {"numpy": np.__version__, "pandas": pd.__version__})
    record["rho_star_s_per_mb"] = {"q25": q25 * BYTES_PER_MB, "median": rho * BYTES_PER_MB, "q75": q75 * BYTES_PER_MB}
    (folder / "practical_rule.json").write_text(json.dumps(record, indent=2) + "\n")
    print("saved:", (folder / "practical_rule.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
