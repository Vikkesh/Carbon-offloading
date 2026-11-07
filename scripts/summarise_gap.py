"""E6b: summarise a random-setup experiment's savings against each case's carbon gap within reach.

Reads results/<name>/cases.csv and run.json, and writes results/<name>/gap_summary.csv (docs/SCOPE.md 5.4,
"Carbon gap within reach").

Usage:  .venv/bin/python scripts/summarise_gap.py --results results/<name>
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from carbon_offloading.analysis.carbon_gap import savings_by_gap, with_gaps
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.experiments.cases import MAIN_SETUP, case_setups


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    out = parser.parse_args().results
    config = json.loads((out / "run.json").read_text())["config"]
    rows = pd.read_csv(out / "cases.csv", dtype={"source": str})
    rows = rows[rows["setup"] != MAIN_SETUP]
    trace = load_carbon()
    table = savings_by_gap(with_gaps(rows, case_setups(trace), trace, load_rtt(), config["edge_cores"]))
    table.to_csv(out / "gap_summary.csv", index=False)
    print("saved:", out / "gap_summary.csv")


if __name__ == "__main__":
    main()
