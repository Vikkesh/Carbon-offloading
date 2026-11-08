"""C3: summarise how much of the best possible saving each method captures, on the exact optimum's small-job set.

Reads a run's cases and its matching optimum run's cases, checks they share the condition, and writes
results/<name>/share_of_optimum.csv (docs/SCOPE.md 5.4, "Share of the optimum").

Usage:  .venv/bin/python scripts/summarise_optimum.py --results results/<name> --optimum results/<name>-optimum
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from carbon_offloading.analysis.optimum import share_of_optimum

CONDITION = ("alpha", "e_net", "edge_cores", "removed_zones", "setup_size")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--optimum", type=Path, required=True)
    args = parser.parse_args()
    configs = [json.loads((folder / "run.json").read_text())["config"] for folder in (args.results, args.optimum)]
    for key in CONDITION:
        if configs[0].get(key) != configs[1].get(key):
            raise SystemExit("the runs differ in {}: {} and {}".format(key, configs[0].get(key), configs[1].get(key)))
    rows, optimum = (pd.read_csv(folder / "cases.csv", dtype={"source": str})
                     for folder in (args.results, args.optimum))
    share_of_optimum(rows, optimum).to_csv(args.results / "share_of_optimum.csv", index=False)
    print("saved:", args.results / "share_of_optimum.csv")


if __name__ == "__main__":
    main()
