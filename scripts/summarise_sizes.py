"""E9: summarise an experiment's Alibaba results per size band (10-19, 20-29, 30-39 and 40-50 steps).

Reads results/<name>/cases.csv and writes results/<name>/alibaba_by_size.csv (docs/SCOPE.md section 7).

Usage:  .venv/bin/python scripts/summarise_sizes.py --results results/<name>
"""
import argparse
from pathlib import Path

import pandas as pd

from carbon_offloading.analysis.sizes import by_size_band
from carbon_offloading.experiments.cases import ALIBABA_SIZE_SEED
from carbon_offloading.workloads import alibaba


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    out = parser.parse_args().results
    rows = pd.read_csv(out / "cases.csv", dtype={"source": str})
    steps = {trace_id: job.n_steps for trace_id, job in alibaba.load_jobs(seed=ALIBABA_SIZE_SEED).items()}
    by_size_band(rows, steps).to_csv(out / "alibaba_by_size.csv", index=False)
    print("saved:", out / "alibaba_by_size.csv")


if __name__ == "__main__":
    main()
