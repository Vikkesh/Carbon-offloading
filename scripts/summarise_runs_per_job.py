"""GiPH's runs-per-job check: summarise results/<name>/runs-per-job/<training>.csv (docs/SCOPE.md 6.2, change 7).

Writes results/<name>/runs-per-job/summary.csv and prints how many points of median saving 1, 5 and 10 runs per
job add over the test procedure's 2, averaged over GiPH-carbon's seeds. If 5 or 10 runs add more than half a
point, the author decides before any test run.

Usage:  .venv/bin/python scripts/summarise_runs_per_job.py --results results/<name>
"""
import argparse
from pathlib import Path

import pandas as pd

from carbon_offloading.analysis.giph_runs import LIMIT, TEST_RUNS, extra_runs, summarise_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    out = parser.parse_args().results / "runs-per-job"
    rows = pd.concat([pd.read_csv(path, dtype={"source": str}).assign(training=path.stem)
                      for path in sorted(out.glob("*.csv")) if path.name != "summary.csv"])
    summary = summarise_runs(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))
    carbon = sorted(training for training in summary["training"].unique() if training.startswith("carbon-"))
    extra = extra_runs(summary, carbon)
    print("points of median saving over {} runs, averaged over {}: {}".format(
        TEST_RUNS, ", ".join(carbon), ", ".join("{} runs {:+.2f}".format(runs, gain) for runs, gain in extra.items())))
    if any(gain > LIMIT for runs, gain in extra.items() if runs > TEST_RUNS):
        print("more runs add more than {} points: the author decides before any test run".format(LIMIT))
    print("saved:", out / "summary.csv")


if __name__ == "__main__":
    main()
