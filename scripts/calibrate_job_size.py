"""Calibrate the job-size multiplier (docs/SCOPE.md 5.4) and save it with its exact config.

The multiplier is the k at which HEFT's median makespan, pooled over the three job types, is 1 s in the
main setup. It is calibrated on E0's design-time jobs, which are never used for training or testing, and
pinned in parameters.py. Rerun it whenever a parameter that affects timing changes.

Usage:  .venv/bin/python scripts/calibrate_job_size.py [--config configs/calibration.json]
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from carbon_offloading import parameters
from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import main_setup
from carbon_offloading.env.platform import build_platform
from carbon_offloading.experiments.calibration import calibrate_multiplier, median_heft_makespan
from carbon_offloading.workloads import daggen
from carbon_offloading.workloads.job_types import JOB_TYPES, scale_to_ccr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "calibration" / "job_size.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "calibration.json")
    config = json.loads(parser.parse_args().config.read_text())

    platform = build_platform(main_setup(), load_rtt(), edge_cores=config["edge_cores"])
    seeds = range(config["first_seed"], config["first_seed"] + config["jobs"])
    raw = [daggen.generate(config["steps"], seed) for seed in seeds]
    typed = {name: [scale_to_ccr(job, ccr) for job in raw] for name, ccr in JOB_TYPES.items()}
    pooled = [job for jobs in typed.values() for job in jobs]

    k = calibrate_multiplier(pooled, platform, config["target_median_makespan_s"])
    medians = {name: median_heft_makespan(jobs, platform, k) for name, jobs in typed.items()}
    result = {
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "parameters": {name: getattr(parameters, name) for name in dir(parameters) if name.isupper()},
        "multiplier": k,
        "median_heft_makespan_s": {**medians, "all": median_heft_makespan(pooled, platform, k)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print("multiplier k = {:.5g}".format(k))
    for name, value in result["median_heft_makespan_s"].items():
        print("  median HEFT makespan, {:14s} {:.3f} s".format(name, value))
    print("saved:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
