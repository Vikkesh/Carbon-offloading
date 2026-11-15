"""Make the paper's tables from the result files (docs/SCOPE.md section 18, "Figures and tables").

Reads the results of E0, E2, E3, E5, E6a, E6b, the exact optimum's runs, C2's break-even network energy, C4's
practical rule and GiPH's trainings, and writes one CSV per table to results/paper/tables/, with savings and shares
in percent (analysis/tables.py). The Alibaba test jobs whose call-graph shape is new are found with
analysis/shapes.py.

Usage:  .venv/bin/python scripts/make_tables.py
"""
import json

import pandas as pd

from carbon_offloading.analysis import tables
from carbon_offloading.analysis.shapes import new_shape_requests
from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.experiments.cases import held_out_hours, requests_by_start
from carbon_offloading.experiments.record import ROOT
from carbon_offloading.methods.stored import GIPH_METHODS
from carbon_offloading.workloads import alibaba

RESULTS = ROOT / "results"
OUT = RESULTS / "paper" / "tables"
SETTINGS = {"E2": "main", "E6b": "random"}  # unseen hours in the main setup; unseen setups
GIPH_VERSIONS = {"ours": "giph", "return normalisation alone (stopped)": "giph-return-normalisation",
                 "original": "giph-before-return-normalisation"}


def read(folder: str, name: str = "summary.csv") -> pd.DataFrame:
    return pd.read_csv(RESULTS / folder / name, dtype={"source": str})


def record(folder: str, name: str) -> dict:
    return json.loads((RESULTS / folder / name).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {"E2": read("e2"), "E6b": read("e6b")}
    cases = {"E2": read("e2", "cases.csv"), "E6b": read("e6b", "cases.csv")}
    jobs = alibaba.load_jobs(seed=0)
    usable = requests_by_start(jobs, alibaba.start_times())
    test_jobs = len(held_out_hours(load_carbon()))
    new = new_shape_requests(jobs, usable[:-test_jobs], usable[-test_jobs:])
    print("Alibaba test jobs whose shape is new:", len(new))

    made = {
        "main_comparison": tables.main_comparison(summaries, SETTINGS),
        "c1": tables.c1(summaries["E2"], cases["E2"]),
        "critical_path": tables.critical_path(summaries["E2"]),
        "c2": tables.c2({0.0: read("e3-enet0"), 0.008: summaries["E2"], 0.06: read("e3-enet0.06")}),
        "c2_break_even": read("break-even"),
        "c3_share": tables.c3_share(read("e2", "share_of_optimum.csv")),
        "c3_verdict": tables.c3_verdict(summaries, SETTINGS),
        "c3_new_shapes": tables.new_shapes(cases, new),
        "c3_optimum_record": tables.optimum_record(read("e2-optimum", "cases.csv")),
        "c4": tables.c4(read("e2-optimum", "practical_rule.csv")),
        "c4_threshold": pd.DataFrame([record("e2-optimum", "practical_rule.json")["rho_star_s_per_mb"]]),
        "robustness": tables.robustness({
            "E2 (8 edge cores)": summaries["E2"], "E5: 2 edge cores": read("e5-cores2"),
            "E5: 32 edge cores": read("e5-cores32"), "E6a: without France": read("e6a-without-fr"),
            "E6a: without France, Finland and Switzerland": read("e6a-without-fr-fi-ch")}),
        "giph_training": tables.training_history(
            {version: RESULTS / folder for version, folder in GIPH_VERSIONS.items()},
            json.loads((ROOT / "configs" / "giph.json").read_text())["runs"]),
        "giph_learning_rates": tables.learning_rates({version: RESULTS / folder / "learning_rates.json"
                                                      for version, folder in GIPH_VERSIONS.items()
                                                      if (RESULTS / folder / "learning_rates.json").exists()}),
        "giph_runs_per_job": read("giph/runs-per-job"),
        "giph_seeds": tables.seed_results(summaries, SETTINGS),
        "giph_versions": tables.gain_over_whole_job(cases, list(GIPH_METHODS) + [tables.RULE]),
        "e0_moving_pays": tables.e0(record("e0", "results.json")),
        "e0_cleanest": tables.e0_cleanest(record("e0", "results.json")),
    }
    for name, table in made.items():
        table.to_csv(OUT / (name + ".csv"), index=False)
    print("saved {} tables to {}".format(len(made), OUT.relative_to(ROOT)))


if __name__ == "__main__":
    main()
