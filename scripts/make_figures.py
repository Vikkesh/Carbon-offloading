"""Make the paper's figures from the result files (docs/SCOPE.md section 18, "Figures and tables").

Writes each figure as a PDF (for the paper) and a PNG (for viewing) to results/paper/figures/ (analysis/figures.py).
Their numbers are in the tables (scripts/make_tables.py).

Usage:  .venv/bin/python scripts/make_figures.py
"""
import pandas as pd

from carbon_offloading.analysis import figures
from carbon_offloading.analysis.tables import RULE
from carbon_offloading.experiments.record import ROOT

RESULTS = ROOT / "results"
OUT = RESULTS / "paper" / "figures"
MAIN = [RULE, "giph", "whole-job", "slack-greedy"]  # the methods the claims compare
RULES = [RULE, "whole-job", "slack-greedy"]  # where GiPH wasn't tested (SCOPE.md section 7)
ALPHAS = {1.0: "e8-alpha1.0", 1.1: "e8-alpha1.1", 1.25: "e2", 1.5: "e8-alpha1.5", 2.0: "e8-alpha2.0"}
E_NETS = {0.0: "e3-enet0", 0.008: "e2", 0.06: "e3-enet0.06"}


def read(folder: str, name: str = "summary.csv") -> pd.DataFrame:
    return pd.read_csv(RESULTS / folder / name, dtype={"source": str})


def optimum(folders):
    return {value: read(folder + "-optimum") for value, folder in folders.items()}


def trainings(root: str, objective: str, rate: str):
    return [RESULTS / root / "{}-lr{}-seed{}".format(objective, rate, seed) for seed in range(3)]


def main():
    figures.style()
    OUT.mkdir(parents=True, exist_ok=True)
    e2 = read("e2")
    made = {
        "f1_savings_spread": figures.savings_spread(read("e2", "cases.csv"), MAIN + ["giph-carbon-blind"]),
        "f2_job_types": figures.job_types(e2, MAIN),
        "f3_network_energy": figures.condition_panels(
            {value: read(folder) for value, folder in E_NETS.items()}, optimum(E_NETS), RULES,
            "network energy (kWh/GB)", ticks=["0", "0.008", "0.06"]),
        "f3b_break_even": figures.break_even(read("break-even"), estimates=(0.008, 0.06)),
        "f4_allowance": figures.condition_panels(
            {value: read(folder) for value, folder in ALPHAS.items()}, optimum(ALPHAS), RULES,
            "latency allowance (alpha x HEFT's makespan)", numeric=True,
            ticks=["1.0", "1.1", "1.25", "1.5", "2.0"], reference="carbon-greedy"),
        "f5_carbon_gap": figures.carbon_gap(read("e6b", "gap_summary.csv"), MAIN),
        "f6_scale": figures.scale(
            {k: read("e9-setups-{}".format(k)) for k in (2, 4, 6, 8, 10)},
            {10: ("daggen-10", read("e9-sizes")), 20: ("daggen", e2), 30: ("daggen-30", read("e9-sizes")),
             40: ("daggen-40", read("e9-sizes")), 50: ("daggen-50", read("e9-sizes"))},
            read("e2", "alibaba_by_size.csv"), RULES),
        "f7_giph_training": figures.training({
            "giph": {"ours": trainings("giph", "carbon", "0.003"),
                     "original": trainings("giph-before-return-normalisation", "carbon", "0.03")},
            "giph-carbon-blind": {"ours": trainings("giph", "makespan", "0.003"),
                                  "original": trainings("giph-before-return-normalisation", "makespan", "0.003")}}),
        "f8_critical_path": figures.critical_path(e2, [RULE, "giph-seed0", "giph-seed1", "giph-seed2", "whole-job",
                                                       "slack-greedy"]),
    }
    for name, figure in made.items():
        figure.savefig(OUT / (name + ".pdf"))
        figure.savefig(OUT / (name + ".png"), dpi=200)
    print("saved {} figures to {}".format(len(made), OUT.relative_to(ROOT)))


if __name__ == "__main__":
    main()
