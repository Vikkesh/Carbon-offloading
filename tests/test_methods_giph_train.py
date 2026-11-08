"""Checks GiPH's training rule (SCOPE.md section 7): keep the check with the highest mean gain, stop after `patience`
checks in a row without a new best. Run in GiPH's environment."""
import itertools
import json

import pytest

pytest.importorskip("dgl")

import torch  # noqa: E402

from carbon_offloading.data.carbon import load_carbon  # noqa: E402
from carbon_offloading.data.latency import load_rtt  # noqa: E402
from carbon_offloading.data.sites import main_setup  # noqa: E402
from carbon_offloading.experiments.cases import sized  # noqa: E402
from carbon_offloading.experiments.training_cases import Draw  # noqa: E402
from carbon_offloading.methods.giph import train as training  # noqa: E402
from carbon_offloading.methods.giph.method import GiPH  # noqa: E402
from carbon_offloading.workloads import daggen  # noqa: E402

# an E0 design-time job in a training hour
DRAW = Draw(job=sized(daggen.generate(10, 900000), "balanced"), job_type="balanced", source="daggen 900000", hour=12,
            sites=main_setup(), edge_cores=8, e_net_kwh_per_gb=0.008, alpha=1.25)


def test_keeps_the_best_check_and_stops_after_patience_checks_without_one(tmp_path, monkeypatch):
    gains = iter([0.2, 1.0, 0.9, 1.5, 1.4, 1.5, 9.9])  # checks after 0, 1, 2, ... runs
    monkeypatch.setattr(training, "validate", lambda giph, cases: {"mean_gain": next(gains)})
    torch.manual_seed(0)
    outcome = training.train(GiPH("carbon"), itertools.repeat(DRAW), [DRAW], load_carbon(), load_rtt(), runs=50,
                             check_every=1, patience=2, out=tmp_path)
    # new bests after 0, 1 and 3 runs; after 4 and 5 runs (1.4, then 1.5 again) none, so training stops at 5
    assert outcome["runs"] == 5 and outcome["best"] == {"run": 3, "mean_gain": 1.5}
    checks = [line for line in map(json.loads, open(tmp_path / "log.jsonl")) if "mean_gain" in line]
    assert [check["best"] for check in checks] == [True, True, False, True, False, False]
    assert all((tmp_path / "checkpoints" / "run_{}.pt".format(run)).exists() for run in range(6))


def test_learning_rate_choice_and_run_names():
    assert training.best_rate({0.003: 1.1, 0.01: 1.9, 0.03: 2.6}) == 0.03
    assert training.best_rate({0.03: 2.0, 0.003: 2.0, 0.01: 1.0}) == 0.003  # ties go to the lower rate
    assert training.run_name("carbon", 0.003, 0) == "carbon-lr0.003-seed0"


def test_the_comparison_training_has_its_own_folder():
    assert training.run_name("carbon", 0.01, 0, carbon_change=False) == "carbon-lr0.01-seed0-without-carbon-change"
