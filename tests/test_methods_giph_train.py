"""Checks GiPH's training rule (SCOPE.md section 7): keep the check with the highest mean gain, stop after `patience`
checks in a row without a new best; and that a stopped training carries on exactly. Run in GiPH's environment."""
import dataclasses
import itertools
import json
import random
from pathlib import Path

import numpy as np

import pytest

pytest.importorskip("dgl")

import torch  # noqa: E402

from carbon_offloading.data.carbon import load_carbon  # noqa: E402
from carbon_offloading.data.latency import load_rtt  # noqa: E402
from carbon_offloading.data.sites import main_setup  # noqa: E402
from carbon_offloading.experiments.cases import sized  # noqa: E402
from carbon_offloading.experiments.training_cases import ALPHAS, Draw  # noqa: E402
from carbon_offloading.methods.giph import train as training  # noqa: E402
from carbon_offloading.methods.giph.method import GiPH, InvalidNumbers  # noqa: E402
from carbon_offloading.workloads import daggen  # noqa: E402

# an E0 design-time job in a training hour
DRAW = Draw(job=sized(daggen.generate(10, 900000), "balanced"), job_type="balanced", source="daggen 900000", hour=12,
            sites=main_setup(), edge_cores=8, e_net_kwh_per_gb=0.008, alpha=1.25)
DRAWS = [dataclasses.replace(DRAW, hour=hour, alpha=alpha) for hour, alpha in zip(range(12, 18), ALPHAS + (1.25,))]
TIMINGS = ("seconds", "validation_seconds")


class Shutdown(Exception):
    """Stands in for the laptop being switched off."""


def stopping(draws, after):
    """The draws, until the laptop is switched off while the run after `after` is drawn."""
    yield from draws[:after]
    raise Shutdown


def train_into(out, draws, seed, settings=None):
    """6 runs of GiPH-carbon, checked after 0 and 4 runs and saving its progress every 2 runs."""
    torch.manual_seed(seed)
    giph = GiPH("carbon")
    outcome = training.train(giph, draws, [DRAW], load_carbon(), load_rtt(), runs=6, check_every=4, patience=5,
                             resume_every=2, out=out, settings=settings or {"runs": 6}, session={"code": "test"})
    return giph, outcome


def without_timings(lines):
    return [{key: value for key, value in line.items() if key not in TIMINGS} for line in lines]


def same_tensors(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def test_keeps_the_best_check_and_stops_after_patience_checks_without_one(tmp_path, monkeypatch):
    gains = iter([0.2, 1.0, 0.9, 1.5, 1.4, 1.5, 9.9])  # checks after 0, 1, 2, ... runs
    monkeypatch.setattr(training, "validate", lambda giph, cases: {"mean_gain": next(gains)})
    torch.manual_seed(0)
    outcome = training.train(GiPH("carbon"), itertools.repeat(DRAW), [DRAW], load_carbon(), load_rtt(), runs=50,
                             check_every=1, patience=2, resume_every=1, out=tmp_path, settings={}, session={})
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


def test_a_stopped_training_carries_on_exactly(tmp_path):
    straight, outcome = train_into(tmp_path / "straight", iter(DRAWS), seed=0)
    with pytest.raises(Shutdown):
        train_into(tmp_path / "stopped", stopping(DRAWS, after=3), seed=0)  # last saved after run 2
    random.seed(1)
    np.random.seed(1)  # a new process: carrying on must put the saved random-number states back
    resumed, again = train_into(tmp_path / "stopped", iter(DRAWS), seed=1)
    assert same_tensors(straight.agent.embedding.state_dict(), resumed.agent.embedding.state_dict())
    assert same_tensors(straight.agent.policy.state_dict(), resumed.agent.policy.state_dict())
    adam, adam_again = straight.agent.optim.state_dict()["state"], resumed.agent.optim.state_dict()["state"]
    assert adam.keys() == adam_again.keys() and all(same_tensors(adam[k], adam_again[k]) for k in adam)
    logs = [without_timings(map(json.loads, open(tmp_path / name / "log.jsonl"))) for name in ("straight", "stopped")]
    assert logs[0] == logs[1] and len(logs[0]) == 8  # 6 runs and 2 checks; the stopped run 3 was redone once
    assert without_timings([outcome["best"]]) == without_timings([again["best"]]) and again["runs"] == 6
    for run in (0, 4):
        saved = [torch.load(tmp_path / name / "checkpoints" / "run_{}.pt".format(run))
                 for name in ("straight", "stopped")]
        assert same_tensors(saved[0]["policy"], saved[1]["policy"])
    assert [session["from_run"] for session in again["sessions"]] == [0, 2]
    assert not list(tmp_path.glob("*/*.tmp"))


def test_carrying_on_with_other_settings_is_refused(tmp_path):
    train_into(tmp_path, iter(DRAWS), seed=0)
    with pytest.raises(ValueError, match="runs"):
        train_into(tmp_path, iter(DRAWS), seed=0, settings={"runs": 7})


def test_checks_must_fall_on_saves(tmp_path):
    with pytest.raises(ValueError):
        training.train(GiPH("carbon"), iter(DRAWS), [], None, None, runs=6, check_every=3, patience=5,
                       resume_every=2, out=tmp_path, settings={}, session={})


def test_the_log_is_cut_back_to_the_saved_run(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"run": 0, "mean_gain": 0.1}\n{"run": 1}\n{"run": 2}\n{"run": 3}\n{"ru')  # cut off mid-write
    training.keep_log(path, done=2)
    assert [json.loads(line)["run"] for line in open(path)] == [0, 1, 2]


def test_a_training_ends_at_its_first_invalid_number_and_keeps_its_best_check(tmp_path, monkeypatch):
    gains = iter([0.2, 1.0, 0.5])  # checks after 0, 2 and 4 runs
    monkeypatch.setattr(training, "validate", lambda giph, cases: {"mean_gain": next(gains)})
    torch.manual_seed(0)
    giph = GiPH("carbon")
    learn, calls = giph.train, []

    def train(cases):  # run 5's update leaves an invalid number
        calls.append(len(calls) + 1)
        if calls[-1] == 5:
            raise InvalidNumbers("GiPH's network after a learning update")
        return learn(cases)

    giph.train = train
    outcome = training.train(giph, iter(DRAWS), [DRAW], load_carbon(), load_rtt(), runs=6, check_every=2, patience=5,
                             resume_every=1, out=tmp_path, settings={}, session={})
    assert outcome["runs"] == 5 and outcome["best"] == {"run": 2, "mean_gain": 1.0}
    assert outcome["invalid_numbers"] == {"run": 5, "during": "a training run",
                                          "in": "GiPH's network after a learning update"}
    assert json.loads(open(tmp_path / "log.jsonl").readlines()[-1]) == {"run": 5,
                                                                        "invalid_numbers": outcome["invalid_numbers"]}
    assert torch.load(tmp_path / "resume.pt")["progress"]["done"] == 4  # nothing after the invalid number is saved


def test_invalid_numbers_in_a_check_end_the_training_too(tmp_path, monkeypatch):
    results = iter([{"mean_gain": 0.2}, InvalidNumbers("GiPH's move probabilities")])

    def validate(giph, cases):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(training, "validate", validate)
    torch.manual_seed(0)
    outcome = training.train(GiPH("carbon"), iter(DRAWS), [DRAW], load_carbon(), load_rtt(), runs=6, check_every=2,
                             patience=5, resume_every=1, out=tmp_path, settings={}, session={})
    assert outcome["runs"] == 2 and outcome["best"] == {"run": 0, "mean_gain": 0.2}
    assert outcome["invalid_numbers"] == {"run": 2, "during": "a check", "in": "GiPH's move probabilities"}


def test_every_giph_config_says_which_training_changes_are_on():
    configs = Path(__file__).parents[1] / "configs"
    trainings = [json.loads(path.read_text()) for path in sorted(configs.glob("giph*.json"))]
    trainings = [config for config in trainings if "runs" in config]  # the training configs
    assert len(trainings) == 3
    for config in trainings:
        assert isinstance(config["return_normalisation"], bool) and config["entropy_weight"] >= 0, config["name"]
    original = json.loads((configs / "giph-before-return-normalisation.json").read_text())
    assert (original["return_normalisation"], original["entropy_weight"]) == (False, 0.0)
    assert original["name"] == "giph-before-return-normalisation"  # where its round 1 is
