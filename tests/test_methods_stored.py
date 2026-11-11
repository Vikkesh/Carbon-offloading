"""Checks that stored plans are found only for exactly the problem they were made for."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from carbon_offloading.methods.interface import Context, Plan
from carbon_offloading.methods.stored import GIPH_METHODS, StoredPlans, fingerprint, plan_line, planned_cases
from toy import CHAIN, DIRTY_X, ONE, TWO_CLOUDS

CONTEXT = Context(TWO_CLOUDS, DIRTY_X, 0.008, 1.25, seed=5)


def test_any_change_to_the_problem_changes_the_fingerprint():
    key = fingerprint(ONE, CONTEXT)
    changed = [dataclasses.replace(CONTEXT, seed=6), dataclasses.replace(CONTEXT, alpha=1.5),
               dataclasses.replace(CONTEXT, e_net_kwh_per_gb=0.06), dataclasses.replace(CONTEXT, intensity=DIRTY_X + 1),
               dataclasses.replace(CONTEXT, platform=dataclasses.replace(TWO_CLOUDS, cores=(1, None, None)))]
    assert all(fingerprint(ONE, context) != key for context in changed)
    assert fingerprint(dataclasses.replace(ONE, work=ONE.work * 2), CONTEXT) != key
    assert fingerprint(ONE, dataclasses.replace(CONTEXT)) == key


def test_load_and_look_up(tmp_path):
    path = tmp_path / "plans.jsonl"
    path.write_text(plan_line(ONE, CONTEXT, Plan(np.array([2]), {"seconds": 1.5}), {"position": 0}) + "\n")
    stored = StoredPlans()
    stored.load(path)
    plan = stored.predict(ONE, CONTEXT)
    assert list(plan.placement) == [2] and plan.notes == {"seconds": 1.5}
    with pytest.raises(KeyError):
        stored.predict(CHAIN, CONTEXT)


def test_planned_cases_carry_on_after_a_stop(tmp_path):
    path = tmp_path / "giph-seed0.jsonl"
    assert planned_cases(path) == set()  # nothing planned yet
    path.write_text('{"test_set": "daggen", "position": 0, "job_type": "balanced", "setup": -1, "key": "a"}\n'
                    '{"test_set": "daggen", "position": 1, "job_type": "balanced", "setup": -1, "key": "b"}\n'
                    '{"test_set": "daggen", "posi')  # the stop cut off the third plan mid-write
    assert planned_cases(path) == {("daggen", 0, "balanced", -1), ("daggen", 1, "balanced", -1)}
    assert path.read_text().count("\n") == 2 and path.read_text().endswith("\n")  # the cut-off line is gone


def test_the_approved_test_plans():
    config = json.loads((Path(__file__).parents[1] / "configs" / "giph-test-plans.json").read_text())
    plans = {(plan["config"], plan["name"]): plan for plan in config["plans"]}
    final = [name for name in GIPH_METHODS if not name.startswith("giph-original")]
    assert set(plans) == ({("configs/e2.json", name) for name in GIPH_METHODS}
                          | {("configs/e6b.json", name) for name in final})
    folders = {"giph": ("results/giph/carbon-lr0.003", "carbon"),
               "giph-carbon-blind": ("results/giph/makespan-lr0.003", "makespan"),
               "giph-original": ("results/giph-before-return-normalisation/carbon-lr0.03", "carbon")}
    for (_, name), plan in plans.items():
        model, seed = name.rsplit("-seed", 1)
        assert plan["model"] == "{}-seed{}/model.pt".format(folders[model][0], seed)
        assert plan["objective"] == folders[model][1]
