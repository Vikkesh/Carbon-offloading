"""Checks that stored plans are found only for exactly the problem they were made for."""
import dataclasses

import numpy as np
import pytest

from carbon_offloading.methods.interface import Context, Plan
from carbon_offloading.methods.stored import StoredPlans, fingerprint, plan_line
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
