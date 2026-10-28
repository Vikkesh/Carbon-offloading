"""Checks for scoring plans (SCOPE.md 5.4, 6.2 change 5) on a platform small enough to time by hand."""
import numpy as np
import pytest

from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.experiments.cases import MAIN_SETUP, Case, sized
from carbon_offloading.experiments.runner import Condition, run, score_case
from carbon_offloading.methods.registry import METHODS
from carbon_offloading.workloads import daggen
from carbon_offloading.workloads.job_types import JOB_TYPES
from toy import DIRTY_X, ONE, TWO_CLOUDS

CASE = Case(test_set="daggen", position=0, hour=0, job_type="balanced", job=ONE, source="toy", setup=MAIN_SETUP)


def rows_by_method(condition, names):
    rows = score_case(CASE, TWO_CLOUDS, DIRTY_X, condition, [METHODS[name]() for name in names])
    return {row["method"]: row for row in rows}


def test_savings_are_against_heft_and_the_allowance_is_checked():
    rows = rows_by_method(Condition(alpha=1.25, plan_e_net=0.008, score_e_net=0.008, edge_cores=8),
                          ["heft", "slack-greedy", "all-local"])
    assert rows["heft"]["saving"] == 0.0 and rows["heft"]["within_allowance"]
    assert rows["slack-greedy"]["saving"] > 0.5 and rows["slack-greedy"]["within_allowance"]  # on Y, at 5.0 s
    assert rows["all-local"]["makespan_s"] == pytest.approx(40.0) and not rows["all-local"]["within_allowance"]


def test_safety_net_replaces_plans_dirtier_than_heft():
    # the phone runs the step for 40 s at 1.5 W on a 200 g/kWh grid: more carbon than HEFT's plan on X
    row = rows_by_method(Condition(1.25, 0.008, 0.008, 8), ["all-local"])["all-local"]
    assert row["saving"] < 0 and row["safety_net_used"]
    assert row["saving_with_net"] == 0.0 and row["within_allowance_with_net"]


def test_plans_use_the_assumed_value_and_carbon_the_tested_one():
    rows = rows_by_method(Condition(1.25, plan_e_net=0.0, score_e_net=0.06, edge_cores=8), ["slack-greedy"])
    row = rows["slack-greedy"]
    assert row["carbon_g"] == pytest.approx(job_carbon(ONE, TWO_CLOUDS, np.array([2]), DIRTY_X, 0.06).total)


def test_exact_optimum_reports_its_proof_and_bound():
    row = rows_by_method(Condition(1.25, 0.008, 0.008, 8), ["exact-optimum"])["exact-optimum"]
    assert row["proven_optimal"] == 1.0 and row["carbon_bound_g"] == pytest.approx(row["carbon_g"], rel=1e-6)


def test_parallel_run_scores_every_case_with_every_method():
    # design-time jobs (E0 seeds) in training hours, through the same worker processes the experiments use
    cases = [Case("daggen", i, 12 + 24 * i, job_type, sized(daggen.generate(20, 900000 + i), job_type), "e0",
                  MAIN_SETUP) for i in range(3) for job_type in JOB_TYPES]
    names = ["heft", "slack-greedy", "whole-job", "random"]
    results = list(run(cases, names, Condition(1.25, 0.008, 0.008, 8), workers=2))
    assert len(results) == len(cases)
    assert all([row["method"] for row in rows] == names for rows in results)
    assert all(row["within_allowance"] for rows in results for row in rows if row["method"] != "random")
