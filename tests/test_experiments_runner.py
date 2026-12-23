"""Checks for scoring plans (SCOPE.md 5.4) on a platform small enough to time by hand."""
import numpy as np
import pytest

from carbon_offloading.env.carbon import job_carbon
from carbon_offloading.experiments.cases import MAIN_SETUP, Case, sized
from carbon_offloading.experiments.runner import Condition, run, score_case
from carbon_offloading.methods.interface import Context, Plan
from carbon_offloading.methods.registry import METHODS
from carbon_offloading.methods.stored import GIPH_METHODS, StoredPlans, plan_line
from carbon_offloading.workloads import daggen
from carbon_offloading.workloads.job_types import JOB_TYPES
from needs import needs_daggen, needs_data
from toy import DIRTY_X, ONE, TWO_CLOUDS

CASE = Case(test_set="daggen", position=0, hour=0, job_type="balanced", job=ONE, source="toy", setup=MAIN_SETUP)


def rows_by_method(condition, names):
    rows = score_case(CASE, TWO_CLOUDS, DIRTY_X, condition, [METHODS[name]() for name in names])
    return {row["method"]: row for row in rows}


def test_savings_are_against_heft_and_the_allowance_is_checked():
    rows = rows_by_method(Condition(alpha=1.25, e_net=0.008, edge_cores=8),
                          ["heft", "slack-greedy", "all-local"])
    assert rows["heft"]["saving"] == 0.0 and rows["heft"]["within_allowance"]
    assert rows["slack-greedy"]["saving"] > 0.5 and rows["slack-greedy"]["within_allowance"]  # on Y, at 5.0 s
    assert rows["all-local"]["makespan_s"] == pytest.approx(40.0) and not rows["all-local"]["within_allowance"]


def test_plans_dirtier_than_heft_are_reported_as_they_are():
    # the phone runs the step for 40 s at 1.5 W on a 200 g/kWh grid: more carbon than HEFT's plan on X
    row = rows_by_method(Condition(1.25, 0.008, 8), ["all-local"])["all-local"]
    assert row["saving"] < 0 and row["carbon_g"] > row["heft_carbon_g"]


def test_plans_and_carbon_use_the_conditions_network_energy():
    row = rows_by_method(Condition(1.25, e_net=0.06, edge_cores=8), ["slack-greedy"])["slack-greedy"]
    assert row["carbon_g"] == pytest.approx(job_carbon(ONE, TWO_CLOUDS, np.array([2]), DIRTY_X, 0.06).total)


def test_exact_optimum_reports_its_proof_and_bound():
    row = rows_by_method(Condition(1.25, 0.008, 8), ["exact-optimum"])["exact-optimum"]
    assert row["proven_optimal"] == 1.0 and row["carbon_bound_g"] == pytest.approx(row["carbon_g"], rel=1e-6)


def test_stored_plans_are_scored_like_any_method(tmp_path):
    # a plan made elsewhere for exactly this case and condition: the step on Y, after 3 s of planning
    context = Context(TWO_CLOUDS, DIRTY_X, 0.008, 1.25, CASE.seed)
    plan = plan_line(ONE, context, Plan(np.array([2]), {"seconds": 3.0}), {})
    (tmp_path / "giph-seed0.jsonl").write_text(plan + "\n")
    giph = METHODS["giph-seed0"]()
    giph.load(tmp_path / "giph-seed0.jsonl")
    row, = score_case(CASE, TWO_CLOUDS, DIRTY_X, Condition(1.25, 0.008, 8), [giph])
    assert row["carbon_g"] == pytest.approx(job_carbon(ONE, TWO_CLOUDS, np.array([2]), DIRTY_X, 0.008).total)
    assert row["seconds"] == 3.0  # the method's own planning time, not the lookup's


@needs_data
@needs_daggen
def test_parallel_run_scores_every_case_with_every_method(tmp_path):
    # design-time jobs (E0 seeds) in training hours, through the same worker processes the experiments use
    cases = [Case("daggen", i, 12 + 24 * i, job_type, sized(daggen.generate(20, 900000 + i), job_type), "e0",
                  MAIN_SETUP) for i in range(3) for job_type in JOB_TYPES]
    names = ["heft", "slack-greedy", "whole-job", "random"]
    results = list(run(cases, names, Condition(1.25, 0.008, 8), workers=2, plans=tmp_path))
    assert len(results) == len(cases)
    assert all([row["method"] for row in rows] == names for rows in results)
    assert all(row["within_allowance"] for rows in results for row in rows if row["method"] != "random")
    assert all(row["seconds"] > 0 for rows in results for row in rows)
    assert all(row["saving_critical"] + row["saving_off_critical"] == pytest.approx(row["saving"], abs=1e-12)
               for rows in results for row in rows)
    assert all(row["saving_critical"] == row["saving_off_critical"] == 0.0
               for rows in results for row in rows if row["method"] == "heft")


@needs_data
@needs_daggen
def test_parallel_run_goes_without_the_removed_zones(tmp_path):
    # design-time E0 jobs: without France, Finland and Switzerland the whole-job rule loses its cleanest options, so
    # its carbon can only stay or rise, and rises where it had used them
    cases = [Case("daggen", i, 12 + 24 * i, "compute-heavy", sized(daggen.generate(20, 900000 + i), "compute-heavy"),
                  "e0", MAIN_SETUP) for i in range(3)]
    full = list(run(cases, ["whole-job"], Condition(1.25, 0.008, 8), workers=2, plans=tmp_path))
    reduced = list(run(cases, ["whole-job"], Condition(1.25, 0.008, 8, removed_zones=("FR", "FI", "CH")), workers=2,
                       plans=tmp_path))
    assert all(row["within_allowance"] for rows in reduced for row in rows)
    before, after = [rows[0]["carbon_g"] for rows in full], [rows[0]["carbon_g"] for rows in reduced]
    assert all(b <= a for b, a in zip(before, after)) and any(b < a for b, a in zip(before, after))


def test_every_tested_giph_model_is_a_stored_plans_method():
    assert len(GIPH_METHODS) == 9 and all(isinstance(METHODS[name](), StoredPlans) for name in GIPH_METHODS)
    assert all(METHODS[name]().name == name for name in GIPH_METHODS)
