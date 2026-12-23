"""Checks that the test sets follow SCOPE.md section 7 (structure only; no method is run on them)."""
import numpy as np
import pytest

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.experiments import cases as case_sets
from carbon_offloading.parameters import JOB_SIZE_MULTIPLIER
from carbon_offloading.workloads import alibaba, daggen
from carbon_offloading.workloads.job import Job
from carbon_offloading.workloads.job_types import JOB_TYPES, ccr
from needs import needs_alibaba, needs_daggen, needs_data


@pytest.fixture(scope="module")
def trace():
    return load_carbon()


@needs_data
def test_held_out_hours_are_days_22_to_the_end(trace):
    hours = case_sets.held_out_hours(trace)
    assert len(hours) == 2712 and np.all(np.diff(hours) > 0)
    days = (trace.hours[hours].astype("datetime64[D]") - trace.hours[hours].astype("datetime64[M]")).astype(int) + 1
    assert days.min() == 22


@needs_data
@needs_daggen
def test_daggen_cases_one_new_job_per_test_hour_in_three_types(trace):
    cases = case_sets.build_cases("daggen", False, trace)
    hours = case_sets.held_out_hours(trace)
    assert len(cases) == 3 * 2712
    first = [case for case in cases if case.position == 0]
    assert [case.job_type for case in first] == list(JOB_TYPES)
    assert all(case.source == "100000" and case.hour == hours[0] and case.setup == case_sets.MAIN_SETUP
               for case in first)
    assert cases[-1].source == "102711" and cases[-1].hour == hours[-1]
    raw = daggen.generate(20, 100000)
    for case in first:  # data scaled to the type, then work and data by the job-size multiplier
        assert ccr(case.job) == pytest.approx(JOB_TYPES[case.job_type])
        assert np.allclose(case.job.work, raw.work * JOB_SIZE_MULTIPLIER)
    assert len({case.seed for case in cases}) == len(cases)


@needs_data
@needs_daggen
def test_random_setting_gives_each_test_hour_its_setup(trace):
    cases = case_sets.build_cases("daggen", True, trace)
    assert all(case.setup == case.position for case in cases)
    assert len(set(case_sets.case_setups(trace))) == 2712


def test_latest_requests_split_by_time_and_shuffle_the_matching():
    job = lambda n: Job(work=np.ones(n), input_bytes=np.ones(n), output_bytes=np.ones(n), edges=())
    jobs = {"short": job(5), "a": job(12), "b": job(20), "c": job(30), "long": job(60)}
    starts = {"short": 9.0, "a": 1.0, "b": 2.0, "c": 3.0, "long": 8.0}
    chosen = case_sets.latest_requests(jobs, starts, 2)
    assert sorted(chosen) == ["b", "c"]  # only 10-50 steps count; the latest two of those
    assert chosen == case_sets.latest_requests(jobs, starts, 2)


@needs_data
@needs_alibaba
def test_alibaba_test_requests_start_after_every_held_back_one(trace):
    cases = case_sets.build_cases("alibaba", False, trace)
    assert len(cases) == 3 * 2712
    test_ids = {case.source for case in cases}
    assert len(test_ids) == 2712
    jobs, starts = alibaba.load_jobs(seed=0), alibaba.start_times()
    usable = [t for t, job in jobs.items() if 10 <= job.n_steps <= 50]
    held_back = [t for t in usable if t not in test_ids]
    assert len(usable) == 4677 and len(held_back) == 1965
    assert min(starts[t] for t in test_ids) >= max(starts[t] for t in held_back)


@needs_data
@needs_daggen
def test_small_job_set_shares_300_hours_between_both_sizes(trace):
    ten, fifteen = (case_sets.build_cases(name, False, trace) for name in ("small-10", "small-15"))
    assert len(ten) == len(fifteen) == 900
    assert [c.position for c in ten] == [c.position for c in fifteen]
    assert len({c.position for c in ten}) == 300
    assert ten[0].source == "200000" and fifteen[-1].source == "300299"
    assert ten[0].job.n_steps == 10 and fifteen[0].job.n_steps == 15
    with pytest.raises(ValueError):
        case_sets.build_cases("small-10", True, trace)


@needs_data
@needs_daggen
def test_e9_size_sets_one_new_job_per_test_hour_at_each_size(trace):
    # the existing test sets keep their places, so their cases' seeds don't change
    assert case_sets.TEST_SETS[:4] == ("daggen", "alibaba", "small-10", "small-15")
    cases = case_sets.build_cases("daggen-10", False, trace)
    hours = case_sets.held_out_hours(trace)
    assert len(cases) == 3 * 2712 and all(case.job.n_steps == 10 for case in cases)
    assert cases[0].source == "710000" and cases[0].hour == hours[0] and cases[-1].source == "712711"
    assert sorted(case_sets.SIZE_FIRST_SEEDS.values()) == [710000, 730000, 740000, 750000]
    assert not {case.seed for case in cases} & {case.seed for case in case_sets.build_cases("small-10", False, trace)}


@needs_data
@needs_daggen
def test_e9_setup_sizes_are_drawn_per_test_hour(trace):
    setups = case_sets.case_setups(trace, 4)
    assert len(setups) == 2712 and setups == case_sets.case_setups(trace, 4)  # seed 104, repeatable
    assert all(sum(s.kind == "edge" for s in setup) == 4 and sum(s.kind == "cloud" for s in setup) == 4
               for setup in setups)
    assert all(any(s.name == "edge-london" for s in setup) for setup in setups)
    assert len(set(case_sets.case_setups(trace, 10))) == 1  # only one setup has every site
