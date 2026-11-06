"""Checks that GiPH's training runs and validation slice use training material only (SCOPE.md section 7)."""
import itertools

import numpy as np
import pytest

from carbon_offloading.data.carbon import load_carbon
from carbon_offloading.data.sites import main_setup
from carbon_offloading.experiments.cases import held_out_hours, latest_requests
from carbon_offloading.experiments.split import is_training_hour
from carbon_offloading.experiments.training_cases import ALPHAS, EDGE_CORES, TrainingMaterial
from carbon_offloading.parameters import E_NET_KWH_PER_GB
from carbon_offloading.workloads import alibaba


@pytest.fixture(scope="module")
def trace():
    return load_carbon()


@pytest.fixture(scope="module")
def material(trace):
    return TrainingMaterial(trace)


def check_draws(draws, material, trace):
    for draw in draws:
        assert is_training_hour(trace.hours[[draw.hour]])[0]
        assert draw.sites == main_setup() or draw.sites not in material.test_setups
        assert draw.edge_cores in EDGE_CORES and draw.e_net_kwh_per_gb in E_NET_KWH_PER_GB and draw.alpha in ALPHAS
        assert 10 <= draw.job.n_steps <= 50


def test_held_back_requests_are_split_into_training_and_validation(material, trace):
    test_requests = set(latest_requests(material.jobs, alibaba.start_times(), len(held_out_hours(trace))))
    validation = {draw.source for draw in material.validation[300:]}
    assert len(material.training_requests) == 1665 and len(validation) == 300
    assert not validation & set(material.training_requests)
    assert not (validation | set(material.training_requests)) & test_requests


def test_validation_slice(material, trace):
    assert len(material.validation) == 600
    assert [draw.source for draw in material.validation[:300]] == ["daggen {}".format(s) for s in range(600000, 600300)]
    check_draws(material.validation, material, trace)


def test_training_draws_are_new_daggen_jobs_or_training_requests(material, trace):
    draws = list(itertools.islice(material.training_draws(seed=0), 200))
    daggen_seeds = [int(draw.source.split()[1]) for draw in draws if draw.source.startswith("daggen")]
    assert 60 < len(daggen_seeds) < 140 and daggen_seeds == sorted(set(daggen_seeds))
    assert min(daggen_seeds) >= 500000 and max(daggen_seeds) < 500200  # one seed per run, in run order
    assert all(draw.source in material.training_requests for draw in draws if not draw.source.startswith("daggen"))
    check_draws(draws, material, trace)
    again = list(itertools.islice(material.training_draws(seed=0), 200))
    assert [(d.source, d.hour, d.alpha) for d in again] == [(d.source, d.hour, d.alpha) for d in draws]
    other = list(itertools.islice(material.training_draws(seed=1), 200))
    assert [(d.source, d.hour) for d in other] != [(d.source, d.hour) for d in draws]
    assert np.mean([draw.sites == main_setup() for draw in draws]) == pytest.approx(0.5, abs=0.15)
