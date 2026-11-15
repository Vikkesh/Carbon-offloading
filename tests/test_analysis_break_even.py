"""Hand-computed checks for C2's break-even network energy (SCOPE.md 5.4, "Break-even network energy").

E0's two-zone trace: in hour 0, a second of computing at 3.75 W emits 3.75 * 1.5 * 200 = 1125 J*g/kWh at home and
3.75 * 1.0 * 100 = 375 at the destination, so moving saves 750 / 3.6e6 g; one byte at 1 kWh/GB costs
1e-9 * 1 * 150 = 1.5e-7 g. So K = (750 / 3.6e6) / 1.5e-7 = 1388.9 bytes per compute second times kWh/GB, and a
step moving r bytes per compute second has e* = 1388.9 / r. In hour 1 the destination is dirtier: e* = -inf.
"""
import numpy as np
import pandas as pd
import pytest

from carbon_offloading.analysis.break_even import (break_even_network_energy, data_per_compute_second,
                                                   moving_units, summarise)
from carbon_offloading.data.carbon import CarbonTrace
from carbon_offloading.data.sites import Site
from carbon_offloading.experiments import e0
from carbon_offloading.experiments.cases import MAIN_SETUP, Case
from carbon_offloading.parameters import SERVER_OPS_PER_S
from carbon_offloading.workloads.job import Job

HOME = Site(name="home", kind="edge", zone="A", anchor="a", pue=1.5)
DEST = Site(name="dest", kind="cloud", zone="B", anchor="b", pue=1.0)
# hour 0: home's zone is dirtier; hour 1: home's zone is cleaner (E0's test trace)
TRACE = CarbonTrace(hours=np.array(["2022-01-01T00", "2022-01-01T01"], dtype="datetime64[h]"),
                    zones=("A", "B"), intensity=np.array([[200.0, 100.0], [100.0, 200.0]]))
K = 750 / 3.6e6 / 1.5e-7


def job(n, edges, pairs=()):
    """n steps of one compute second each; the first step gets the input and the last returns the output."""
    first, last = np.zeros(n), np.zeros(n)
    first[0], last[-1] = 1.0, 1.0
    return Job(work=np.full(n, SERVER_OPS_PER_S), input_bytes=first, output_bytes=last, edges=edges, pairs=pairs)


CHAIN = job(3, ((0, 1, 100.0), (1, 2, 300.0)))  # 100, 400 and 300 bytes per compute second


def case(j, hour):
    return Case("daggen", 0, hour, "balanced", j, "0", MAIN_SETUP)


def test_without_pairs_each_step_moves_alone_as_in_e0():
    assert moving_units(CHAIN) == [[0], [1], [2]]
    assert np.allclose(data_per_compute_second(CHAIN), e0.data_per_compute_second(CHAIN))


def test_a_call_moves_as_one_and_keeps_its_own_arrow():
    # a call's start 0 and finish 2 share a site: their 50-byte arrow stays on it, and the unit's 400 bytes
    # (100 out to step 1, 300 back from it) are spread over its two compute seconds
    call = job(3, ((0, 1, 100.0), (0, 2, 50.0), (1, 2, 300.0)), pairs=((0, 2),))
    assert moving_units(call) == [[0, 2], [1]]
    assert np.allclose(data_per_compute_second(call), [200.0, 400.0])


def test_break_even_by_hand():
    rows = break_even_network_energy([case(CHAIN, 0), case(CHAIN, 1)], HOME, [DEST], TRACE)
    assert rows["e_star"][:3].tolist() == pytest.approx([K / 100, K / 400, K / 300])  # 13.9, 3.47, 4.63 kWh/GB
    assert (rows["e_star"][3:] == -np.inf).all()


def test_a_step_without_arrows_always_pays_when_a_cleaner_server_exists():
    alone = job(3, ((0, 1, 100.0),))  # step 2 has no arrows
    rows = break_even_network_energy([case(alone, 0), case(alone, 1)], HOME, [DEST], TRACE)
    assert rows["e_star"][2] == np.inf and rows["e_star"][5] == -np.inf
    assert rows["arrows"].tolist() == [True, True, False] * 2


def test_moving_pays_exactly_below_e_star_as_in_e0_check_a():
    # E0: at 0.008 kWh/GB in hour 0, only the 1e5 B/s step is under the limit
    rates = np.array([1e5, 2e5])
    limit = e0.break_even(HOME, [DEST], TRACE, np.array([True, True]), 0.008)[0]
    assert ((K / rates) > 0.008).tolist() == (rates < limit).tolist() == [True, False]


def test_summary_by_hand():
    # empirical quartiles: 2 of 5 steps are at or below 2.0, 3 at or below 3.0 and 4 at or below 4.0; interpolating
    # the upper quartile between 4.0 and +inf would give no number
    rows = pd.DataFrame({"test_set": "daggen", "job_type": "data-heavy", "arrows": [True] * 4 + [False],
                         "e_star": [1.0, 2.0, 3.0, 4.0, np.inf]})
    row = summarise(rows).iloc[0]
    assert (row["steps"], row["without_arrows"]) == (5, pytest.approx(0.2))
    assert (row["e_star_q25"], row["e_star_median"], row["e_star_q75"]) == (2.0, 3.0, 4.0)
