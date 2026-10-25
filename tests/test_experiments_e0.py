"""Hand-computed checks for the E0 quick checks and the training/test split (SCOPE.md 5.4 and 7)."""
import numpy as np
import pytest

from carbon_offloading.data.carbon import CarbonTrace
from carbon_offloading.data.sites import Site
from carbon_offloading.experiments import e0
from carbon_offloading.experiments.split import is_training_hour
from carbon_offloading.workloads.job import Job

HOME = Site(name="home", kind="edge", zone="A", anchor="a", pue=1.5)
DEST = Site(name="dest", kind="cloud", zone="B", anchor="b", pue=1.0)
# hour 0: home's zone is dirtier; hour 1: home's zone is cleaner
TRACE = CarbonTrace(hours=np.array(["2022-01-01T00", "2022-01-01T01"], dtype="datetime64[h]"),
                    zones=("A", "B"), intensity=np.array([[200.0, 100.0], [100.0, 200.0]]))
BOTH = np.array([True, True])


def test_data_per_compute_second():
    # chain 0 -> 1 -> 2, each step computes for 1 s; arrows carry 100 and 300 bytes
    job = Job(work=np.full(3, 2.8e9), input_bytes=np.array([1.0, 0, 0]), output_bytes=np.array([0, 0, 1.0]),
              edges=((0, 1, 100.0), (1, 2, 300.0)))
    assert np.allclose(e0.data_per_compute_second(job), [100.0, 400.0, 300.0])


def test_break_even_hand_computed():
    # hour 0, per second of compute at 3.75 W: home 3.75*1.5*200 = 1125 J*g/kWh, dest 3.75*1.0*100 = 375,
    # so moving saves 750 / 3.6e6 g; moving one byte at 0.008 kWh/GB costs 1e-9 * 0.008 * 150 = 1.2e-9 g
    limits = e0.break_even(HOME, [DEST], TRACE, BOTH, 0.008)
    assert limits[0] == pytest.approx(750 / 3.6e6 / 1.2e-9)  # about 173,611 bytes per compute second
    assert limits[1] == -np.inf  # hour 1: 562.5 < 750, the destination is dirtier
    free = e0.break_even(HOME, [DEST], TRACE, BOTH, 0.0)
    assert free[0] == np.inf and free[1] == -np.inf


def test_moving_pays_share():
    limits = e0.break_even(HOME, [DEST], TRACE, BOTH, 0.008)
    # hour 0: only the 1e5 B/s step is under the limit; hour 1: none
    assert e0.moving_pays_share(np.array([1e5, 2e5]), limits) == pytest.approx(0.25)


def test_cleanest_sites_and_changes():
    cleanest = e0.cleanest_sites([HOME, DEST], TRACE, BOTH)
    assert list(cleanest) == [1, 0]  # hour 0: dest (100 < 300); hour 1: home (150 < 200)
    assert e0.changes(cleanest, TRACE.hours) == 1
    gap = np.array(["2022-01-01T00", "2022-01-01T05"], dtype="datetime64[h]")
    assert e0.changes(cleanest, gap) == 0  # hours not one hour apart don't count


def test_training_hours():
    hours = np.array(["2022-01-21T23", "2022-01-22T00", "2022-02-28T12", "2022-03-01T00"], dtype="datetime64[h]")
    assert list(is_training_hour(hours)) == [True, False, False, True]
