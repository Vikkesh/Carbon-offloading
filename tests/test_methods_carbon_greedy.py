"""Checks for carbon-greedy (SCOPE.md section 6) on a platform small enough to time by hand."""
import numpy as np

from carbon_offloading.env.timing import schedule
from carbon_offloading.methods.carbon_greedy import carbon_greedy
from carbon_offloading.methods.slack_greedy import slack_greedy
from toy import DIRTY_X, ONE, TWO_CLOUDS


def test_ignores_the_allowance():
    # slack-greedy with alpha = 1.0 can't reach Y (5.0 s against 4.2 s); carbon-greedy goes there anyway
    assert list(slack_greedy(ONE, TWO_CLOUDS, DIRTY_X, 0.008, 1.0)) == [1]
    assert list(carbon_greedy(ONE, TWO_CLOUDS, DIRTY_X, 0.008)) == [2]


def test_can_break_the_allowance():
    # with a very clean device grid the step moves to the device, where it takes 40 s against HEFT's 4.2 s:
    # 40 s x 1.5 W at 10 g/kWh is less than 2 s x 3.75 W at 500 g/kWh plus the radio and network
    clean_device = np.array([10.0, 500.0, 500.0])
    placement = carbon_greedy(ONE, TWO_CLOUDS, clean_device, 0.008)
    assert list(placement) == [0]
    assert schedule(ONE, TWO_CLOUDS, placement, [0]).makespan == 40.0
    assert list(slack_greedy(ONE, TWO_CLOUDS, clean_device, 0.008, 1.25)) == [1]
