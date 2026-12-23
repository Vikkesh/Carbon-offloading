"""Hand-computed checks for HEFT's ranks and placement (SCOPE.md 5.4, Topcuoglu et al. 2002)."""
import numpy as np
import pytest

from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import main_setup
from carbon_offloading.env.platform import build_platform
from carbon_offloading.env.timing import schedule
from carbon_offloading.methods.heft import heft, priority_order, upward_ranks
from carbon_offloading.parameters import SERVER_OPS_PER_S
from carbon_offloading.workloads.job import Job
from needs import needs_data
from toy import CHAIN, TOY


def test_ranks_on_toy_platform():
    # mean compute factor (1/1 + 1/2) / 2 = 0.75; mean half round trip 0.5 s; mean bandwidth (10 + 20) / 2 = 15 B/s
    # last step: 4 * 0.75 + mean result trip (0 from the device, 0.5 + 20/20 from the cloud) / 2 = 3.0 + 0.75
    # first step: 2 * 0.75 + 0.5 + 10/15 + 3.75
    ranks = upward_ranks(CHAIN, TOY)
    assert ranks[1] == pytest.approx(3.75)
    assert ranks[0] == pytest.approx(1.5 + 0.5 + 10 / 15 + 3.75)


@needs_data
def test_diamond_example_on_main_setup():
    # A -> B -> D and A -> C -> D; 0.1 / 0.3 / 0.05 / 0.1 s of server work; 190 KB on every arrow and result
    work = np.array([0.1, 0.3, 0.05, 0.1]) * SERVER_OPS_PER_S
    job = Job(work=work, input_bytes=np.array([190e3, 0, 0, 0]), output_bytes=np.array([0, 0, 0, 190e3]),
              edges=((0, 1, 190e3), (0, 2, 190e3), (1, 3, 190e3), (2, 3, 190e3)))
    ranks = upward_ranks(job, build_platform(main_setup(), load_rtt(), edge_cores=8))
    # the values worked out by hand in the discussion of 2026-10-15 (rounded there to 0.1 ms)
    assert ranks * 1000 == pytest.approx([571.1, 458.4, 194.2, 134.3], abs=0.6)
    assert list(priority_order(job, build_platform(main_setup(), load_rtt(), 8))) == [0, 1, 2, 3]


def test_heft_places_each_step_where_it_finishes_earliest():
    # step 0: device finishes at 2.0, cloud at 1.5 + 1.0 = 2.5 -> device
    # step 1: device finishes at 2 + 4 = 6.0, cloud at 2 + 1.5 + 2 = 5.5 -> cloud
    placement = heft(CHAIN, TOY)
    assert list(placement) == [0, 1]
    assert schedule(CHAIN, TOY, placement, priority_order(CHAIN, TOY)).makespan == pytest.approx(7.0)


def test_heft_keeps_pairs_together():
    # same chain, but steps 0 and 1 are the start and finish of one service: step 1 must follow step 0
    paired = Job(work=CHAIN.work, input_bytes=CHAIN.input_bytes, output_bytes=CHAIN.output_bytes, edges=CHAIN.edges,
                 pairs=((0, 1),))
    assert list(heft(paired, TOY)) == [0, 0]
