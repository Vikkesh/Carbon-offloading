"""Hand-computed checks for transfer times, core booking and the schedule of a placed job (SCOPE.md 5.1)."""
import numpy as np
import pytest

from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import main_setup
from carbon_offloading.env.platform import build_platform
from carbon_offloading.env.timing import SiteCores, schedule
from carbon_offloading.workloads.job import Job
from needs import needs_data
from toy import CHAIN, TOY


def test_transfer_times():
    assert TOY.transfer_time(0, 1, 10.0) == pytest.approx(0.5 + 1.0)  # up: half round trip + 10 B / 10 B/s
    assert TOY.transfer_time(1, 0, 20.0) == pytest.approx(0.5 + 1.0)  # down: 20 B / 20 B/s
    assert TOY.transfer_time(1, 1, 1e9) == 0.0


@needs_data
def test_main_platform_numbers():
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    names = [site.name for site in platform.sites]
    device, edge, paris = names.index("device-london"), names.index("edge-london"), names.index("cloud-europe-west9")
    # 190 KB from the phone to the London edge: 2.5 ms + 190,000 B / (15 Mbps / 8)
    assert platform.transfer_time(device, edge, 190e3) == pytest.approx(0.0025 + 190e3 / 1.875e6)
    # and back down at 60 Mbps; between sites at 10 Gbps (London edge -> Paris, 7 ms round trip)
    assert platform.transfer_time(edge, device, 190e3) == pytest.approx(0.0025 + 190e3 / 7.5e6)
    assert platform.transfer_time(edge, paris, 190e3) == pytest.approx(0.0035 + 190e3 / 1.25e9)
    assert platform.cores[device] == 2 and platform.cores[edge] == 8 and platform.cores[paris] is None
    assert platform.ops_per_s[device] == pytest.approx(2.8e9 * 544 / 888)


def test_gap_filling():
    # one core busy 0-0.2 s and 0.5-0.7 s: a 0.1 s step ready at 0.25 s fits the gap (SCOPE.md 5.1)
    cores = SiteCores(1)
    cores.book(0, 0.0, 0.2)
    cores.book(0, 0.5, 0.2)
    assert cores.earliest_start(0.25, 0.1) == (pytest.approx(0.25), 0)
    assert cores.earliest_start(0.25, 0.3)[0] == pytest.approx(0.7)  # too long for the gap: after 0.7 s
    assert cores.earliest_start(0.1, 0.1)[0] == pytest.approx(0.2)  # ready while the core is busy
    two = SiteCores(2)
    two.book(0, 0.0, 0.7)
    assert two.earliest_start(0.3, 0.1) == (0.3, 1)  # the second core is free
    assert SiteCores(None).earliest_start(0.4, 9.0) == (0.4, -1)


def test_schedule_chain_hand_computed():
    timing = schedule(CHAIN, TOY, np.array([0, 1]), [0, 1])
    # step 0 on the device: input already there, 2 ops at 1 op/s
    assert timing.start[0] == 0.0 and timing.finish[0] == pytest.approx(2.0)
    # step 1 in the cloud: arrow arrives at 2 + 0.5 + 1.0, then 4 ops at 2 ops/s
    assert timing.start[1] == pytest.approx(3.5) and timing.finish[1] == pytest.approx(5.5)
    # result back to the device: 0.5 + 20 B / 20 B/s
    assert timing.makespan == pytest.approx(7.0)


def test_device_cores_queue():
    # three independent one-step jobs' worth of work, all on the 2-core device: the third waits
    job = Job(work=np.array([1.0, 1.0, 1.0]), input_bytes=np.ones(3), output_bytes=np.ones(3), edges=())
    timing = schedule(job, TOY, np.array([0, 0, 0]), [0, 1, 2])
    assert list(timing.start) == [0.0, 0.0, 1.0] and timing.makespan == pytest.approx(2.0)


def test_schedule_rejects_bad_input():
    with pytest.raises(ValueError):
        schedule(CHAIN, TOY, np.array([0, 1]), [1, 0])  # child before parent
    paired = Job(work=CHAIN.work, input_bytes=CHAIN.input_bytes, output_bytes=CHAIN.output_bytes, edges=CHAIN.edges,
                 pairs=((0, 1),))
    with pytest.raises(ValueError):
        schedule(paired, TOY, np.array([0, 1]), [0, 1])  # a pair split across sites
