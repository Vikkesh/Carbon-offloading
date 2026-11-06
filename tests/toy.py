"""Platforms and jobs small enough to time by hand, shared by the environment and method tests."""
import numpy as np

from carbon_offloading.data.sites import Site
from carbon_offloading.env.platform import Platform
from carbon_offloading.workloads.job import Job

# Device: 2 cores at 1 op/s. Cloud: unlimited cores at 2 ops/s. Half round trip 0.5 s; up 10 B/s, down 20 B/s.
TOY = Platform(sites=(Site("device", "device", "A", "a", None), Site("cloud", "cloud", "B", "b", 1.1)),
               cores=(2, None), ops_per_s=np.array([1.0, 2.0]), half_rtt_s=np.array([[0.0, 0.5], [0.5, 0.0]]),
               bytes_per_s=np.array([[np.inf, 10.0], [20.0, np.inf]]), device=0)
# 0 -> 1: input 10 B, arrow 10 B, result 20 B; work 2 and 4 operations
CHAIN = Job(work=np.array([2.0, 4.0]), input_bytes=np.array([10.0, 0.0]), output_bytes=np.array([0.0, 20.0]),
            edges=((0, 1, 10.0),))
# 0 -> 1 and 0 -> 2: input 10 B, arrows 10 B, results 20 B each; work 2, 4 and 2 operations
FORK = Job(work=np.array([2.0, 4.0, 2.0]), input_bytes=np.array([10.0, 0.0, 0.0]),
           output_bytes=np.array([0.0, 20.0, 20.0]), edges=((0, 1, 10.0), (0, 2, 10.0)))

# A slow device (0.1 op/s, 2 cores) and two clouds at 2 ops/s: X is 0.1 s away (half round trip), Y 0.5 s.
# The device uploads at 10 B/s and downloads at 20 B/s; the clouds exchange 100 B/s.
TWO_CLOUDS = Platform(
    sites=(Site("device", "device", "A", "a", None), Site("x", "cloud", "X", "x", 1.0),
           Site("y", "cloud", "Y", "y", 1.0)),
    cores=(2, None, None), ops_per_s=np.array([0.1, 2.0, 2.0]),
    half_rtt_s=np.array([[0.0, 0.1, 0.5], [0.1, 0.0, 0.4], [0.5, 0.4, 0.0]]),
    bytes_per_s=np.array([[np.inf, 10.0, 10.0], [20.0, np.inf, 100.0], [20.0, 100.0, np.inf]]), device=0)
# One step of 4 operations, 10 B in and 20 B back: on X its result is back at 4.2 s, on Y at 5.0 s, on the device 40 s
ONE = Job(work=np.array([4.0]), input_bytes=np.array([10.0]), output_bytes=np.array([20.0]), edges=())
DIRTY_X = np.array([200.0, 500.0, 50.0])  # gCO2e/kWh at the device, X and Y
