"""Checks for the fixed and random sanity baselines (SCOPE.md section 6)."""
import numpy as np

from carbon_offloading.data.latency import load_rtt
from carbon_offloading.data.sites import Site, main_setup
from carbon_offloading.env.platform import Platform, build_platform
from carbon_offloading.methods.fixed import all_local, all_nearest_cloud, all_nearest_edge, nearest, random_placement
from carbon_offloading.workloads.job import Job
from needs import needs_data
from toy import CHAIN, TOY

# device, two edge sites (0.3 s and 0.1 s away) and two cloud regions both 0.2 s away (half round trips)
FOUR = Platform(
    sites=(Site("device", "device", "A", "a", None), Site("e1", "edge", "B", "b", 1.5), Site("e2", "edge", "C", "c", 1.5),
           Site("c1", "cloud", "D", "d", 1.1), Site("c2", "cloud", "E", "e", 1.1)),
    cores=(2, 8, 8, None, None), ops_per_s=np.ones(5),
    half_rtt_s=np.array([[0.0, 0.3, 0.1, 0.2, 0.2]] + [[0.3] * 5] * 4), bytes_per_s=np.ones((5, 5)), device=0)


def test_nearest_site_of_each_kind():
    assert nearest(FOUR, "edge") == 2
    assert nearest(FOUR, "cloud") == 3  # tie at 0.2 s goes to the lower site number


def test_whole_job_on_one_site():
    assert list(all_local(CHAIN, TOY)) == [0, 0]
    assert list(all_nearest_edge(CHAIN, FOUR)) == [2, 2]
    assert list(all_nearest_cloud(CHAIN, FOUR)) == [3, 3]


@needs_data
def test_nearest_sites_in_the_main_setup():
    platform = build_platform(main_setup(), load_rtt(), edge_cores=8)
    names = [site.name for site in platform.sites]
    assert names[nearest(platform, "edge")] == "edge-london"  # 5 ms
    assert names[nearest(platform, "cloud")] == "cloud-europe-west1"  # Belgium, 6 ms (Paris is 7 ms)


def test_random_placement_is_seeded_and_keeps_pairs_together():
    job = Job(work=np.ones(6), input_bytes=np.ones(6), output_bytes=np.ones(6), edges=(), pairs=((1, 4),))
    first = random_placement(job, FOUR, seed=7)
    assert list(first) == list(random_placement(job, FOUR, seed=7))
    assert first[1] == first[4]
    assert all(0 <= site < FOUR.n_sites for site in first)
    draws = np.array([random_placement(job, FOUR, seed) for seed in range(200)])
    assert set(draws.ravel()) == set(range(FOUR.n_sites))  # every site, the device included, gets drawn
