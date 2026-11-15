"""Checks for Alibaba call-graph shapes (SCOPE.md 5.4, "Call-graph shape"): numbering and sizes don't count, the
direction of the arrows does."""
import numpy as np

from carbon_offloading.analysis.shapes import new_shape_requests, shape
from carbon_offloading.workloads.job import Job


def job(edges, n=4):
    return Job(work=np.ones(n), input_bytes=np.eye(n)[0], output_bytes=np.eye(n)[-1], edges=edges)


# a first step with two children, one of which has a child, numbered two ways and with different sizes
A = job(((0, 1, 10.0), (0, 2, 10.0), (1, 3, 10.0)))
B = job(((0, 1, 5.0), (0, 2, 7.0), (2, 3, 9.0)))
CHAIN = job(((0, 1, 10.0), (1, 2, 10.0), (2, 3, 10.0)))
FORK = job(((0, 1, 1.0), (0, 2, 1.0)), n=3)
JOIN = job(((0, 2, 1.0), (1, 2, 1.0)), n=3)


def test_numbering_and_sizes_do_not_count():
    assert shape(A) == shape(B)
    assert shape(A) != shape(CHAIN)


def test_direction_counts():
    assert shape(FORK) != shape(JOIN)


def test_new_shapes_are_those_no_held_back_request_has():
    jobs = {"a": A, "b": B, "chain": CHAIN, "fork": FORK}
    assert new_shape_requests(jobs, held_back=["a", "fork"], test=["b", "chain"]) == {"chain"}
