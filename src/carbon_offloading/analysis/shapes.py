"""Alibaba call-graph shapes, for reporting results on the test jobs whose shape no held-back request has
(docs/SCOPE.md 5.4, "Call-graph shape"; section 7).

A request's shape is its Weisfeiler-Lehman fingerprint with its steps unlabelled, so step numbering and sizes don't
count: 12 rounds of networkx's weisfeiler_lehman_graph_hash on the job graph and on its reverse (networkx 3.7, whose
directed hashes track in and out edges separately). This is the fingerprint the time split was decided with
(2026-10-18): the 4,677 usable requests have 1,543 shapes, the most common covering 642, and 913 of the 2,712 test
jobs have a shape no held-back request has. More rounds, up to 50, find no further shapes.
"""
import warnings
from typing import Dict, Sequence, Set, Tuple

import networkx as nx

from ..workloads.job import Job

ROUNDS = 12


def shape(job: Job) -> Tuple[str, str]:
    """The job's fingerprints, on its graph and on its reverse."""
    graph = job.graph()
    with warnings.catch_warnings():  # networkx notes that its hashes changed in version 3.5
        warnings.filterwarnings("ignore", message="The hashes produced for", category=UserWarning)
        return (nx.weisfeiler_lehman_graph_hash(graph, iterations=ROUNDS),
                nx.weisfeiler_lehman_graph_hash(graph.reverse(), iterations=ROUNDS))


def new_shape_requests(jobs: Dict[str, Job], held_back: Sequence[str], test: Sequence[str]) -> Set[str]:
    """The test requests whose shape no held-back request has."""
    seen = {shape(jobs[request]) for request in held_back}
    return {request for request in test if shape(jobs[request]) not in seen}
