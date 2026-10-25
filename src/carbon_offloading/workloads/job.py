"""The job structure shared by all workload sources (docs/SCOPE.md sections 4.3 and 5.1).

A job is a DAG of steps in topological order. Sizes are kept in native units: work in
operations and data in bytes. Converting work to CPU cycles is a parameter of the time model
(SCOPE.md section 5.3) and happens in the environment, not here.

Alibaba jobs also list paired steps: the start and finish steps of a service that calls others,
which always run on the same site (SCOPE.md section 5.1, "Paired steps"). daggen jobs have none.
"""
from dataclasses import dataclass
from typing import Tuple

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Job:
    work: np.ndarray  # per step, operations
    input_bytes: np.ndarray  # per step, data the device sends to it (non-zero only for first steps)
    output_bytes: np.ndarray  # per step, result it sends back to the device (non-zero only for last steps)
    edges: Tuple[Tuple[int, int, float], ...]  # (parent, child, bytes), parent < child
    pairs: Tuple[Tuple[int, int], ...] = ()  # (start, finish) steps that always share a site

    @property
    def n_steps(self) -> int:
        return len(self.work)

    def graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n_steps))
        g.add_weighted_edges_from(self.edges, weight="bytes")
        return g

    def validate(self) -> None:
        """Steps are topologically numbered, every first step gets input, every last step returns output,
        and each pair is a start step followed, through the graph, by its own finish step."""
        g = self.graph()
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError("job graph has a cycle")
        if any(parent >= child for parent, child, _ in self.edges):
            raise ValueError("steps are not numbered in topological order")
        for step in range(self.n_steps):
            if (g.in_degree(step) == 0) != (self.input_bytes[step] > 0):
                raise ValueError("input bytes must be set exactly on first steps (step {})".format(step))
            if (g.out_degree(step) == 0) != (self.output_bytes[step] > 0):
                raise ValueError("output bytes must be set exactly on last steps (step {})".format(step))
        paired = [step for pair in self.pairs for step in pair]
        if len(paired) != len(set(paired)):
            raise ValueError("a step belongs to more than one pair")
        for start, finish in self.pairs:
            if not (0 <= start < finish < self.n_steps and nx.has_path(g, start, finish)):
                raise ValueError("pair ({}, {}) is not a start step followed by its finish".format(start, finish))
