"""GiPH's graph of placement options, with its inputs computed by our environment (docs/SCOPE.md 6.2, change 3).

The structure is GiPH's (placement_rl/placement_env.py, init_full_graph and get_full_edge_feature): one node per
option "step v on site d"; an edge into every option of v from the current option of each of v's parents; and an
edge from every other option of v to the current option of each of v's children. GiPH's 10 timing features keep
their meaning but come from our simulator, and 5 carbon and capacity features are added. As in GiPH, each feature
is rescaled to -1...+1 over the graph; a feature that is the same everywhere becomes 0, as GiPH's NaN does after
torch.nan_to_num.
"""
from typing import List, Tuple

import dgl
import numpy as np
import torch

from ...env.carbon import BYTES_PER_GB, carbon_tables, step_carbon, transfer_carbon
from ...env.platform import Platform
from ...env.slack import NANOSECOND, arrow_slack, critical_steps
from ...env.timing import Timing, parents_of, ready_time
from ...workloads.job import Job

NODE_FEATURES = ("compute", "comp_rate", "comp_time", "start_time_potential", "criticality",
                 "own_carbon", "carbon_per_s", "inverse_cores")
EDGE_FEATURES = ("bytes", "comm_delay", "comm_time", "comm_rate", "criticality",
                 "arrow_carbon", "carbon_per_gb")


def rescale(features: np.ndarray) -> np.ndarray:
    """GiPH's rescaling of each column to -1...+1; a column that is the same everywhere becomes 0."""
    low, high = features.min(axis=0), features.max(axis=0)
    varies = high > low
    scaled = np.zeros_like(features)
    scaled[:, varies] = (features[:, varies] - low[varies]) * 2 / (high - low)[varies] - 1
    return scaled


class OptionGraph:
    """GiPH's graph for one job in one hour and setup, with carbon at the network energy GiPH assumes. Option
    node step * n_sites + site is "step on site". Features that don't depend on the current plan are kept."""

    def __init__(self, job: Job, platform: Platform, intensity: np.ndarray, e_net_kwh_per_gb: float):
        self.job, self.platform = job, platform
        self.parents = parents_of(job)
        self.parent = np.array([parent for parent, _, _ in job.edges])
        self.child = np.array([child for _, child, _ in job.edges])
        n, s = job.n_steps, platform.n_sites
        self.options: List[Tuple[int, int]] = [(step, site) for step in range(n) for site in range(s)]
        own, arrow = carbon_tables(job, platform, intensity, e_net_kwh_per_gb)

        node = np.zeros((n, s, len(NODE_FEATURES)))
        column = NODE_FEATURES.index
        node[:, :, column("compute")] = job.work[:, None]
        node[:, :, column("own_carbon")] = own
        for site in range(s):
            node[:, site, column("comp_rate")] = platform.run_time(1.0, site)
            node[:, site, column("comp_time")] = [platform.run_time(work, site) for work in job.work]
            one_second = platform.ops_per_s[site]
            node[:, site, column("carbon_per_s")] = sum(step_carbon(platform, site, one_second, intensity))
            node[:, site, column("inverse_cores")] = 0.0 if platform.cores[site] is None else 1 / platform.cores[site]
        self.node_static = node

        edge = np.zeros((len(job.edges), s, s, len(EDGE_FEATURES)))
        column = EDGE_FEATURES.index
        edge[..., column("arrow_carbon")] = arrow
        for k, (_, _, size) in enumerate(job.edges):
            edge[k, ..., column("bytes")] = size
            for src in range(s):
                for dst in range(s):
                    if src != dst:
                        edge[k, src, dst, column("comm_time")] = platform.transfer_time(src, dst, size)
        for src in range(s):
            for dst in range(s):
                if src != dst:
                    edge[:, src, dst, column("comm_delay")] = platform.half_rtt_s[src, dst]
                    edge[:, src, dst, column("comm_rate")] = 1 / platform.bytes_per_s[src, dst]
                    edge[:, src, dst, column("carbon_per_gb")] = transfer_carbon(
                        platform, src, dst, BYTES_PER_GB, intensity, e_net_kwh_per_gb)[0]
        self.edge_static = edge

    def features(self, placement: np.ndarray, timing: Timing) -> Tuple[np.ndarray, ...]:
        """Raw node features (one row per option), each edge's source and destination option, and raw edge
        features, for the current plan and its timing."""
        job, platform, s = self.job, self.platform, self.platform.n_sites
        node = self.node_static.copy()
        column = NODE_FEATURES.index
        for step in range(job.n_steps):
            for site in range(s):
                if site != placement[step]:
                    node[step, site, column("start_time_potential")] = ready_time(
                        job, platform, placement, timing.finish, self.parents, step, site) - timing.start[step]
        node[:, :, column("criticality")] = critical_steps(job, platform, placement, timing)[:, None]

        parent, child, sites = self.parent, self.child, np.arange(s)
        arrows = np.arange(len(job.edges))
        critical_arrow = arrow_slack(job, platform, placement, timing, timing.makespan) <= NANOSECOND
        # into every option of the child, from the parent's current option
        into = self.edge_static[arrows[:, None], placement[parent][:, None], sites[None, :]]
        into[..., EDGE_FEATURES.index("criticality")] = critical_arrow[:, None]
        into_src = np.repeat(parent * s + placement[parent], s)
        into_dst = (child[:, None] * s + sites[None, :]).ravel()
        # from every other option of the parent, to the child's current option
        others = sites[None, :] != placement[parent][:, None]
        out = self.edge_static[arrows[:, None], sites[None, :], placement[child][:, None]]
        out[..., EDGE_FEATURES.index("criticality")] = critical_arrow[:, None]
        out_src = (parent[:, None] * s + sites[None, :])[others]
        out_dst = np.repeat(child * s + placement[child], s - 1)
        return (node.reshape(-1, len(NODE_FEATURES)), np.concatenate([into_src, out_src]),
                np.concatenate([into_dst, out_dst]),
                np.concatenate([into.reshape(-1, len(EDGE_FEATURES)), out[others]]))

    def graph(self, placement: np.ndarray, timing: Timing) -> dgl.DGLGraph:
        """The graph GiPH's network reads, with rescaled features."""
        node, src, dst, edge = self.features(placement, timing)
        g = dgl.graph((torch.from_numpy(src), torch.from_numpy(dst)), num_nodes=len(self.options))
        g.ndata["x"] = torch.from_numpy(rescale(node)).float()
        g.edata["x"] = torch.from_numpy(rescale(edge)).float()
        return g
