"""GiPH behind the shared method interface (methods/interface.py), with GiPH's own learning agent, unmodified.

The agent (placement_rl/placement_agent.py, PlacementAgent) is GiPH's two-way message-passing network with edge
features and its softmax policy, trained by REINFORCE with Adam, at GiPH's default settings (main.py). Each test
job gets two runs, seeded from the case, and keeps the better plan (docs/SCOPE.md 6.2, change 7). GiPH's module
turns on PyTorch's anomaly detection, a debugging mode that changes no computed value; it is turned off again here,
and a network holding an invalid number is never saved (change 8).
"""
import sys
import time
from pathlib import Path
from typing import Iterable, List, Tuple

import torch

from ...workloads.job import Job
from ..interface import Context, Method, Plan
from .episode import OBJECTIVES, Run, run
from .graph import EDGE_FEATURES, node_inputs

sys.path.append(str(Path(__file__).resolve().parents[4] / "third_party" / "giph"))  # GiPH's top-level packages
from placement_rl.placement_agent import PlacementAgent  # noqa: E402

torch.autograd.set_detect_anomaly(False)

OUTPUT_DIM = 10  # GiPH's defaults (main.py): embedding size, hidden size, learning rate, discount
HIDDEN_DIM = 16
LEARNING_RATE = 0.01
GAMMA = 0.97
TEST_RUNS = 2  # GiPH's num_testing_cases_repeat


class GiPH(Method):
    """GiPH-carbon, or with objective "makespan" its carbon-blind twin."""

    def __init__(self, objective: str, device: str = "cpu", learning_rate: float = LEARNING_RATE,
                 carbon_change: bool = True):
        if objective not in OBJECTIVES:
            raise ValueError("objective must be one of {}".format(OBJECTIVES))
        self.name = "giph" if objective == "carbon" else "giph-carbon-blind"
        self.objective, self.carbon_change = objective, carbon_change
        self.device = torch.device(device)
        self.agent = PlacementAgent(node_inputs(carbon_change), len(EDGE_FEATURES), OUTPUT_DIM, self.device,
                                    hidden_dim=HIDDEN_DIM, lr=learning_rate, gamma=GAMMA)

    def train(self, cases: Iterable[Tuple[Job, Context]]) -> List[Run]:
        """One learning run per (job, context), each ending with a policy update; returns the runs."""
        return [run(self.agent, job, context, self.objective, learn=True, device=self.device,
                    carbon_change=self.carbon_change) for job, context in cases]

    def predict(self, job: Job, context: Context) -> Plan:
        clock = time.perf_counter()
        torch.manual_seed(context.seed)
        runs = [run(self.agent, job, context, self.objective, learn=False, device=self.device,
                    carbon_change=self.carbon_change) for _ in range(TEST_RUNS)]
        best = min(runs, key=lambda result: result.value)
        return Plan(best.placement, notes={"seconds": time.perf_counter() - clock,
                                           "refused_edits": float(sum(result.refused for result in runs))})

    def save(self, path: Path) -> None:
        """Refuses a network holding an invalid number (NaN or infinity)."""
        parameters = list(self.agent.embedding.parameters()) + list(self.agent.policy.parameters())
        if not all(bool(torch.isfinite(parameter).all()) for parameter in parameters):
            raise ValueError("GiPH's network holds an invalid number")
        torch.save({"embedding": self.agent.embedding.state_dict(), "policy": self.agent.policy.state_dict(),
                    "carbon_change": self.carbon_change}, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device)
        if state["carbon_change"] != self.carbon_change:
            raise ValueError("the saved model was trained {} the carbon \"what if\" input".format(
                "with" if state["carbon_change"] else "without"))
        self.agent.embedding.load_state_dict(state["embedding"])
        self.agent.policy.load_state_dict(state["policy"])
