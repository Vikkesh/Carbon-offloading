"""GiPH behind the shared method interface (methods/interface.py), with GiPH's own learning agent.

The agent (placement_rl/placement_agent.py, PlacementAgent) is GiPH's two-way message-passing network with edge
features and its softmax policy, trained by REINFORCE with Adam, at GiPH's default settings (main.py), with
GiPH's return normalisation switched on (agent.py, docs/SCOPE.md 6.2, change 9). Each test job gets two runs,
seeded from the case, and keeps the better plan (change 7). PyTorch's anomaly detection, which GiPH's module
turns on, is off (agent.py), and a network holding an invalid number is never saved (change 8). An invalid
number (NaN or infinity) in GiPH's move probabilities, or in its network after a learning update, raises
InvalidNumbers; a training ends there and keeps its best check (approved 2026-11-09).
"""
import time
from pathlib import Path
from typing import Iterable, List, Tuple

import torch

from ...workloads.job import Job
from ..interface import Context, Method, Plan
from .agent import ENTROPY_WEIGHT, Agent
from .episode import OBJECTIVES, Run, run
from .graph import EDGE_FEATURES, node_inputs

OUTPUT_DIM = 10  # GiPH's defaults (main.py): embedding size, hidden size, learning rate, discount
HIDDEN_DIM = 16
LEARNING_RATE = 0.01
GAMMA = 0.97
TEST_RUNS = 2  # GiPH's num_testing_cases_repeat


class InvalidNumbers(Exception):
    """GiPH's numbers went invalid (NaN or infinity): its move probabilities, or its network after an update."""


def refuse_invalid_probabilities(policy, inputs, probabilities) -> None:
    """Checks the probabilities GiPH's policy returns, before a move is drawn from them."""
    if not bool(torch.isfinite(probabilities).all()):
        raise InvalidNumbers("GiPH's move probabilities")


class GiPH(Method):
    """GiPH-carbon, or with objective "makespan" its carbon-blind twin. `normalise_returns` and `entropy_weight`
    turn our two training changes on or off (agent.py)."""

    def __init__(self, objective: str, device: str = "cpu", learning_rate: float = LEARNING_RATE,
                 carbon_change: bool = True,
                 normalise_returns: bool = True, entropy_weight: float = ENTROPY_WEIGHT):
        if objective not in OBJECTIVES:
            raise ValueError("objective must be one of {}".format(OBJECTIVES))
        self.name = "giph" if objective == "carbon" else "giph-carbon-blind"
        self.objective, self.carbon_change = objective, carbon_change
        self.device = torch.device(device)
        self.agent = Agent(node_inputs(carbon_change), len(EDGE_FEATURES), OUTPUT_DIM, self.device,
                           hidden_dim=HIDDEN_DIM, lr=learning_rate, gamma=GAMMA,
                           normalise_returns=normalise_returns, entropy_weight=entropy_weight)
        self.agent.policy.register_forward_hook(refuse_invalid_probabilities)

    def finite(self) -> bool:
        """Whether every number in GiPH's network is finite."""
        parameters = list(self.agent.embedding.parameters()) + list(self.agent.policy.parameters())
        return all(bool(torch.isfinite(parameter).all()) for parameter in parameters)

    def train(self, cases: Iterable[Tuple[Job, Context]]) -> List[Run]:
        """One learning run per (job, context), each ending with a policy update; returns the runs. Raises
        InvalidNumbers once an update leaves an invalid number in the network."""
        runs = []
        for job, context in cases:
            runs.append(run(self.agent, job, context, self.objective, learn=True, device=self.device,
                            carbon_change=self.carbon_change))
            if not self.finite():
                raise InvalidNumbers("GiPH's network after a learning update")
        return runs

    def runs(self, job: Job, context: Context, count: int) -> List[Run]:
        """`count` runs without learning, one after another from one seeding with the case's seed, as the test
        procedure makes its two (change 7); each starts from the whole-job plan."""
        torch.manual_seed(context.seed)
        return [run(self.agent, job, context, self.objective, learn=False, device=self.device,
                    carbon_change=self.carbon_change) for _ in range(count)]

    def predict(self, job: Job, context: Context) -> Plan:
        clock = time.perf_counter()
        runs = self.runs(job, context, TEST_RUNS)
        best = min(runs, key=lambda result: result.value)
        return Plan(best.placement, notes={"seconds": time.perf_counter() - clock,
                                           "refused_edits": float(sum(result.refused for result in runs))})

    def save(self, path: Path) -> None:
        """Refuses a network holding an invalid number (NaN or infinity)."""
        if not self.finite():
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
