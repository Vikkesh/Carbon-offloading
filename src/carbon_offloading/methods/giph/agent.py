"""GiPH's learning agent, with its return normalisation switched on (docs/SCOPE.md 6.2, change 9, approved 2026-11-09).

GiPH's PlacementAgent.finish_episode (placement_rl/placement_agent.py, commit 427cace; MIT licence, copyright 2021
Eve Hu) works out each edit's discounted return, subtracts GiPH's baseline (the mean of the run's rewards so far)
and updates the policy by REINFORCE. Its line 345, which rescales the run's returns to mean 0 and spread 1 before
the update, is commented out there; here it is switched on, as in PyTorch's REINFORCE example (pytorch/examples,
reinforcement_learning/reinforce.py). The rest of finish_episode is GiPH's code, less an except branch that can't
be reached. GiPH's module turns on PyTorch's anomaly detection when it loads; it is turned off again here (change 8).
"""
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[4] / "third_party" / "giph"))  # GiPH's top-level packages
from placement_rl.placement_agent import PlacementAgent, epsilon  # noqa: E402

torch.autograd.set_detect_anomaly(False)


def normalise(returns: torch.Tensor) -> torch.Tensor:
    """GiPH's switched-off line 345: the run's returns rescaled to mean 0 and spread 1."""
    return (returns - returns.mean()) / (returns.std() + epsilon)


class Agent(PlacementAgent):
    """GiPH's PlacementAgent, with `normalise` applied where GiPH's line 345 is."""

    def finish_episode(self, update_network=True, use_baseline=True):
        if update_network:
            R = 0
            policy_loss = 0

            returns = []
            for r in self.saved_rewards[::-1]:
                R = r + self.gamma * R
                returns.insert(0, R)

            if use_baseline:
                for i in range(len(self.saved_rewards)):
                    if i == 0:
                        bk = self.saved_rewards[0]
                    else:
                        bk = sum(self.saved_rewards[:i + 1]) / len(self.saved_rewards[:i + 1])
                    returns[i] -= bk

            returns = normalise(torch.tensor(returns, device=self.device))

            self.optim.zero_grad()
            for log_prob, R in zip(self.log_probs, returns):
                policy_loss = policy_loss - log_prob * R
            policy_loss.backward()
            self.optim.step()

        del self.saved_rewards[:]
        del self.log_probs[:]
