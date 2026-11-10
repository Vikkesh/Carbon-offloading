"""GiPH's learning agent, with its return normalisation switched on and an entropy bonus added (docs/SCOPE.md 6.2,
changes 9 and 10, approved 2026-11-09).

GiPH's PlacementAgent (placement_rl/placement_agent.py, commit 427cace; MIT licence, copyright 2021 Eve Hu) draws
each move from its policy (op_dev_selection). At the end of a run (finish_episode), it works out each edit's
discounted return, subtracts GiPH's baseline (the mean of the run's rewards so far) and updates the policy by
REINFORCE. Two changes, both in this subclass, so GiPH's file is unchanged:
- GiPH's line 345, which rescales the run's returns to mean 0 and spread 1 before the update, is commented out
  there and switched on here, as in PyTorch's REINFORCE example (pytorch/examples,
  reinforcement_learning/reinforce.py);
- the update also rewards spread-out move probabilities: an entropy bonus (Williams & Peng 1991) of weight 0.01,
  as in A3C (Mnih et al. 2016, section 8), over the run's moves.
The rest of both functions is GiPH's code, less an except branch that can't be reached. Each change can be turned
off (normalise_returns False, entropy_weight 0), which gives GiPH's own update, for the original version's trainings
(approved 2026-11-10). GiPH's module turns on PyTorch's anomaly detection when it loads; it is turned off again
here (change 8).
"""
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[4] / "third_party" / "giph"))  # GiPH's top-level packages
from placement_rl.placement_agent import PlacementAgent, epsilon  # noqa: E402

torch.autograd.set_detect_anomaly(False)

ENTROPY_WEIGHT = 0.01  # A3C (Mnih et al. 2016, section 8)


def normalise(returns: torch.Tensor) -> torch.Tensor:
    """GiPH's switched-off line 345: the run's returns rescaled to mean 0 and spread 1."""
    return (returns - returns.mean()) / (returns.std() + epsilon)


class Agent(PlacementAgent):
    """GiPH's PlacementAgent, with `normalise` applied where GiPH's line 345 is and an entropy bonus in the update."""

    def __init__(self, *args, normalise_returns: bool = True, entropy_weight: float = ENTROPY_WEIGHT, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalise_returns, self.entropy_weight = normalise_returns, entropy_weight
        self.entropies = []

    def op_dev_selection(self, g, action_dict, mask=None):
        """GiPH's move draw, also keeping the entropy of the probabilities the move is drawn from."""
        if self.use_embedding:
            placement_embedding = self.embedding(g)
        else:
            placement_embedding = g.ndata['x'].clone()
        probs = self.policy(placement_embedding, mask)
        m = torch.distributions.Categorical(probs=probs)

        a = m.sample()
        self.log_probs.append(m.log_prob(a))
        self.entropies.append(m.entropy())
        return action_dict[a.item()]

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

            returns = torch.tensor(returns, device=self.device)
            if self.normalise_returns:
                returns = normalise(returns)

            self.optim.zero_grad()
            for log_prob, R in zip(self.log_probs, returns):
                policy_loss = policy_loss - log_prob * R
            policy_loss = policy_loss - self.entropy_weight * sum(self.entropies)
            policy_loss.backward()
            self.optim.step()

        del self.saved_rewards[:]
        del self.log_probs[:]
        del self.entropies[:]
