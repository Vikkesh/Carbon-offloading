"""The interface every method shares (CLAUDE.md, "Code"): train, predict, save and load.

A method plans one job in one hour from what it may know: the setup, each site's grid carbon intensity in that
hour, the network-energy value it assumes, the latency allowance and the case's seed. It returns a plan, a site
per step; the environment then times and scores every method's plan the same way (experiments/runner.py).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from ..env.platform import Platform
from ..workloads.job import Job


@dataclass(frozen=True)
class Context:
    platform: Platform
    intensity: np.ndarray  # gCO2e/kWh per site, in the case's hour
    e_net_kwh_per_gb: float  # the network-energy value the method assumes
    alpha: float  # latency allowance
    seed: int  # the case's seed, for methods that draw at random


@dataclass(frozen=True)
class Plan:
    placement: np.ndarray
    notes: Dict[str, float] = field(default_factory=dict)  # method-specific facts that are reported


class Method:
    name = ""

    def train(self, cases: Sequence) -> None:
        """Simple rules have nothing to learn."""

    def predict(self, job: Job, context: Context) -> Plan:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Simple rules have no learned state to save."""

    def load(self, path: Path) -> None:
        """Simple rules have no learned state to load."""
