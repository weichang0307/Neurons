"""Abstract interface for pluggable online local learning rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from neurons.model import HierarchicalPCNet, NetworkState


@dataclass
class StepRecord:
    """Detached diagnostics returned after a single online step."""

    e1: float
    e2: float
    u_pred: Tensor
    x1_pred: Tensor
    x1: Tensor
    x2: Tensor
    dx1_norm: float
    dx2_norm: float
    x1_norm: float
    x2_norm: float
    updated: bool


class OnlineLearner(ABC):
    """Base class for online local learners (local TBPTT, iPC, e-prop)."""

    def __init__(self, model: HierarchicalPCNet) -> None:
        self.model = model
        self.state: NetworkState | None = None
        self.step_count: int = 0

    @abstractmethod
    def reset(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> None:
        """Reset latent states and internal learner buffers."""

    @abstractmethod
    def step(
        self,
        u_t: Tensor,
        u_next: Tensor,
        dt: float | Tensor,
    ) -> StepRecord:
        """Process one online transition (u_t -> u_next over dt) and optionally update weights."""
