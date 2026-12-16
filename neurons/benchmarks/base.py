"""Abstract streaming benchmark interface for online continuous-time experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

from torch import Tensor


@dataclass
class StreamSample:
    """Single online transition sample yielded by a streaming benchmark."""

    step: int
    t: float
    dt: float
    u_t: Tensor
    u_next: Tensor
    regime: int | None = None
    hidden_state: Tensor | None = None


class StreamingBenchmark(ABC):
    """Base class for streaming dynamical benchmarks."""

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Dimensionality of observable input u(t)."""

    @abstractmethod
    def __len__(self) -> int:
        """Total number of online transitions yielded by the stream."""

    @abstractmethod
    def __iter__(self) -> Iterator[StreamSample]:
        """Yield StreamSample objects sequentially."""
