"""Benchmark 1: Continuous-time regime-switching sine wave."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch

from neurons.benchmarks.base import StreamSample, StreamingBenchmark


@dataclass(frozen=True)
class RegimeSpec:
    """Sinusoidal oscillation parameters for one regime."""

    freq_hz: float
    amplitude: float = 1.0
    offset: float = 0.0
    name: str = ""


DEFAULT_REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(freq_hz=0.5, amplitude=1.0, offset=0.0, name="low_freq"),
    RegimeSpec(freq_hz=1.5, amplitude=1.0, offset=0.0, name="high_freq"),
    RegimeSpec(freq_hz=0.9, amplitude=1.8, offset=0.0, name="mid_freq_high_amp"),
)


class RegimeSwitchingSine(StreamingBenchmark):
    """Phase-continuous regime-switching sine wave stream.

    Phase is integrated continuously across regime switches so only the underlying
    dynamical parameters (frequency / amplitude) change at boundaries.
    """

    def __init__(
        self,
        regimes: Sequence[RegimeSpec] = DEFAULT_REGIMES,
        dt: float = 0.05,
        steps_per_regime: int = 300,
        num_regimes_total: int = 24,
        schedule: str = "cyclic",
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        if len(regimes) < 2:
            raise ValueError("Need at least 2 regimes for a regime-switching benchmark.")
        if steps_per_regime < 2:
            raise ValueError("steps_per_regime must be >= 2.")
        if num_regimes_total < 1:
            raise ValueError("num_regimes_total must be >= 1.")
        if schedule not in ("cyclic", "random"):
            raise ValueError(f"Unknown schedule '{schedule}'. Use 'cyclic' or 'random'.")

        self.regimes = tuple(regimes)
        self.dt = float(dt)
        self.steps_per_regime = int(steps_per_regime)
        self.num_regimes_total = int(num_regimes_total)
        self.schedule = schedule
        self.noise_std = float(noise_std)
        self.seed = int(seed)

        self._build_trajectory()

    @property
    def input_dim(self) -> int:
        return 1

    def __len__(self) -> int:
        return self._num_steps

    def _build_trajectory(self) -> None:
        rng = np.random.default_rng(self.seed)
        num_r = len(self.regimes)
        regime_seq: list[int] = []
        if self.schedule == "cyclic":
            regime_seq = [i % num_r for i in range(self.num_regimes_total)]
        else:
            prev = -1
            for _ in range(self.num_regimes_total):
                choices = [r for r in range(num_r) if r != prev]
                nxt = int(rng.choice(choices))
                regime_seq.append(nxt)
                prev = nxt

        self.regime_sequence = regime_seq
        self._num_steps = self.steps_per_regime * self.num_regimes_total

        # Build length N + 1 points so step i has (u_t = u[i], u_next = u[i + 1]).
        n_pts = self._num_steps + 1
        t = np.arange(n_pts, dtype=np.float64) * self.dt
        regimes_arr = np.empty(n_pts, dtype=np.int64)
        freqs = np.empty(n_pts, dtype=np.float64)
        amps = np.empty(n_pts, dtype=np.float64)
        offsets = np.empty(n_pts, dtype=np.float64)

        for seg_idx, r_id in enumerate(regime_seq):
            start = seg_idx * self.steps_per_regime
            end = start + self.steps_per_regime
            spec = self.regimes[r_id]
            regimes_arr[start:end] = r_id
            freqs[start:end] = spec.freq_hz
            amps[start:end] = spec.amplitude
            offsets[start:end] = spec.offset

        # Final point continues the last regime.
        regimes_arr[-1] = regimes_arr[-2]
        freqs[-1] = freqs[-2]
        amps[-1] = amps[-2]
        offsets[-1] = offsets[-2]

        # Continuous phase integration across all steps.
        phase = np.zeros(n_pts, dtype=np.float64)
        phase[1:] = np.cumsum(2.0 * np.pi * freqs[:-1] * self.dt)

        u_clean = amps * np.sin(phase) + offsets
        if self.noise_std > 0.0:
            u_obs = u_clean + rng.normal(0.0, self.noise_std, size=n_pts)
        else:
            u_obs = u_clean.copy()

        self.t = t
        self.phase = phase
        self.regimes_per_step = regimes_arr[:-1]
        self.u_clean = u_clean.astype(np.float32)
        self.u_obs = u_obs.astype(np.float32)

    def __iter__(self) -> Iterator[StreamSample]:
        for i in range(self._num_steps):
            u_t = torch.tensor([self.u_obs[i]], dtype=torch.float32)
            u_next = torch.tensor([self.u_obs[i + 1]], dtype=torch.float32)
            yield StreamSample(
                step=i,
                t=float(self.t[i]),
                dt=self.dt,
                u_t=u_t,
                u_next=u_next,
                regime=int(self.regimes_per_step[i]),
            )
