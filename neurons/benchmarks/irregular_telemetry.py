"""Benchmark 3: Irregularly sampled 6-DoF planar Walker2D-style kinematics telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch

from neurons.benchmarks.base import StreamSample, StreamingBenchmark


@dataclass(frozen=True)
class GaitRegime:
    """Biomechanical gait parameters for one locomotion regime."""

    freq_hz: float
    hip_amp: float
    knee_amp: float
    torso_pitch: float
    torso_height: float
    asymmetry: float = 1.0
    name: str = ""


DEFAULT_GAITS: tuple[GaitRegime, ...] = (
    GaitRegime(0.75, 0.55, 0.70, 0.10, 0.15, 1.00, "slow_walk"),
    GaitRegime(1.40, 0.95, 1.15, 0.40, -0.10, 1.00, "brisk_stride"),
    GaitRegime(1.05, 0.80, 0.95, -0.15, -0.25, 0.50, "asymmetric_recovery"),
)

CHANNEL_NAMES: tuple[str, ...] = (
    "torso_z",
    "torso_pitch",
    "r_hip",
    "r_knee",
    "l_hip",
    "l_knee",
)


class IrregularWalkerTelemetry(StreamingBenchmark):
    """6-DoF coupled bipedal kinematics sampled at irregular intervals with packet drops.

    Underlying gait phase and smooth parameter envelopes evolve in true continuous time,
    while telemetry packets arrive at irregular `dt_k` drawn from a log-normal process
    plus bursty dropout gaps (`[0.12 s, 0.24 s]`).
    """

    def __init__(
        self,
        num_steps: int = 8000,
        regimes: Sequence[GaitRegime] = DEFAULT_GAITS,
        regime_duration_s: float = 12.0,
        dt_median: float = 0.03,
        dt_log_std: float = 0.55,
        dt_min: float = 0.008,
        dt_max_base: float = 0.10,
        dropout_prob: float = 0.12,
        dropout_range: tuple[float, float] = (0.12, 0.24),
        irregular: bool = True,
        noise_std: float = 0.02,
        transition_tau_s: float = 0.5,
        seed: int = 42,
    ) -> None:
        if num_steps < 2:
            raise ValueError("num_steps must be >= 2.")
        self.num_steps = int(num_steps)
        self.regimes = tuple(regimes)
        self.regime_duration_s = float(regime_duration_s)
        self.dt_median = float(dt_median)
        self.dt_log_std = float(dt_log_std)
        self.dt_min = float(dt_min)
        self.dt_max_base = float(dt_max_base)
        self.dropout_prob = float(dropout_prob)
        self.dropout_range = (float(dropout_range[0]), float(dropout_range[1]))
        self.irregular = bool(irregular)
        self.noise_std = float(noise_std)
        self.transition_tau_s = float(transition_tau_s)
        self.seed = int(seed)

        self._build_trajectory()

    @property
    def input_dim(self) -> int:
        return 6

    def __len__(self) -> int:
        return self.num_steps

    def _build_trajectory(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = self.num_steps

        # Generate irregular time intervals dt_k
        if self.irregular:
            base = rng.lognormal(mean=np.log(self.dt_median), sigma=self.dt_log_std, size=n)
            dts = np.clip(base, self.dt_min, self.dt_max_base)
            drops = rng.random(n) < self.dropout_prob
            dts[drops] = rng.uniform(self.dropout_range[0], self.dropout_range[1], size=int(np.sum(drops)))
        else:
            dts = np.full(n, self.dt_median, dtype=np.float64)

        t = np.zeros(n + 1, dtype=np.float64)
        t[1:] = np.cumsum(dts)

        # Evaluate true continuous-time gait dynamics across exact timestamps using fine substeps
        num_r = len(self.regimes)
        regime_ids = (np.floor(t / self.regime_duration_s).astype(np.int64)) % num_r

        def _regime_vec(r_idx: int) -> np.ndarray:
            g = self.regimes[r_idx]
            return np.array(
                [g.freq_hz, g.hip_amp, g.knee_amp, g.torso_pitch, g.torso_height, g.asymmetry],
                dtype=np.float64,
            )

        p = _regime_vec(int(regime_ids[0]))
        phi = 0.0
        params_hist = np.empty((n + 1, 6), dtype=np.float64)
        phi_hist = np.empty(n + 1, dtype=np.float64)
        params_hist[0] = p
        phi_hist[0] = phi

        max_sub = 0.005
        for i in range(n):
            dt_i = dts[i]
            n_sub = max(1, int(np.ceil(dt_i / max_sub)))
            h = dt_i / n_sub
            t_cur = t[i]
            for _ in range(n_sub):
                r_cur = int(np.floor(t_cur / self.regime_duration_s)) % num_r
                target_p = _regime_vec(r_cur)
                p = p + (h / self.transition_tau_s) * (target_p - p)
                phi = phi + 2.0 * np.pi * p[0] * h
                t_cur += h
            params_hist[i + 1] = p
            phi_hist[i + 1] = phi

        freq = params_hist[:, 0]
        hip = params_hist[:, 1]
        knee = params_hist[:, 2]
        pitch = params_hist[:, 3]
        height = params_hist[:, 4]
        asym = params_hist[:, 5]

        # 6-DoF coupled planar bipedal kinematics
        torso_z = height + 0.25 * np.cos(2.0 * phi_hist) - 0.12 * np.sin(phi_hist) * (1.0 - asym)
        torso_pitch = pitch + 0.18 * np.sin(2.0 * phi_hist - 0.4) + 0.16 * np.cos(phi_hist) * (1.0 - asym)
        r_hip = hip * (np.sin(phi_hist) + 0.22 * np.sin(2.0 * phi_hist - 0.5))
        r_knee = knee * (0.55 * np.sin(phi_hist - 1.1) - 0.45 * np.cos(2.0 * phi_hist - 0.8))
        l_hip = asym * hip * (np.sin(phi_hist + np.pi) + 0.22 * np.sin(2.0 * (phi_hist + np.pi) - 0.5))
        l_knee = asym * knee * (
            0.55 * np.sin(phi_hist + np.pi - 1.1) - 0.45 * np.cos(2.0 * (phi_hist + np.pi) - 0.8)
        )

        raw_u = np.column_stack([torso_z, torso_pitch, r_hip, r_knee, l_hip, l_knee])
        self.u_mean = raw_u.mean(axis=0)
        self.u_std = raw_u.std(axis=0) + 1e-8
        u_clean = (raw_u - self.u_mean) / self.u_std

        if self.noise_std > 0.0:
            u_obs = u_clean + rng.normal(0.0, self.noise_std, size=u_clean.shape)
        else:
            u_obs = u_clean.copy()

        hidden = np.column_stack([freq, hip, np.sin(phi_hist), np.cos(phi_hist), asym])

        self.t = t
        self.dts = dts
        self.regimes_per_step = regime_ids[:-1]
        self.u_clean = u_clean.astype(np.float32)
        self.u_obs = u_obs.astype(np.float32)
        self.hidden = hidden.astype(np.float32)

    def __iter__(self) -> Iterator[StreamSample]:
        for i in range(self.num_steps):
            yield StreamSample(
                step=i,
                t=float(self.t[i]),
                dt=float(self.dts[i]),
                u_t=torch.from_numpy(self.u_obs[i].copy()),
                u_next=torch.from_numpy(self.u_obs[i + 1].copy()),
                regime=int(self.regimes_per_step[i]),
                hidden_state=torch.from_numpy(self.hidden[i].copy()),
            )
