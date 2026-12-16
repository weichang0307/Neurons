"""Benchmark 2: Partially observed chaotic Lorenz-63 dynamical system."""

from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import torch

from neurons.benchmarks.base import StreamSample, StreamingBenchmark


def _lorenz_rhs(
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    x, y, z = state[0], state[1], state[2]
    return np.array(
        [
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z,
        ],
        dtype=np.float64,
    )


def _rk4_np(state: np.ndarray, dt: float, sigma: float, rho: float, beta: float) -> np.ndarray:
    k1 = _lorenz_rhs(state, sigma, rho, beta)
    k2 = _lorenz_rhs(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = _lorenz_rhs(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = _lorenz_rhs(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class PartiallyObservedLorenz(StreamingBenchmark):
    """Online partially observed Lorenz-63 stream.

    By default, only the standardized x-coordinate (`obs_dims=(0,)`) is observed,
    while (y, z) remain hidden in `StreamSample.hidden_state` for post-hoc
    reconstruction probes. `StreamSample.regime` records the active butterfly wing
    (`0` for x < 0, `1` for x >= 0).
    """

    def __init__(
        self,
        num_steps: int = 8000,
        dt: float = 0.02,
        substeps: int = 4,
        burn_in_steps: int = 500,
        obs_dims: Sequence[int] = (0,),
        noise_std: float = 0.0,
        normalize: bool = True,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        seed: int = 42,
    ) -> None:
        if num_steps < 2:
            raise ValueError("num_steps must be >= 2.")
        if substeps < 1:
            raise ValueError("substeps must be >= 1.")
        if not obs_dims or any(d not in (0, 1, 2) for d in obs_dims):
            raise ValueError(f"obs_dims must be a non-empty subset of (0, 1, 2), got {obs_dims}")

        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.burn_in_steps = int(burn_in_steps)
        self.obs_dims = tuple(int(d) for d in obs_dims)
        self.noise_std = float(noise_std)
        self.normalize = bool(normalize)
        self.sigma = float(sigma)
        self.rho = float(rho)
        self.beta = float(beta)
        self.seed = int(seed)

        self._build_trajectory()

    @property
    def input_dim(self) -> int:
        return len(self.obs_dims)

    def __len__(self) -> int:
        return self.num_steps

    def _build_trajectory(self) -> None:
        rng = np.random.default_rng(self.seed)
        # Small random perturbation near canonical attractor initial point
        state = np.array([1.0, 1.0, 1.0], dtype=np.float64) + rng.normal(0.0, 0.5, size=3)
        sub_dt = self.dt / self.substeps

        for _ in range(self.burn_in_steps):
            for _ in range(self.substeps):
                state = _rk4_np(state, sub_dt, self.sigma, self.rho, self.beta)

        n_pts = self.num_steps + 1
        raw = np.empty((n_pts, 3), dtype=np.float64)
        raw[0] = state
        for i in range(1, n_pts):
            for _ in range(self.substeps):
                state = _rk4_np(state, sub_dt, self.sigma, self.rho, self.beta)
            raw[i] = state

        self.state_mean = raw.mean(axis=0)
        self.state_std = raw.std(axis=0) + 1e-8
        if self.normalize:
            states = (raw - self.state_mean) / self.state_std
        else:
            states = raw.copy()

        obs_clean = states[:, list(self.obs_dims)]
        if self.noise_std > 0.0:
            obs = obs_clean + rng.normal(0.0, self.noise_std, size=obs_clean.shape)
        else:
            obs = obs_clean.copy()

        self.t = np.arange(n_pts, dtype=np.float64) * self.dt
        self.states_raw = raw.astype(np.float32)
        self.states = states.astype(np.float32)
        self.u_clean = obs_clean.astype(np.float32)
        self.u_obs = obs.astype(np.float32)
        # Butterfly wing indicator (0 = left wing x < 0, 1 = right wing x >= 0)
        self.wings = (raw[:-1, 0] >= 0.0).astype(np.int64)

    def __iter__(self) -> Iterator[StreamSample]:
        for i in range(self.num_steps):
            u_t = torch.from_numpy(self.u_obs[i].copy())
            u_next = torch.from_numpy(self.u_obs[i + 1].copy())
            hidden = torch.from_numpy(self.states[i].copy())
            yield StreamSample(
                step=i,
                t=float(self.t[i]),
                dt=self.dt,
                u_t=u_t,
                u_next=u_next,
                regime=int(self.wings[i]),
                hidden_state=hidden,
            )
