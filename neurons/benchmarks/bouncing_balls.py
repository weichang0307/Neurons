"""Benchmark 4: 2D elastic bouncing ball(s) crossing an opaque spatial occluder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from neurons.benchmarks.base import StreamSample, StreamingBenchmark


@dataclass
class OccludedStreamSample(StreamSample):
    """StreamSample extended with visibility flags for spatial blind spots."""

    observed: bool = True
    next_observed: bool = True
    true_u_next: torch.Tensor | None = None


class OccludedBouncingBalls(StreamingBenchmark):
    """2D elastic bouncing ball(s) in [-1, 1]^2 with an opaque central curtain.

    When a ball enters the vertical blind spot `occluder_x[0] <= x <= occluder_x[1]`,
    `observed=False` and `u_t` is zeroed out, forcing the network to coast autonomously
    without sensory updates or `e1` supervision until re-emergence.
    """

    def __init__(
        self,
        num_steps: int = 8000,
        dt: float = 0.05,
        substeps: int = 10,
        box_limit: float = 1.0,
        occluder_x: tuple[float, float] = (-0.35, 0.35),
        speed_range: tuple[float, float] = (0.85, 1.25),
        gravity: float = 0.0,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        if num_steps < 2:
            raise ValueError("num_steps must be >= 2.")
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.box_limit = float(box_limit)
        self.occluder_x = (float(occluder_x[0]), float(occluder_x[1]))
        self.speed_range = (float(speed_range[0]), float(speed_range[1]))
        self.gravity = float(gravity)
        self.noise_std = float(noise_std)
        self.seed = int(seed)

        self._build_trajectory()

    @property
    def input_dim(self) -> int:
        return 2

    def __len__(self) -> int:
        return self.num_steps

    def _build_trajectory(self) -> None:
        rng = np.random.default_rng(self.seed)
        lim = self.box_limit
        occ_lo, occ_hi = self.occluder_x

        # Start outside the occluder with a non-axis-aligned velocity so trajectories cover the box
        x0 = float(rng.choice([-0.75, 0.75]) + rng.uniform(-0.15, 0.15))
        if self.gravity > 0.0:
            y0 = float(rng.uniform(0.15, 0.70))
            vx0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(*self.speed_range))
            vy0 = float(rng.uniform(-0.35, 0.45))
            vel = np.array([vx0, vy0], dtype=np.float64)
        else:
            y0 = float(rng.uniform(-0.75, 0.75))
            speed = float(rng.uniform(*self.speed_range))
            # Avoid nearly vertical paths that stay permanently inside/outside the curtain
            angle = float(rng.choice([0.0, np.pi]) + rng.uniform(-0.65, 0.65))
            vel = np.array([speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float64)
            if abs(vel[1]) < 0.25:
                vel[1] = 0.45 * np.sign(vel[1] if vel[1] != 0 else 1.0)
        pos = np.array([x0, y0], dtype=np.float64)

        n_pts = self.num_steps + 1
        positions = np.empty((n_pts, 2), dtype=np.float64)
        velocities = np.empty((n_pts, 2), dtype=np.float64)
        positions[0] = pos
        velocities[0] = vel

        sub_dt = self.dt / self.substeps
        for i in range(1, n_pts):
            for _ in range(self.substeps):
                if self.gravity != 0.0:
                    vel[1] -= self.gravity * sub_dt
                pos = pos + sub_dt * vel
                for axis in (0, 1):
                    if pos[axis] > lim:
                        pos[axis] = 2.0 * lim - pos[axis]
                        vel[axis] = -vel[axis]
                    elif pos[axis] < -lim:
                        pos[axis] = -2.0 * lim - pos[axis]
                        vel[axis] = -vel[axis]
            positions[i] = pos
            velocities[i] = vel

        visible = (positions[:, 0] < occ_lo) | (positions[:, 0] > occ_hi)
        if self.noise_std > 0.0:
            obs = positions + rng.normal(0.0, self.noise_std, size=positions.shape)
        else:
            obs = positions.copy()
        obs[~visible] = 0.0

        self.t = np.arange(n_pts, dtype=np.float64) * self.dt
        self.positions = positions.astype(np.float32)
        self.velocities = velocities.astype(np.float32)
        self.hidden = np.hstack([positions, velocities]).astype(np.float32)
        self.visible = visible
        self.u_obs = obs.astype(np.float32)

    def __iter__(self) -> Iterator[OccludedStreamSample]:
        for i in range(self.num_steps):
            vis_now = bool(self.visible[i])
            vis_next = bool(self.visible[i + 1])
            yield OccludedStreamSample(
                step=i,
                t=float(self.t[i]),
                dt=self.dt,
                u_t=torch.from_numpy(self.u_obs[i].copy()),
                u_next=torch.from_numpy(self.u_obs[i + 1].copy()),
                true_u_next=torch.from_numpy(self.positions[i + 1].copy()),
                regime=1 if vis_now else 0,  # 1 = visible, 0 = occluded
                hidden_state=torch.from_numpy(self.hidden[i].copy()),
                observed=vis_now,
                next_observed=vis_next,
            )
