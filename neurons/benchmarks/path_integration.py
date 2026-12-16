"""2D Egocentric Path Integration (Dead Reckoning + Landmark Loop Closure) benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor


@dataclass
class PathIntConfig:
    """Arena & smooth foraging kinematics for 2D egocentric path integration."""

    arena_half: float = 1.5
    dt: float = 0.05
    v_min: float = 0.25
    v_max: float = 0.95
    omega_std: float = 1.8
    omega_max: float = 3.0


def pose_to_obs(poses: Tensor, cfg: PathIntConfig) -> Tensor:
    """Convert `(..., 3)` pose `[x, y, theta]` to bounded `[x/L, y/L, sin θ, cos θ]`."""
    x_n = poses[..., 0:1] / cfg.arena_half
    y_n = poses[..., 1:2] / cfg.arena_half
    th = poses[..., 2:3]
    return torch.cat([x_n, y_n, torch.sin(th), torch.cos(th)], dim=-1)


def step_unicycle_rk4(pose: Tensor, v_omega: Tensor, dt: float) -> Tensor:
    """Exact RK4 integration of 2D egocentric unicycle `(x, y, theta)` given `(v, omega)`."""
    v = v_omega[..., 0:1]
    om = v_omega[..., 1:2]

    def _deriv(s: Tensor) -> Tensor:
        th = s[..., 2:3]
        return torch.cat([v * torch.cos(th), v * torch.sin(th), om], dim=-1)

    k1 = _deriv(pose)
    k2 = _deriv(pose + 0.5 * dt * k1)
    k3 = _deriv(pose + 0.5 * dt * k2)
    k4 = _deriv(pose + dt * k3)
    nxt = pose + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    # Wrap theta cleanly to [-pi, pi]
    th_w = torch.atan2(torch.sin(nxt[..., 2:3]), torch.cos(nxt[..., 2:3]))
    return torch.cat([nxt[..., :2], th_w], dim=-1)


def sample_foraging_batch(
    batch_size: int,
    num_steps: int,
    cfg: PathIntConfig | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Generate smooth rat-like 2D foraging trajectories inside `[-arena_half, arena_half]^2`.

    Returns:
        poses: `(num_steps + 1, batch_size, 3)` containing `[x, y, theta]`
        v_omega: `(num_steps, batch_size, 2)` containing strictly egocentric `[v_fwd, omega]`
    """
    c = cfg or PathIntConfig()
    B, T = int(batch_size), int(num_steps)
    lim = c.arena_half * 0.88

    # Random initial pose well inside the arena
    x0 = (torch.rand(B, 1, generator=generator) * 2.0 - 1.0) * (c.arena_half * 0.72)
    y0 = (torch.rand(B, 1, generator=generator) * 2.0 - 1.0) * (c.arena_half * 0.72)
    th0 = (torch.rand(B, 1, generator=generator) * 2.0 - 1.0) * math.pi
    pose = torch.cat([x0, y0, th0], dim=-1)

    # Ornstein-Uhlenbeck smooth speed and turn rate
    v = c.v_min + torch.rand(B, 1, generator=generator) * (c.v_max - c.v_min)
    om = torch.zeros(B, 1)

    poses = torch.empty(T + 1, B, 3, dtype=torch.float32)
    controls = torch.empty(T, B, 2, dtype=torch.float32)
    poses[0] = pose

    sqrt_dt = math.sqrt(c.dt)
    v_mid = 0.5 * (c.v_min + c.v_max)
    for t in range(T):
        # Smooth OU evolution of forward speed and angular velocity
        dv = -1.2 * (v - v_mid) * c.dt + 0.55 * sqrt_dt * torch.randn(B, 1, generator=generator)
        v = torch.clamp(v + dv, c.v_min, c.v_max)

        dom = -1.8 * om * c.dt + c.omega_std * sqrt_dt * torch.randn(B, 1, generator=generator)
        om = torch.clamp(om + dom, -c.omega_max, c.omega_max)

        # Gentle smooth steering away from walls when approaching boundary (purely via omega,
        # so the agent's egocentric [v, omega] record remains 100% physically exact!)
        px, py, th = pose[:, 0:1], pose[:, 1:2], pose[:, 2:3]
        near_wall = (px.abs() > lim) | (py.abs() > lim)
        if near_wall.any():
            # Angle pointing back toward arena center (0, 0)
            to_center = torch.atan2(-py, -px)
            ang_diff = torch.atan2(torch.sin(to_center - th), torch.cos(to_center - th))
            steer = torch.clamp(2.8 * ang_diff, -c.omega_max, c.omega_max)
            om = torch.where(near_wall, steer, om)

        vw = torch.cat([v, om], dim=-1)
        pose = step_unicycle_rk4(pose, vw, c.dt)
        controls[t] = vw
        poses[t + 1] = pose

    return poses.to(device=device, dtype=dtype), controls.to(device=device, dtype=dtype)


def compute_path_integration_metrics(
    true_poses: np.ndarray,
    pred_obs: np.ndarray,
    cfg: PathIntConfig,
) -> dict[str, float]:
    """Compute position RMSE, final drift, path-normalized drift, and heading error (deg).

    Args:
        true_poses: `(T, B, 3)` ground-truth `[x, y, theta]`
        pred_obs: `(T, B, 4)` predicted `[x/L, y/L, sin θ, cos θ]`
    """
    true_xy = true_poses[..., :2]
    pred_xy = pred_obs[..., :2] * cfg.arena_half
    pos_err = np.linalg.norm(true_xy - pred_xy, axis=-1)  # (T, B)

    # Path length walked by each trajectory
    step_d = np.linalg.norm(np.diff(true_xy, axis=0), axis=-1)
    total_path = np.maximum(1e-6, step_d.sum(axis=0))

    # Heading angular error in degrees
    true_th = true_poses[..., 2]
    pred_th = np.arctan2(pred_obs[..., 2], pred_obs[..., 3])
    ang_err = np.abs(np.arctan2(np.sin(true_th - pred_th), np.cos(true_th - pred_th)))
    ang_err_deg = np.degrees(ang_err)

    return {
        "mean_pos_err_m": float(pos_err.mean()),
        "rmse_pos_m": float(np.sqrt(np.mean(pos_err**2))),
        "final_pos_err_m": float(pos_err[-1].mean()),
        "mean_path_length_m": float(total_path.mean()),
        "drift_pct_of_path": float(100.0 * (pos_err[-1] / total_path).mean()),
        "mean_heading_err_deg": float(ang_err_deg.mean()),
        "final_heading_err_deg": float(ang_err_deg[-1].mean()),
    }
