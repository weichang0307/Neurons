"""Benchmark 7: Differentiable continuous-time Cart-Pole Swing-Up & Balance (position-only obs)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor


@dataclass
class CartPolePhysicsConfig:
    """Physical parameters for continuous-time underactuated Cart-Pole."""

    cart_mass: float = 1.0
    pole_mass: float = 0.15
    pole_half_length: float = 0.5
    gravity: float = 9.81
    cart_friction: float = 0.05
    pole_friction: float = 0.01
    max_force: float = 15.0
    track_limit: float = 2.4
    dt: float = 0.04
    substeps: int = 2


def cartpole_deriv(
    state: Tensor,
    force: Tensor,
    cfg: CartPolePhysicsConfig,
) -> Tensor:
    """Exact coupled nonlinear Lagrangian ODE for Cart-Pole.

    Args:
        state: `(B, 4)` tensor `[x, x_dot, theta, theta_dot]`, where `theta = 0` is upright
               and `theta = pi` is hanging straight down.
        force: `(B, 1)` horizontal force applied to cart.
    """
    x_dot = state[:, 1]
    theta = state[:, 2]
    theta_dot = state[:, 3]
    u = force[:, 0]

    M = cfg.cart_mass
    m = cfg.pole_mass
    L = cfg.pole_half_length
    g = cfg.gravity
    tot_m = M + m

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    # Soft track boundary spring-damper if cart approaches rails (differentiable)
    x = state[:, 0]
    rail_excess = torch.relu(x.abs() - cfg.track_limit)
    rail_force = -torch.sign(x) * (120.0 * rail_excess + 15.0 * (rail_excess > 0).to(x.dtype) * x_dot * torch.sign(x))
    u_eff = u + rail_force

    temp = (u_eff + m * L * (theta_dot**2) * sin_t - cfg.cart_friction * x_dot) / tot_m
    denom = L * (4.0 / 3.0 - (m * (cos_t**2)) / tot_m)
    theta_acc = (g * sin_t - cos_t * temp - (cfg.pole_friction * theta_dot) / (m * L)) / denom
    x_acc = temp - (m * L * theta_acc * cos_t) / tot_m
    return torch.stack([x_dot, x_acc, theta_dot, theta_acc], dim=-1)


def step_cartpole_rk4(
    state: Tensor,
    force: Tensor,
    cfg: CartPolePhysicsConfig,
    dt: float | None = None,
) -> Tensor:
    """Differentiable sub-stepped RK4 step for Cart-Pole state `(B, 4)`."""
    step_dt = cfg.dt if dt is None else float(dt)
    sub_dt = step_dt / float(cfg.substeps)
    u = torch.clamp(force, -cfg.max_force, cfg.max_force)
    s = state
    for _ in range(cfg.substeps):
        k1 = cartpole_deriv(s, u, cfg)
        k2 = cartpole_deriv(s + 0.5 * sub_dt * k1, u, cfg)
        k3 = cartpole_deriv(s + 0.5 * sub_dt * k2, u, cfg)
        k4 = cartpole_deriv(s + sub_dt * k3, u, cfg)
        s = s + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return s


def cartpole_position_obs(state: Tensor, cfg: CartPolePhysicsConfig) -> Tensor:
    """Position-only observation `[x / track_limit, sin(theta), cos(theta)]` (NO velocities!)."""
    x_norm = state[:, 0:1] / cfg.track_limit
    sin_t = torch.sin(state[:, 2:3])
    cos_t = torch.cos(state[:, 2:3])
    return torch.cat([x_norm, sin_t, cos_t], dim=-1)


def sample_cartpole_init(
    batch_size: int,
    mode: str = "mixed",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample initial states `(B, 4)` for training or evaluation.

    Modes:
    - `mixed`: 35% near bottom (pi +/- 0.25), 25% near top (0 +/- 0.35), 40% uniform [-pi, pi].
    - `bottom`: hanging straight down (`theta = pi`, zero velocity) with optional tiny noise.
    - `bottom_exact`: exact dead-bottom `[0, 0, pi, 0]`.
    - `upright`: balanced upright `[0, 0, 0, 0]`.
    """
    s = torch.zeros(batch_size, 4, device=device, dtype=dtype)
    if mode == "bottom_exact":
        s[:, 2] = math.pi
        return s
    if mode == "upright":
        return s
    if mode == "bottom":
        s[:, 0] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.15
        s[:, 2] = math.pi + (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.08
        s[:, 3] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.15
        return s
    if mode == "mixed":
        u_sel = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
        theta = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * math.pi
        bottom_mask = u_sel < 0.35
        top_mask = (u_sel >= 0.35) & (u_sel < 0.60)
        theta_bot = math.pi + (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.25
        theta_top = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.35
        theta = torch.where(bottom_mask, theta_bot, torch.where(top_mask, theta_top, theta))
        s[:, 0] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.0
        s[:, 1] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.2
        s[:, 2] = theta
        s[:, 3] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 3.5
        return s
    raise ValueError(f"Unknown Cart-Pole init mode '{mode}'")


def compute_cartpole_metrics(
    states: np.ndarray,
    forces: np.ndarray,
    dt: float,
    track_limit: float = 2.4,
    upright_cos_thresh: float = 0.90,
) -> dict:
    """Compute swing-up time, upright fraction, centering, and stability metrics.

    Args:
        states: `(T, 4)` array `[x, x_dot, theta, theta_dot]`.
        forces: `(T,)` array of applied forces.
    """
    x = states[:, 0]
    theta = states[:, 2]
    theta_dot = states[:, 3]
    cos_t = np.cos(theta)
    upright = cos_t >= upright_cos_thresh

    # Time to first sustained upright balance (>= 15 consecutive steps upright)
    swing_up_time: float | None = None
    run = 0
    for i, ok in enumerate(upright):
        run = run + 1 if ok else 0
        if run >= 15:
            swing_up_time = float((i - 14) * dt)
            break

    half = len(cos_t) // 2
    return {
        "mean_cos_theta": float(cos_t.mean()),
        "second_half_mean_cos": float(cos_t[half:].mean()),
        "upright_fraction": float(upright.mean()),
        "second_half_upright_fraction": float(upright[half:].mean()),
        "swing_up_time_s": swing_up_time,
        "mean_abs_x": float(np.abs(x).mean()),
        "max_abs_x": float(np.abs(x).max()),
        "in_track_fraction": float((np.abs(x) <= track_limit).mean()),
        "second_half_rms_theta_dot": float(np.sqrt(np.mean(theta_dot[half:] ** 2))),
        "mean_abs_force": float(np.abs(forces).mean()),
    }
