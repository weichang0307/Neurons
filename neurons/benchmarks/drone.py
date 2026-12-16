"""Benchmark 8: Differentiable 2D Planar Quadrotor Drone with Hidden Wind & Sensor Blackouts."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor


@dataclass
class DronePhysicsConfig:
    """Physical parameters for a 2D planar quadrotor drone."""

    mass: float = 1.0
    gravity: float = 9.81
    arm_length: float = 0.25
    inertia: float = 0.04
    linear_drag: float = 0.12
    angular_drag: float = 0.04
    max_thrust: float = 10.5  # per rotor (2 * 10.5 = 21 N ~= 2.14 * m * g)
    x_limit: float = 3.0
    y_limit: float = 2.0
    max_wind_x: float = 4.5  # N (up to ~46% of drone weight!)
    max_wind_y: float = 2.0  # N
    dt: float = 0.04
    substeps: int = 2

    @property
    def hover_thrust(self) -> float:
        return 0.5 * self.mass * self.gravity


def drone_deriv(
    state: Tensor,
    thrusts: Tensor,
    wind: Tensor,
    cfg: DronePhysicsConfig,
    rotor_scale: Tensor | None = None,
) -> Tensor:
    """Exact 2D planar quadrotor rigid-body ODE.

    Args:
        state: `(B, 6)` tensor `[x, y, vx, vy, theta, omega]`.
            `theta = 0` is level upright; `theta > 0` tilts counter-clockwise (thrust pushes left `-x`);
            `theta < 0` tilts clockwise (thrust pushes right `+x`).
        thrusts: `(B, 2)` tensor `[T_left, T_right]` in `[0, max_thrust]`.
        wind: `(B, 2)` tensor `[wind_x, wind_y]` external force in Newtons (UNOBSERVED by agent!).
        rotor_scale: optional `(B, 2)` multiplicative rotor efficiency (e.g. `[1.0, 0.8]` for rotor fault).
    """
    x = state[:, 0]
    y = state[:, 1]
    vx = state[:, 2]
    vy = state[:, 3]
    theta = state[:, 4]
    omega = state[:, 5]

    eff_t = thrusts if rotor_scale is None else thrusts * rotor_scale
    t_l = eff_t[:, 0]
    t_r = eff_t[:, 1]
    t_tot = t_l + t_r
    torque = cfg.arm_length * (t_r - t_l)

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    # Soft differentiable arena boundary cushion outside [-x_limit, x_limit] x [-y_limit, y_limit]
    ex_x = torch.relu(x.abs() - cfg.x_limit)
    ex_y = torch.relu(y.abs() - cfg.y_limit)
    wall_fx = -torch.sign(x) * (60.0 * ex_x + 10.0 * (ex_x > 0).to(x.dtype) * vx * torch.sign(x))
    wall_fy = -torch.sign(y) * (60.0 * ex_y + 10.0 * (ex_y > 0).to(y.dtype) * vy * torch.sign(y))

    ax = (-t_tot * sin_t + wind[:, 0] - cfg.linear_drag * vx + wall_fx) / cfg.mass
    ay = (t_tot * cos_t - cfg.mass * cfg.gravity + wind[:, 1] - cfg.linear_drag * vy + wall_fy) / cfg.mass
    alpha = (torque - cfg.angular_drag * omega) / cfg.inertia
    return torch.stack([vx, vy, ax, ay, omega, alpha], dim=-1)


def step_drone_rk4(
    state: Tensor,
    thrusts: Tensor,
    wind: Tensor,
    cfg: DronePhysicsConfig,
    dt: float | None = None,
    rotor_scale: Tensor | None = None,
) -> Tensor:
    """Differentiable sub-stepped RK4 integrator for 2D planar quadrotor."""
    step_dt = cfg.dt if dt is None else float(dt)
    sub_dt = step_dt / float(cfg.substeps)
    u = torch.clamp(thrusts, 0.0, cfg.max_thrust)
    s = state
    for _ in range(cfg.substeps):
        k1 = drone_deriv(s, u, wind, cfg, rotor_scale=rotor_scale)
        k2 = drone_deriv(s + 0.5 * sub_dt * k1, u, wind, cfg, rotor_scale=rotor_scale)
        k3 = drone_deriv(s + 0.5 * sub_dt * k2, u, wind, cfg, rotor_scale=rotor_scale)
        k4 = drone_deriv(s + sub_dt * k3, u, wind, cfg, rotor_scale=rotor_scale)
        s = s + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return s


def drone_position_obs(state: Tensor, cfg: DronePhysicsConfig) -> Tensor:
    """Position + attitude observation ONLY: `[x/x_limit, y/y_limit, sin(theta), cos(theta)]`.

    Strictly excludes `(vx, vy, omega)` AND excludes the hidden wind `(wind_x, wind_y)`.
    """
    return torch.stack(
        [
            state[:, 0] / cfg.x_limit,
            state[:, 1] / cfg.y_limit,
            torch.sin(state[:, 4]),
            torch.cos(state[:, 4]),
        ],
        dim=-1,
    )


def sample_drone_init(
    batch_size: int,
    cfg: DronePhysicsConfig,
    mode: str = "mixed",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample `(state, target_xy, wind_xy)` for training or evaluation.

    Returns:
        state: `(B, 6)` `[x, y, vx, vy, theta, omega]`
        target: `(B, 2)` `[x_tgt, y_tgt]`
        wind: `(B, 2)` `[wind_x, wind_y]`
    """
    s = torch.zeros(batch_size, 6, device=device, dtype=dtype)
    tgt = torch.zeros(batch_size, 2, device=device, dtype=dtype)
    wind = torch.zeros(batch_size, 2, device=device, dtype=dtype)

    if mode == "center_hover":
        return s, tgt, wind

    if mode == "mixed":
        s[:, 0] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.8
        s[:, 1] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.1
        s[:, 2] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.2
        s[:, 3] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.9
        s[:, 4] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 0.45
        s[:, 5] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.0
        tgt[:, 0] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.8
        tgt[:, 1] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * 1.0
        wind[:, 0] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * cfg.max_wind_x
        wind[:, 1] = (torch.rand(batch_size, device=device, dtype=dtype, generator=generator) * 2 - 1) * cfg.max_wind_y
        return s, tgt, wind

    raise ValueError(f"Unknown drone init mode '{mode}'")


def make_drone_eval_course(
    num_steps: int,
    dt: float,
    include_wind: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic multi-waypoint + switching-crosswind evaluation course.

    Returns:
        targets: `(T, 2)` waypoint coordinates `[x_tgt, y_tgt]`
        winds: `(T, 2)` smooth-stepped hidden wind force `[wind_x, wind_y]` in Newtons
    """
    t = np.arange(num_steps, dtype=np.float64) * dt
    targets = np.zeros((num_steps, 2), dtype=np.float32)
    winds = np.zeros((num_steps, 2), dtype=np.float32)

    # 4 waypoints over a 16s course: (-1.4, 0.4) -> (+1.5, 0.7) -> (+1.3, -0.7) -> (0.0, 0.1)
    for i, ti in enumerate(t):
        if ti < 4.0:
            targets[i] = [-1.4, 0.4]
        elif ti < 8.0:
            targets[i] = [1.5, 0.7]
        elif ti < 12.0:
            targets[i] = [1.3, -0.7]
        else:
            targets[i] = [0.0, 0.1]

        if include_wind:
            # Switching strong hidden crosswind + vertical gust (smooth 0.3s transitions)
            if ti < 3.2:
                wx, wy = -3.6, 0.8
            elif ti < 7.2:
                wx, wy = 4.2, -1.3
            elif ti < 11.2:
                wx, wy = -4.0, -0.9
            else:
                wx, wy = 3.5, 1.4
            winds[i] = [wx, wy]

    # Smooth wind transitions slightly (0.2s moving average) so physical gusts are realistic
    if include_wind and num_steps > 5:
        k = np.ones(5, dtype=np.float32) / 5.0
        winds[:, 0] = np.convolve(winds[:, 0], k, mode="same")
        winds[:, 1] = np.convolve(winds[:, 1], k, mode="same")
    return targets, winds


def compute_drone_metrics(
    states: np.ndarray,
    targets: np.ndarray,
    thrusts: np.ndarray,
    cfg: DronePhysicsConfig,
) -> dict[str, float]:
    """Compute waypoint tracking RMSE, hover precision, attitude stability, and crash safety."""
    pos = states[:, :2]
    err = pos - targets
    dist = np.linalg.norm(err, axis=-1)
    theta = states[:, 4]
    cos_t = np.cos(theta)
    in_bounds = (np.abs(states[:, 0]) <= cfg.x_limit) & (np.abs(states[:, 1]) <= cfg.y_limit)
    upright = cos_t >= 0.35  # within ~70 deg (no flip/crash)
    # Exclude first 1.5s of transient after each waypoint jump? Report both overall and settled!
    return {
        "mean_dist_m": float(dist.mean()),
        "rmse_m": float(np.sqrt(np.mean(dist**2))),
        "within_0p25m_frac": float((dist <= 0.25).mean()),
        "within_0p50m_frac": float((dist <= 0.50).mean()),
        "upright_frac": float(upright.mean()),
        "min_cos_theta": float(cos_t.min()),
        "in_bounds_frac": float(in_bounds.mean()),
        "crashed": bool((cos_t < 0.0).any() or (~in_bounds).any()),
        "mean_total_thrust_n": float(thrusts.sum(axis=-1).mean()),
    }
