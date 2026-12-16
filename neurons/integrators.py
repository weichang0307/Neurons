"""Explicit continuous-time ODE integrators supporting scalar or batched dt."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

VectorFieldFn = Callable[[Tensor, Tensor], Tensor]
IntegratorFn = Callable[[VectorFieldFn, Tensor, Tensor, float | Tensor], Tensor]


def _prepare_dt(dt: float | Tensor, ref: Tensor) -> float | Tensor:
    """Broadcast tensor dt to match state shape (..., state_dim)."""
    if isinstance(dt, Tensor):
        dt_t = dt.to(device=ref.device, dtype=ref.dtype)
        while dt_t.ndim < ref.ndim:
            dt_t = dt_t.unsqueeze(-1)
        return dt_t
    return float(dt)


def euler_step(
    fn: VectorFieldFn,
    x: Tensor,
    inp: Tensor,
    dt: float | Tensor,
) -> Tensor:
    """1st-order explicit Euler step with zero-order hold on inp."""
    h = _prepare_dt(dt, x)
    return x + h * fn(x, inp)


def heun_step(
    fn: VectorFieldFn,
    x: Tensor,
    inp: Tensor,
    dt: float | Tensor,
) -> Tensor:
    """2nd-order explicit Heun (trapezoidal / RK2) step with zero-order hold on inp."""
    h = _prepare_dt(dt, x)
    k1 = fn(x, inp)
    k2 = fn(x + h * k1, inp)
    return x + 0.5 * h * (k1 + k2)


def midpoint_step(
    fn: VectorFieldFn,
    x: Tensor,
    inp: Tensor,
    dt: float | Tensor,
) -> Tensor:
    """2nd-order explicit Midpoint (RK2) step with zero-order hold on inp."""
    h = _prepare_dt(dt, x)
    k1 = fn(x, inp)
    k2 = fn(x + 0.5 * h * k1, inp)
    return x + h * k2


def rk4_step(
    fn: VectorFieldFn,
    x: Tensor,
    inp: Tensor,
    dt: float | Tensor,
) -> Tensor:
    """4th-order Runge-Kutta step with zero-order hold on inp."""
    h = _prepare_dt(dt, x)
    k1 = fn(x, inp)
    k2 = fn(x + 0.5 * h * k1, inp)
    k3 = fn(x + 0.5 * h * k2, inp)
    k4 = fn(x + h * k3, inp)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


INTEGRATORS: dict[str, IntegratorFn] = {
    "euler": euler_step,
    "heun": heun_step,
    "midpoint": midpoint_step,
    "rk4": rk4_step,
}


def get_integrator(name: str) -> IntegratorFn:
    """Look up an integrator step function by name."""
    key = name.lower()
    if key not in INTEGRATORS:
        valid = ", ".join(sorted(INTEGRATORS))
        raise ValueError(f"Unknown integrator '{name}'. Valid options: {valid}")
    return INTEGRATORS[key]


def integrate_step(
    integrator: IntegratorFn,
    fn: VectorFieldFn,
    x: Tensor,
    inp: Tensor,
    dt: float | Tensor,
    max_sub_dt: float | None = None,
) -> Tensor:
    """Integrate over dt, subdividing into uniform substeps if dt > max_sub_dt."""
    if max_sub_dt is None:
        return integrator(fn, x, inp, dt)
    if max_sub_dt <= 0.0:
        raise ValueError(f"max_sub_dt must be > 0, got {max_sub_dt}")

    max_val = float(dt.max().item()) if isinstance(dt, Tensor) else float(dt)
    if max_val <= max_sub_dt:
        return integrator(fn, x, inp, dt)

    n_sub = max(1, int(math.ceil(max_val / max_sub_dt)))
    sub_dt = dt / n_sub
    cur = x
    for _ in range(n_sub):
        cur = integrator(fn, cur, inp, sub_dt)
    return cur
