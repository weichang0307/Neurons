"""Tests for explicit continuous-time ODE integrators."""

from __future__ import annotations

import math

import pytest
import torch

from neurons.integrators import euler_step, get_integrator, heun_step, rk4_step


def _harmonic_oscillator(x: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    # dx0/dt = x1, dx1/dt = -x0
    return torch.stack([x[..., 1], -x[..., 0]], dim=-1)


def _integrate_oscillator(step_fn, dt: float, total_time: float = 1.0) -> float:
    n_steps = int(round(total_time / dt))
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    u = torch.zeros(1, 1, dtype=torch.float64)
    for _ in range(n_steps):
        x = step_fn(_harmonic_oscillator, x, u, dt)
    t_final = n_steps * dt
    exact = torch.tensor([[math.cos(t_final), -math.sin(t_final)]], dtype=torch.float64)
    return float((x - exact).norm().item())


@pytest.mark.parametrize(
    ("name", "expected_order"),
    [
        ("euler", 1),
        ("heun", 2),
        ("rk4", 4),
    ],
)
def test_integrator_convergence_order(name: str, expected_order: int) -> None:
    step_fn = get_integrator(name)
    err_coarse = _integrate_oscillator(step_fn, dt=0.1)
    err_fine = _integrate_oscillator(step_fn, dt=0.05)
    observed_order = math.log2(err_coarse / err_fine)
    assert observed_order == pytest.approx(expected_order, abs=0.25)


def test_batched_variable_dt() -> None:
    x = torch.tensor([[1.0, 0.0], [0.5, -0.5], [-0.2, 0.8]], dtype=torch.float64)
    u = torch.zeros(3, 1, dtype=torch.float64)
    dts = torch.tensor([0.02, 0.05, 0.1], dtype=torch.float64)

    for step_fn in (euler_step, heun_step, rk4_step):
        out_batched = step_fn(_harmonic_oscillator, x, u, dts)
        out_batched_col = step_fn(_harmonic_oscillator, x, u, dts.unsqueeze(-1))
        assert torch.allclose(out_batched, out_batched_col, atol=1e-12)
        for i in range(3):
            out_i = step_fn(_harmonic_oscillator, x[i : i + 1], u[i : i + 1], float(dts[i]))
            assert torch.allclose(out_batched[i : i + 1], out_i, atol=1e-12)


def test_unknown_integrator_raises() -> None:
    with pytest.raises(ValueError, match="Unknown integrator"):
        get_integrator("dopri99")
