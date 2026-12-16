"""Unit tests for Benchmark 7: Differentiable Cart-Pole Swing-Up & Balance."""

from __future__ import annotations

import math

import numpy as np
import torch

from neurons.benchmarks.cartpole import (
    CartPolePhysicsConfig,
    cartpole_position_obs,
    compute_cartpole_metrics,
    sample_cartpole_init,
    step_cartpole_rk4,
)
from neurons.control import (
    CartPoleControlHead,
    CartPolePCNAgent,
    CartPolePCNConfig,
    MemorylessCartPoleAgent,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig


def test_cartpole_physics_equilibria_and_energy_conservation() -> None:
    # Frictionless conservation check
    cfg = CartPolePhysicsConfig(cart_friction=0.0, pole_friction=0.0, dt=0.02, substeps=6)

    def _energy(s: torch.Tensor) -> float:
        x_dot = float(s[0, 1])
        theta = float(s[0, 2])
        th_dot = float(s[0, 3])
        M, m, L, g = cfg.cart_mass, cfg.pole_mass, cfg.pole_half_length, cfg.gravity
        # Kinetic + potential energy of uniform rod (I_cm = 1/3 m L^2)
        vx_p = x_dot + L * th_dot * math.cos(theta)
        vy_p = -L * th_dot * math.sin(theta)
        ke_cart = 0.5 * M * (x_dot**2)
        ke_pole_trans = 0.5 * m * (vx_p**2 + vy_p**2)
        ke_pole_rot = 0.5 * ((1.0 / 3.0) * m * (L**2)) * (th_dot**2)
        pe = m * g * L * math.cos(theta)
        return ke_cart + ke_pole_trans + ke_pole_rot + pe

    s = torch.tensor([[0.0, 0.0, 1.2, 0.0]], dtype=torch.float32)
    e0 = _energy(s)
    zero_u = torch.zeros(1, 1)
    for _ in range(100):
        s = step_cartpole_rk4(s, zero_u, cfg)
    e1 = _energy(s)
    assert abs(e1 - e0) < 1e-3, f"Energy drifted: e0={e0:.5f}, e1={e1:.5f}"

    # Stable bottom equilibrium stays at theta = pi
    s_bot = sample_cartpole_init(1, mode="bottom_exact")
    for _ in range(20):
        s_bot = step_cartpole_rk4(s_bot, zero_u, cfg)
    assert abs(float(torch.cos(s_bot[0, 2])) + 1.0) < 1e-5

    # Unstable top with tiny tilt falls
    s_top = torch.tensor([[0.0, 0.0, 0.05, 0.0]], dtype=torch.float32)
    for _ in range(70):
        s_top = step_cartpole_rk4(s_top, zero_u, cfg)
    assert float(torch.cos(s_top[0, 2])) < 0.0


def test_cartpole_rk4_differentiability() -> None:
    cfg = CartPolePhysicsConfig()
    s = sample_cartpole_init(4, mode="bottom")
    u = torch.zeros(4, 1, requires_grad=True)
    for _ in range(10):
        s = step_cartpole_rk4(s, u, cfg)
    loss = (1.0 - torch.cos(s[:, 2])).mean()
    loss.backward()
    assert u.grad is not None
    assert torch.isfinite(u.grad).all()
    assert float(u.grad.abs().max()) > 0.0


def test_cartpole_pcn_agent_and_memoryless_smoke() -> None:
    torch.manual_seed(7)
    phys = CartPolePhysicsConfig(dt=0.03, substeps=4)
    for hidden_dim in (None, 16):
        pcn = DeepHierarchicalPCNet(
            DeepNetworkConfig(
                input_dim=4,
                layer_dims=(12, 12, 12),
                hidden_dims=(24, 24, 24),
                leaks=(0.0, 0.0, 0.0),
                horizons=(1, 1, 1),
                max_sub_dt=None,
                top_down_mode="pred",
                top_down_strengths=(1.0, 1.0),
                observe_then_evolve=True,
            )
        )
        head = CartPoleControlHead(in_dim=12, max_force=phys.max_force, hidden_dim=hidden_dim)
        agent = CartPolePCNAgent(
            pcn,
            head,
            phys,
            CartPolePCNConfig(horizon_k=12, warmup_windows=0),
        )
        st_pcn = pcn.init_state(batch_size=4)
        st_env = sample_cartpole_init(4, mode="mixed")
        u_prev = torch.zeros(4, 1)
        st_pcn, st_env, u_prev, stats = agent.train_window(st_pcn, st_env, u_prev)
        assert all(np.isfinite(v) for v in stats.values())
        assert not st_env.requires_grad

        ev = agent.rollout_eval(sample_cartpole_init(2, mode="bottom_exact"), num_steps=40, kicks={20: 2.0})
        m = compute_cartpole_metrics(ev["states"][:, 0, :], ev["forces"][:, 0], dt=phys.dt)
        assert -1.0 <= m["mean_cos_theta"] <= 1.0
        assert cartpole_position_obs(st_env, phys).shape == (4, 3)

    # Memoryless baseline smoke
    base = MemorylessCartPoleAgent(phys, horizon_k=12, hidden_dim=16)
    st_env = sample_cartpole_init(4, mode="mixed")
    st_env, u_prev, bstats = base.train_window(st_env, torch.zeros(4, 1))
    assert np.isfinite(bstats["ctrl_loss"])
    ev_b = base.rollout_eval(sample_cartpole_init(1, mode="bottom_exact"), num_steps=30)
    assert ev_b["states"].shape == (30, 1, 4)
