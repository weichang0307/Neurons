"""Unit tests for Benchmark 8: Differentiable 2D Planar Quadrotor Drone with Hidden Wind."""

from __future__ import annotations

import torch

from neurons.benchmarks.drone import (
    DronePhysicsConfig,
    compute_drone_metrics,
    drone_position_obs,
    make_drone_eval_course,
    sample_drone_init,
    step_drone_rk4,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.drone_control import (
    DroneControlHead,
    DronePCNAgent,
    DronePCNConfig,
    MemorylessDroneAgent,
    SingleLayerODEDroneAgent,
)


def test_drone_hover_equilibrium_and_wind_lean() -> None:
    cfg = DronePhysicsConfig(dt=0.04, substeps=2)
    # 1. Exact hover thrust with zero wind keeps drone stationary at origin
    s = torch.zeros(1, 6)
    u_hov = torch.full((1, 2), cfg.hover_thrust)
    zero_w = torch.zeros(1, 2)
    for _ in range(50):
        s = step_drone_rk4(s, u_hov, zero_w, cfg)
    assert torch.allclose(s, torch.zeros(1, 6), atol=1e-5)

    # 2. Positive right thrust > left thrust produces positive CCW torque (theta > 0) and accelerates left (-x)
    s2 = torch.zeros(1, 6)
    u_tilt = torch.tensor([[cfg.hover_thrust - 0.5, cfg.hover_thrust + 0.5]])
    for _ in range(10):
        s2 = step_drone_rk4(s2, u_tilt, zero_w, cfg)
    assert float(s2[0, 4]) > 0.05  # tilted CCW
    assert float(s2[0, 0]) < -0.01  # accelerated toward -x


def test_drone_rk4_differentiable() -> None:
    cfg = DronePhysicsConfig()
    s = torch.zeros(4, 6)
    u = torch.full((4, 2), cfg.hover_thrust, requires_grad=True)
    w = torch.zeros(4, 2)
    s_nxt = step_drone_rk4(s, u, w, cfg)
    loss = (s_nxt[:, 1] - 1.0).pow(2).mean()
    loss.backward()
    assert u.grad is not None
    assert torch.isfinite(u.grad).all()
    assert (u.grad < 0).all()  # increasing thrust increases y -> decreases (y - 1)^2


def test_drone_agents_smoke_and_local_pcn_detachment() -> None:
    torch.manual_seed(0)
    phys = DronePhysicsConfig()
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=4,
            layer_dims=(12, 12, 12),
            hidden_dims=(24, 24, 24),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.2, 0.2, 0.2),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    head = DroneControlHead(in_dim=14, physics=phys, hidden_dim=24)
    ag = DronePCNAgent(pcn, head, phys, DronePCNConfig(horizon_k=6, warmup_windows=1))
    ode_ag = SingleLayerODEDroneAgent(phys, state_dim=16, hidden_dim=24, horizon_k=6, warmup_windows=1)
    mem_ag = MemorylessDroneAgent(phys, horizon_k=6, hidden_dim=24)

    gen = torch.Generator().manual_seed(1)
    s, tgt, wind = sample_drone_init(4, phys, mode="mixed", generator=gen)
    u0 = torch.full((4, 2), phys.hover_thrust)

    # Warmup window + motor window (frozen PCN check: weights must NOT change when train_pcn=False)
    st_p = pcn.init_state(4)
    st_p, s_p, u_p, stats1 = ag.train_window(st_p, s, tgt, wind, u0, train_pcn=True)
    assert stats1["e1"] >= 0.0
    w_before = [p.detach().clone() for p in pcn.parameters()]
    st_p, s_p, u_p, stats2 = ag.train_window(st_p, s_p, tgt, wind, u_p, train_pcn=False)
    assert stats2["ctrl_loss"] >= 0.0
    for wb, wa in zip(w_before, pcn.parameters()):
        assert torch.equal(wb, wa.detach())

    st_o = ode_ag.init_state(4)
    st_o, s_o, u_o, _ = ode_ag.train_window(st_o, s, tgt, wind, u0, train_ode=True)
    st_o, s_o, u_o, _ = ode_ag.train_window(st_o, s_o, tgt, wind, u_o, train_ode=False)
    mem_ag.train_window(s, tgt, wind, u0)

    # Eval rollout with GPS blackout + rotor fault
    tgts_np, winds_np = make_drone_eval_course(40, phys.dt, include_wind=True)
    tgts_t = torch.tensor(tgts_np)
    winds_t = torch.tensor(winds_np)
    ev = ag.rollout_eval(torch.zeros(1, 6), tgts_t, winds_t, blind_steps={10, 11, 12}, rotor_fault_from=25)
    m = compute_drone_metrics(ev["states"][:, 0], tgts_np, ev["thrusts"][:, 0], phys)
    assert "mean_dist_m" in m and m["mean_dist_m"] >= 0.0
    assert drone_position_obs(torch.zeros(2, 6), phys).shape == (2, 4)
