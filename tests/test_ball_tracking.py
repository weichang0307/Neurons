"""Tests for Benchmark 5: Occluded Ball Tracking with continuous (vx, vy) actions."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks.ball_tracking import (
    BallTrackingEnv,
    compute_ball_tracking_metrics,
    step_tracker,
)
from neurons.control import (
    HierarchicalMotorConfig,
    HierarchicalMotorTrackingAgent,
    MotorLayerX4,
    OnlineTrackingAgent,
    OnlineTrackingConfig,
    ReactiveTrackerBaseline,
    TrackingPolicyHead,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_step_tracker_clamps_bounds_and_propagates_grad() -> None:
    pos = torch.tensor([[0.9, -0.9]], dtype=torch.float32)
    action = torch.tensor([[3.0, -3.0]], dtype=torch.float32, requires_grad=True)
    nxt = step_tracker(pos, action, dt=0.05, box_limit=1.0, max_speed=1.6)
    assert torch.all(nxt <= 1.0) and torch.all(nxt >= -1.0)
    # Action inside box and inside speed limit has exact dt gradient
    action_in = torch.tensor([[0.5, -0.5]], dtype=torch.float32, requires_grad=True)
    nxt_in = step_tracker(torch.zeros(1, 2), action_in, dt=0.05, box_limit=1.0, max_speed=1.6)
    nxt_in.sum().backward()
    assert action_in.grad is not None
    assert torch.allclose(action_in.grad, torch.full((1, 2), 0.05))


def test_default_config_is_pred_with_no_leak() -> None:
    cfg = NetworkConfig()
    assert cfg.top_down_mode == "pred"
    assert cfg.leak1 == 0.0
    assert cfg.leak2 == 0.0


def test_policy_gradients_strictly_isolated_from_pcn() -> None:
    torch.manual_seed(7)
    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=16,
        x2_dim=16,
        f1_hidden_dim=32,
        f2_hidden_dim=32,
        observe_then_evolve=True,
        layer2_horizon=3,
        layer2_coast_on_occlude=True,
    )
    model = HierarchicalPCNet(cfg)
    policy = TrackingPolicyHead(latent_dim=16, hidden_dim=32, max_speed=1.6)
    agent = OnlineTrackingAgent(
        model,
        policy,
        OnlineTrackingConfig(truncation_k=5, lr_pcn1=3e-3, lr_pcn2=3e-3, lr_policy=3e-3),
    )
    agent.reset()

    # Check policy backward does not populate gradients on PCN parameters
    pcn_state = model.init_state(1)
    pcn_state, out = model.step(pcn_state, torch.randn(1, 2), dt=0.05, observed=True)
    p = torch.zeros(1, 2)
    act = policy(pcn_state.x1.detach(), p, out.u_pred.detach())
    p_next = step_tracker(p, act, dt=0.05)
    loss = ((p_next - torch.ones(1, 2)) ** 2).mean()
    model.zero_grad(set_to_none=True)
    policy.zero_grad(set_to_none=True)
    loss.backward()
    assert all(param.grad is None for param in model.parameters())
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in policy.parameters())


def test_online_tracking_agent_learns_to_track_and_beats_stop_baseline() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=24,
        x2_dim=24,
        f1_hidden_dim=64,
        f2_hidden_dim=64,
        leak1=0.0,
        leak2=0.0,
        top_down_mode="pred",
        top_down_strength=1.0,
        observe_then_evolve=True,
        layer2_horizon=5,
        layer2_coast_on_occlude=True,
    )
    model = HierarchicalPCNet(cfg)
    policy = TrackingPolicyHead(latent_dim=24, hidden_dim=64, max_speed=1.6)
    agent = OnlineTrackingAgent(
        model,
        policy,
        OnlineTrackingConfig(truncation_k=5, lr_pcn1=3e-3, lr_pcn2=3e-3, lr_policy=3e-3),
    )

    tr_env = BallTrackingEnv(num_steps=5000, dt=0.05, occluder_x=(-0.35, 0.35), seed=42)
    sample, p0 = tr_env.reset()
    agent.reset(init_pos=p0)
    while sample is not None:
        rec = agent.step(
            sample.u_t,
            sample.u_next,
            dt=sample.dt,
            observed=sample.observed,
            next_observed=sample.next_observed,
            train=True,
        )
        sample, _ = tr_env.step(rec.action)
    agent.flush()

    # Frozen evaluation on unseen ball trajectory
    ev_env = BallTrackingEnv(num_steps=800, dt=0.05, occluder_x=(-0.35, 0.35), seed=1042)
    base_env = BallTrackingEnv(num_steps=800, dt=0.05, occluder_x=(-0.35, 0.35), seed=1042)
    baseline = ReactiveTrackerBaseline(mode="stop", max_speed=1.6)

    ev_sample, ev_p0 = ev_env.reset()
    base_sample, _ = base_env.reset()
    agent.reset(init_pos=ev_p0)
    baseline.reset()

    n = ev_env.num_steps
    ev_hist = {
        "ball_next": np.empty((n, 2), dtype=np.float32),
        "tracker_next": np.empty((n, 2), dtype=np.float32),
        "action": np.empty((n, 2), dtype=np.float32),
        "observed": np.empty(n, dtype=bool),
        "next_observed": np.empty(n, dtype=bool),
    }
    base_hist = {k: v.copy() for k, v in ev_hist.items()}

    while ev_sample is not None and base_sample is not None:
        i = ev_sample.step
        rec = agent.step(
            ev_sample.u_t,
            ev_sample.u_next,
            dt=ev_sample.dt,
            observed=ev_sample.observed,
            next_observed=ev_sample.next_observed,
            train=False,
        )
        ev_sample, info = ev_env.step(rec.action)
        ev_hist["ball_next"][i] = info.ball_next_true[0].numpy()
        ev_hist["tracker_next"][i] = info.tracker_next[0].numpy()
        ev_hist["action"][i] = info.action[0].numpy()
        ev_hist["observed"][i] = info.observed
        ev_hist["next_observed"][i] = info.next_observed

        b_act = baseline.act(base_sample.u_t, base_env.tracker_pos, dt=base_sample.dt, observed=base_sample.observed)
        base_sample, b_info = base_env.step(b_act)
        base_hist["ball_next"][i] = b_info.ball_next_true[0].numpy()
        base_hist["tracker_next"][i] = b_info.tracker_next[0].numpy()
        base_hist["action"][i] = b_info.action[0].numpy()
        base_hist["observed"][i] = b_info.observed
        base_hist["next_observed"][i] = b_info.next_observed

    m_pcn = compute_ball_tracking_metrics(ev_hist, occluder_x=(-0.35, 0.35), burn_in=80)
    m_base = compute_ball_tracking_metrics(base_hist, occluder_x=(-0.35, 0.35), burn_in=80)

    assert np.isfinite(m_pcn["overall_mean_dist"])
    assert m_pcn["occluded_tracking_skill"] > 0.45
    assert m_pcn["occluded_mean_dist"] < m_base["occluded_mean_dist"] * 0.75


def test_motor_x4_linear_head_and_gradient_isolation() -> None:
    torch.manual_seed(3)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=4,
            layer_dims=(16, 16, 16),
            hidden_dims=(32, 32, 32),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.0, 0.0, 0.0),
            horizons=(1, 2, 3),
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    motor = MotorLayerX4(x3_dim=16, x4_dim=16, hidden_dim=32, action_dim=2, leak=0.0)
    assert isinstance(motor.action_head, torch.nn.Linear)

    agent = HierarchicalMotorTrackingAgent(
        pcn,
        motor,
        HierarchicalMotorConfig(pcn_truncation_k=5, motor_truncation_k=5),
    )
    agent.reset()

    # Check motor BPTT loss strictly isolates sensory PCN parameters
    pcn_st = pcn.init_state(1)
    pcn_st, _ = pcn.step(pcn_st, torch.randn(1, 4), dt=0.05)
    x4 = motor.init_state(1)
    p = torch.zeros(1, 2)
    x4_next, raw_act = motor.step(x4, pcn_st.states[-1].detach(), dt=0.05)
    assert torch.allclose(raw_act, motor.action_head(x4_next))
    p_next = step_tracker(p, raw_act, dt=0.05, max_speed=1.6)
    loss = ((p_next - torch.ones(1, 2)) ** 2).mean()
    pcn.zero_grad(set_to_none=True)
    motor.zero_grad(set_to_none=True)
    loss.backward()
    assert all(param.grad is None for param in pcn.parameters())
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in motor.parameters())

    # Smoke run a few steps with occlusion toggling
    for step_idx in range(12):
        obs = step_idx % 4 != 2
        nxt_obs = (step_idx + 1) % 4 != 2
        rec = agent.step(
            torch.randn(2),
            torch.randn(2),
            dt=0.05,
            observed=obs,
            next_observed=nxt_obs,
            train=True,
        )
        assert len(rec.states) == 4
        assert rec.action.shape == (1, 2)
    agent.flush()
    assert agent.pcn_updates >= 2
    assert agent.motor_updates >= 2


def test_gravity_bouncing_ball_conserves_energy_and_curves_downward() -> None:
    env = BallTrackingEnv(num_steps=400, dt=0.05, gravity=1.2, occluder_x=(-0.45, 0.45), seed=42)
    pos = env.ball_bench.positions
    vel = env.ball_bench.velocities
    # Total mechanical energy E = 0.5*(vx^2 + vy^2) + g*y should stay nearly constant
    energy = 0.5 * (vel[:, 0] ** 2 + vel[:, 1] ** 2) + 1.2 * pos[:, 1]
    assert np.max(np.abs(energy - energy[0])) < 0.05
    # Verify downward acceleration during airborne frames (away from floor/ceiling)
    airborne = (pos[:-1, 1] > -0.8) & (pos[:-1, 1] < 0.8) & (pos[1:, 1] > -0.8) & (pos[1:, 1] < 0.8)
    dvy = (vel[1:, 1] - vel[:-1, 1])[airborne] / env.dt
    assert np.allclose(dvy, -1.2, atol=1e-2)
