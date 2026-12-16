"""Unit tests for Benchmark 6: Occluded 1v1 Pong environment and causal PongPCNAgent."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks.pong import OccludedPongEnv, PongPaddleAI, compute_pong_metrics
from neurons.control import LinearActionX3, PongPCNAgent, PongPCNConfig
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig


def test_pong_env_wall_bounce_curtain_and_scoring() -> None:
    env = OccludedPongEnv(num_steps=300, dt=0.05, occluder_x=(-0.45, 0.45), seed=7)
    sample = env.reset()
    saw_occluded = False
    saw_visible = False
    saw_score = False

    while sample is not None:
        if sample.observed:
            saw_visible = True
            assert torch.allclose(sample.ball_obs, sample.ball_true)
        else:
            saw_occluded = True
            assert torch.all(sample.ball_obs == 0.0)
        # Hold right paddle stationary at y=0 so points are eventually scored
        sample, info = env.step(0.0)
        assert abs(float(info.pcn_y_next.item())) <= env.y_limit + 1e-5
        assert abs(float(info.opp_y_next.item())) <= env.y_limit + 1e-5
        if info.scored_by is not None:
            saw_score = True

    assert saw_visible and saw_occluded
    assert saw_score
    assert env.pcn_score + env.opp_score > 0


def test_pong_paddle_hit_and_spin_deflection() -> None:
    env = OccludedPongEnv(num_steps=20, dt=0.05, occluder_x=(10.0, 10.0), seed=1)
    env.reset()
    # Force ball right next to right paddle, hitting top edge (+offset)
    env.pcn_y = 0.0
    env.ball_pos = np.array([env.paddle_x - env.ball_radius - 0.02, 0.14], dtype=np.float64)
    env.ball_vel = np.array([1.2, 0.0], dtype=np.float64)
    _, info = env.step(0.0)
    assert info.pcn_hit is True
    assert float(info.ball_vel_next[0, 0].item()) < -1.2  # reflected + boosted
    assert float(info.ball_vel_next[0, 1].item()) > 0.5   # upward spin from top-edge hit


def test_pong_pcn_agent_causal_train_and_eval() -> None:
    torch.manual_seed(42)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=(12, 12, 12),
            hidden_dims=(24, 24, 24),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.0, 0.0, 0.0),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    motor = LinearActionX3(x3_dim=12, action_dim=1)
    agent = PongPCNAgent(
        pcn,
        motor,
        PongPCNConfig(motor_truncation_k=5, pcn_lrs=(2e-3, 2e-3, 2e-3), lr_motor=2e-3),
    )

    env = OccludedPongEnv(num_steps=120, dt=0.05, occluder_x=(-0.45, 0.45), seed=9)
    sample = env.reset()
    agent.reset(init_y=float(sample.pcn_y.item()))

    while sample is not None:
        act = agent.act(sample, train=True)
        assert act.shape == (1, 1)
        assert torch.isfinite(act).all()
        sample, info = env.step(act)
        rec = agent.observe(info, train=True)
        assert all(np.isfinite(e) for e in rec.pcn_errors)
    agent.flush()
    assert agent.pcn_updates > 0 and agent.motor_updates > 0

    # Frozen evaluation rollout + metrics
    ev_env = OccludedPongEnv(num_steps=150, dt=0.05, occluder_x=(-0.45, 0.45), seed=10)
    ev_s = ev_env.reset()
    agent.reset(init_y=float(ev_s.pcn_y.item()))
    hist = {
        "pcn_hit": np.zeros(150, dtype=bool),
        "opp_hit": np.zeros(150, dtype=bool),
        "scored_pcn": np.zeros(150, dtype=bool),
        "scored_opp": np.zeros(150, dtype=bool),
        "rally_len": np.zeros(150, dtype=np.int32),
        "ball_next": np.zeros((150, 2), dtype=np.float32),
        "pcn_y": np.zeros(150, dtype=np.float32),
        "next_observed": np.zeros(150, dtype=bool),
        "action": np.zeros(150, dtype=np.float32),
    }
    while ev_s is not None:
        i = ev_s.step
        act = agent.act(ev_s, train=False)
        ev_s, info = ev_env.step(act)
        agent.observe(info, train=False)
        hist["pcn_hit"][i] = info.pcn_hit
        hist["opp_hit"][i] = info.opp_hit
        hist["scored_pcn"][i] = info.scored_by == "pcn"
        hist["scored_opp"][i] = info.scored_by == "opp"
        hist["rally_len"][i] = info.rally_len
        hist["ball_next"][i] = info.ball_next_true[0].numpy()
        hist["pcn_y"][i] = float(info.pcn_y_next.item())
        hist["next_observed"][i] = info.next_observed
        hist["action"][i] = float(info.action.item())

    m = compute_pong_metrics(hist)
    assert 0.0 <= m["pcn_return_rate"] <= 1.0
    assert 0.0 <= m["point_win_rate"] <= 1.0

    # Smoke check PongPaddleAI coast mode
    ai = PongPaddleAI(mode="coast", max_speed=1.6)
    ai.reset()
    a1 = ai.act(torch.tensor([[0.5, 0.2]]), torch.tensor([[0.5, 0.2]]), torch.tensor([[0.0]]), 0.05, True)
    a2 = ai.act(torch.zeros(1, 2), torch.tensor([[0.3, 0.25]]), torch.tensor([[0.05]]), 0.05, False)
    assert torch.isfinite(a1).all() and torch.isfinite(a2).all()
