"""Tests for Benchmark 4 (OccludedBouncingBalls) and occlusion masking."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks import OccludedBouncingBalls
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_bouncing_ball_metrics
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_bouncing_balls_elastic_physics_and_occluder_masking() -> None:
    b = OccludedBouncingBalls(num_steps=1000, dt=0.05, occluder_x=(-0.35, 0.35), seed=42)
    assert len(b) == 1000
    assert b.input_dim == 2
    # Position stays strictly within box [-1, 1]^2
    assert np.all(np.abs(b.positions) <= 1.0 + 1e-6)
    # Kinetic energy / speed is conserved across elastic wall bounces
    speeds = np.linalg.norm(b.velocities, axis=1)
    assert np.allclose(speeds, speeds[0], atol=1e-5)
    # Must have both visible and occluded frames, with u_obs zeroed strictly when occluded
    assert np.any(b.visible) and np.any(~b.visible)
    assert np.all(b.u_obs[~b.visible] == 0.0)


def test_occlusion_masking_skips_l1_assimilation_and_supervision() -> None:
    torch.manual_seed(0)
    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=8,
        x2_dim=4,
        f1_hidden_dim=16,
        f2_hidden_dim=16,
        observe_then_evolve=True,
        top_down_mode="pc_relax",
    )
    model = HierarchicalPCNet(cfg)
    l1_init = [p.detach().clone() for p in model.layer1_parameters()]

    learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=3, lr1=1e-2, lr2=1e-2))
    learner.reset(1)
    # Run 3 completely occluded steps (observed=False, target_observed=False)
    for _ in range(3):
        learner.step(
            torch.randn(1, 2),
            torch.randn(1, 2),
            dt=0.05,
            observed=False,
            target_observed=False,
            train_layer2=True,
        )

    # Layer 1 parameters must remain untouched when target_observed=False for the whole window
    assert all(torch.equal(p, p0) for p, p0 in zip(model.layer1_parameters(), l1_init))


def test_bouncing_balls_online_coasting_beats_freeze_smoke() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    tr_bench = OccludedBouncingBalls(num_steps=3500, dt=0.05, occluder_x=(-0.35, 0.35), seed=42)
    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=20,
        x2_dim=10,
        f1_hidden_dim=48,
        f2_hidden_dim=48,
        leak1=0.5,
        leak2=0.25,
        top_down_mode="pc_relax",
        top_down_strength=1.0,
        layer2_horizon=5,
        observe_then_evolve=True,
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=5, lr1=3e-3, lr2=3e-3))
    learner.reset(1)
    for s in tr_bench:
        learner.step(s.u_t, s.u_next, s.dt, observed=s.observed, target_observed=s.next_observed)
    learner.flush()

    ev_bench = OccludedBouncingBalls(num_steps=1200, dt=0.05, occluder_x=(-0.35, 0.35), seed=1042)
    ne = len(ev_bench)
    ev_hist = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, 2), dtype=np.float32),
        "true_u_next": np.empty((ne, 2), dtype=np.float32),
        "u_pred": np.empty((ne, 2), dtype=np.float32),
        "hidden": np.empty((ne, 4), dtype=np.float32),
        "observed": np.empty(ne, dtype=bool),
        "next_observed": np.empty(ne, dtype=bool),
        "x1": np.empty((ne, cfg.x1_dim), dtype=np.float32),
        "x2": np.empty((ne, cfg.x2_dim), dtype=np.float32),
    }
    st = model.init_state(1)
    with torch.no_grad():
        for s in ev_bench:
            i = s.step
            st, out = model.step(st, s.u_t.unsqueeze(0), s.dt, observed=s.observed)
            ev_hist["t"][i] = s.t
            ev_hist["u_t"][i] = s.u_t.numpy()
            assert s.true_u_next is not None and s.hidden_state is not None
            ev_hist["true_u_next"][i] = s.true_u_next.numpy()
            ev_hist["u_pred"][i] = out.u_pred[0].numpy()
            ev_hist["hidden"][i] = s.hidden_state.numpy()
            ev_hist["observed"][i] = s.observed
            ev_hist["next_observed"][i] = s.next_observed
            ev_hist["x1"][i] = st.x1[0].numpy()
            ev_hist["x2"][i] = st.x2[0].numpy()

    m = compute_bouncing_ball_metrics(ev_hist, occluder_x=(-0.35, 0.35))
    # Must beat freeze-at-entry across total blind spots AND hold hidden velocity in x2
    assert m["occluded_skill"] > 0.50
    assert m["reemergence_skill"] > 0.50
    assert m["x2_occ_memory_r2"]["vx"] > 0.70
