"""Tests for Benchmark 2 (PartiallyObservedLorenz) and hidden-state reconstruction."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks import PartiallyObservedLorenz
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_lorenz_metrics
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_lorenz_attractor_properties_and_reproducibility() -> None:
    b1 = PartiallyObservedLorenz(num_steps=1000, dt=0.02, seed=7)
    b2 = PartiallyObservedLorenz(num_steps=1000, dt=0.02, seed=7)

    assert len(b1) == 1000
    assert b1.input_dim == 1
    assert np.array_equal(b1.states, b2.states)
    assert np.array_equal(b1.u_obs, b2.u_obs)
    # Standardized states should have zero mean and unit std
    assert np.allclose(b1.states.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(b1.states.std(axis=0), 1.0, atol=1e-3)
    # Raw attractor stays bounded in standard Lorenz range
    assert np.all(np.abs(b1.states_raw[:, 0]) < 30.0)
    assert np.all((b1.states_raw[:, 2] > 0.0) & (b1.states_raw[:, 2] < 60.0))


def test_lorenz_online_hidden_state_reconstruction_smoke() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    bench = PartiallyObservedLorenz(num_steps=3000, dt=0.02, obs_dims=(0,), seed=42)
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=20,
        x2_dim=10,
        f1_hidden_dim=48,
        f2_hidden_dim=48,
        dt_scale1=5.0,
        dt_scale2=5.0,
        leak1=5.0,
        leak2=5.0,
        top_down_mode="none",
        integrator="rk4",
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=5, lr1=3e-3, lr2=3e-3))
    learner.reset(batch_size=1)

    n = len(bench)
    history = {
        "t": np.empty(n, dtype=np.float64),
        "u_t": np.empty((n, 1), dtype=np.float32),
        "u_next": np.empty((n, 1), dtype=np.float32),
        "u_pred": np.empty((n, 1), dtype=np.float32),
        "hidden": np.empty((n, 3), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, cfg.x1_dim), dtype=np.float32),
        "x2": np.empty((n, cfg.x2_dim), dtype=np.float32),
        "dx1_norm": np.empty(n, dtype=np.float64),
        "dx2_norm": np.empty(n, dtype=np.float64),
        "x1_norm": np.empty(n, dtype=np.float64),
        "x2_norm": np.empty(n, dtype=np.float64),
    }

    for sample in bench:
        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        i = sample.step
        history["t"][i] = sample.t
        history["u_t"][i] = sample.u_t.numpy()
        history["u_next"][i] = sample.u_next.numpy()
        history["u_pred"][i] = rec.u_pred[0].numpy()
        assert sample.hidden_state is not None
        history["hidden"][i] = sample.hidden_state.numpy()
        history["e1"][i] = rec.e1
        history["e2"][i] = rec.e2
        history["x1"][i] = rec.x1[0].numpy()
        history["x2"][i] = rec.x2[0].numpy()
        history["dx1_norm"][i] = rec.dx1_norm
        history["dx2_norm"][i] = rec.dx2_norm
        history["x1_norm"][i] = rec.x1_norm
        history["x2_norm"][i] = rec.x2_norm

    learner.flush()

    # Frozen-weight evaluation on unseen Lorenz trajectory
    eval_bench = PartiallyObservedLorenz(num_steps=1500, dt=0.02, obs_dims=(0,), seed=1042)
    ne = len(eval_bench)
    eval_hist = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, 1), dtype=np.float32),
        "u_next": np.empty((ne, 1), dtype=np.float32),
        "hidden": np.empty((ne, 3), dtype=np.float32),
        "e1": np.empty(ne, dtype=np.float64),
        "x1": np.empty((ne, cfg.x1_dim), dtype=np.float32),
        "x2": np.empty((ne, cfg.x2_dim), dtype=np.float32),
        "dx1_norm": np.empty(ne, dtype=np.float64),
        "dx2_norm": np.empty(ne, dtype=np.float64),
        "x1_norm": np.empty(ne, dtype=np.float64),
        "x2_norm": np.empty(ne, dtype=np.float64),
    }
    st = model.init_state(batch_size=1)
    with torch.no_grad():
        for sample in eval_bench:
            i = sample.step
            st, out = model.step(st, sample.u_t.unsqueeze(0), sample.dt)
            eval_hist["t"][i] = sample.t
            eval_hist["u_t"][i] = sample.u_t.numpy()
            eval_hist["u_next"][i] = sample.u_next.numpy()
            assert sample.hidden_state is not None
            eval_hist["hidden"][i] = sample.hidden_state.numpy()
            eval_hist["e1"][i] = float(((out.u_pred[0] - sample.u_next) ** 2).mean().item())
            eval_hist["x1"][i] = st.x1[0].numpy()
            eval_hist["x2"][i] = st.x2[0].numpy()
            eval_hist["dx1_norm"][i] = float(out.dx1_dt.norm(dim=-1).mean().item())
            eval_hist["dx2_norm"][i] = float(out.dx2_dt.norm(dim=-1).mean().item())
            eval_hist["x1_norm"][i] = float(st.x1.norm(dim=-1).mean().item())
            eval_hist["x2_norm"][i] = float(st.x2.norm(dim=-1).mean().item())

    metrics = compute_lorenz_metrics(history, dt=bench.dt, eval_history=eval_hist)
    assert metrics["e1_skill_tail"] > 0.35
    # Latent x1 must reconstruct hidden y far better than raw x alone
    assert metrics["r2_x1_lin"]["y"] > metrics["r2_u_lin"]["y"] + 0.15
    assert metrics["r2_x1_lin"]["y"] > 0.95
    # Latent x1 & x2 must reconstruct hidden z far better than [x, x^2] alone
    assert metrics["r2_x1_quad"]["z"] > metrics["r2_u_quad"]["z"] + 0.30
    assert metrics["r2_x2_quad"]["z"] > metrics["r2_u_quad"]["z"] + 0.30
