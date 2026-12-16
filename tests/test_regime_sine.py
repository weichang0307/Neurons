"""Tests for Benchmark 1 (RegimeSwitchingSine) and end-to-end online training."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks import RegimeSwitchingSine
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_regime_sine_metrics
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_regime_sine_continuity_and_reproducibility() -> None:
    b1 = RegimeSwitchingSine(dt=0.05, steps_per_regime=300, num_regimes_total=6, seed=123)
    b2 = RegimeSwitchingSine(dt=0.05, steps_per_regime=300, num_regimes_total=6, seed=123)

    assert len(b1) == 1800
    assert np.array_equal(b1.u_obs, b2.u_obs)
    assert np.array_equal(b1.regimes_per_step, b2.regimes_per_step)

    # Phase increments are strictly positive and bounded by max freq.
    dphase = np.diff(b1.phase)
    assert np.all(dphase > 0.0)
    assert np.max(np.abs(np.diff(b1.u_clean))) < 1.0


def test_end_to_end_online_training_beats_persistence() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    bench = RegimeSwitchingSine(dt=0.05, steps_per_regime=300, num_regimes_total=8, seed=42)
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=16,
        x2_dim=8,
        f1_hidden_dim=48,
        f2_hidden_dim=48,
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
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, cfg.x1_dim), dtype=np.float32),
        "x2": np.empty((n, cfg.x2_dim), dtype=np.float32),
        "dx1_norm": np.empty(n, dtype=np.float64),
        "dx2_norm": np.empty(n, dtype=np.float64),
        "x1_norm": np.empty(n, dtype=np.float64),
        "x2_norm": np.empty(n, dtype=np.float64),
        "regime": np.empty(n, dtype=np.int64),
    }

    for sample in bench:
        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        i = sample.step
        history["t"][i] = sample.t
        history["u_t"][i] = sample.u_t.numpy()
        history["u_next"][i] = sample.u_next.numpy()
        history["u_pred"][i] = rec.u_pred[0].numpy()
        history["e1"][i] = rec.e1
        history["e2"][i] = rec.e2
        history["x1"][i] = rec.x1[0].numpy()
        history["x2"][i] = rec.x2[0].numpy()
        history["dx1_norm"][i] = rec.dx1_norm
        history["dx2_norm"][i] = rec.dx2_norm
        history["x1_norm"][i] = rec.x1_norm
        history["x2_norm"][i] = rec.x2_norm
        history["regime"][i] = sample.regime if sample.regime is not None else -1

    learner.flush()

    assert np.all(np.isfinite(history["e1"]))
    assert np.all(np.isfinite(history["e2"]))
    assert np.all(np.isfinite(history["x1"]))
    assert np.all(np.isfinite(history["x2"]))

    metrics = compute_regime_sine_metrics(history, dt=bench.dt)
    # Online predictor must beat naive persistence u(t) -> u(t+dt) by a clear margin.
    assert metrics["e1_skill_tail"] > 0.5, f"Expected e1_skill_tail > 0.5, got {metrics['e1_skill_tail']}"
    # Layer 2 must also beat naive persistence on x1.
    assert metrics["e2_skill_tail"] > 0.2, f"Expected e2_skill_tail > 0.2, got {metrics['e2_skill_tail']}"
