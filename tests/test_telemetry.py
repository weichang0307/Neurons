"""Tests for Benchmark 3 (IrregularWalkerTelemetry) and ODE sub-stepping."""

from __future__ import annotations

import numpy as np
import torch

from neurons.benchmarks import IrregularWalkerTelemetry
from neurons.integrators import integrate_step, rk4_step
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_telemetry_metrics
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_integrate_step_substepping_accuracy() -> None:
    def decay(x: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        return -5.0 * x

    x0 = torch.tensor([[1.0]], dtype=torch.float64)
    u0 = torch.zeros(1, 1, dtype=torch.float64)
    dt = 0.5  # |h*lambda| = 2.5 -> coarse RK4 has noticeable error; sub-stepping is exact
    exact = torch.exp(torch.tensor([[-5.0 * dt]], dtype=torch.float64))

    coarse = integrate_step(rk4_step, decay, x0, u0, dt, max_sub_dt=None)
    fine = integrate_step(rk4_step, decay, x0, u0, dt, max_sub_dt=0.05)

    assert float((fine - exact).abs().item()) < 1e-5
    assert float((fine - exact).abs().item()) < 0.01 * float((coarse - exact).abs().item())


def test_irregular_telemetry_properties_and_reproducibility() -> None:
    b1 = IrregularWalkerTelemetry(num_steps=1000, seed=19)
    b2 = IrregularWalkerTelemetry(num_steps=1000, seed=19)

    assert len(b1) == 1000
    assert b1.input_dim == 6
    assert np.array_equal(b1.dts, b2.dts)
    assert np.array_equal(b1.u_obs, b2.u_obs)
    # Irregular stream must span short (<25ms) and long dropout (>=120ms) intervals
    assert np.any(b1.dts < 0.025)
    assert np.any(b1.dts >= 0.12)
    assert np.all(np.diff(b1.t) > 0.0)


def test_irregular_telemetry_variable_dt_beats_fixed_dt_smoke() -> None:
    def _run(ignore_dt: bool) -> dict:
        torch.manual_seed(42)
        np.random.seed(42)
        bench = IrregularWalkerTelemetry(num_steps=2500, noise_std=0.01, seed=42)
        fixed_dt = float(np.mean(bench.dts))
        cfg = NetworkConfig(
            input_dim=6,
            x1_dim=20,
            x2_dim=10,
            f1_hidden_dim=48,
            f2_hidden_dim=48,
            max_sub_dt=0.04,
            leak1=2.0,
            leak2=2.0,
            top_down_mode="pc_relax",
            top_down_strength=1.0,
            layer2_horizon=3,
            observe_then_evolve=True,
        )
        model = HierarchicalPCNet(cfg)
        learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=5, lr1=3e-3, lr2=3e-3))
        learner.reset(batch_size=1)

        n = len(bench)
        hist = {
            "t": np.empty(n, dtype=np.float64),
            "dt": np.empty(n, dtype=np.float64),
            "u_t": np.empty((n, 6), dtype=np.float32),
            "u_next": np.empty((n, 6), dtype=np.float32),
            "u_pred": np.empty((n, 6), dtype=np.float32),
            "e1": np.empty(n, dtype=np.float64),
            "e2": np.empty(n, dtype=np.float64),
            "x1": np.empty((n, cfg.x1_dim), dtype=np.float32),
            "x2": np.empty((n, cfg.x2_dim), dtype=np.float32),
            "regime": np.empty(n, dtype=np.int64),
        }
        for sample in bench:
            rec = learner.step(sample.u_t, sample.u_next, fixed_dt if ignore_dt else sample.dt)
            i = sample.step
            hist["t"][i] = sample.t
            hist["dt"][i] = sample.dt
            hist["u_t"][i] = sample.u_t.numpy()
            hist["u_next"][i] = sample.u_next.numpy()
            hist["u_pred"][i] = rec.u_pred[0].numpy()
            hist["e1"][i] = rec.e1
            hist["e2"][i] = rec.e2
            hist["x1"][i] = rec.x1[0].numpy()
            hist["x2"][i] = rec.x2[0].numpy()
            hist["regime"][i] = sample.regime if sample.regime is not None else 0
        learner.flush()
        return compute_telemetry_metrics(hist, layer2_horizon=3)

    m_ct = _run(ignore_dt=False)
    m_fixed = _run(ignore_dt=True)

    # True continuous-time variable-dt must beat persistence strongly AND beat ignoring dt on long gaps!
    assert m_ct["e1_skill_tail"] > 0.65
    assert m_ct["dt_buckets_online"]["long_ge_100ms"]["skill"] > 0.60
    assert (
        m_ct["dt_buckets_online"]["long_ge_100ms"]["e1_mse"]
        < m_fixed["dt_buckets_online"]["long_ge_100ms"]["e1_mse"]
    )
