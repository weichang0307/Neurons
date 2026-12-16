"""Unit tests for continuous-time GatedVectorField (liquid cell) inside DeepHierarchicalPCNet."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.dynamics import GatedVectorField, MLPVectorField


def test_gated_vector_field_lossless_memory_and_damping() -> None:
    """Gate regimes smoothly span lossless hold (dx/dt ~ 0) to fast bounded damping."""
    vf = GatedVectorField(state_dim=6, input_dim=4, hidden_dim=16, num_layers=1, leak=2.0)
    x = torch.tensor([[1.0, -2.0, 0.5, -0.5, 3.0, -1.0]])
    u = torch.randn(1, 4)

    # Lock memory: very negative g_in & g_leak -> dx/dt ~= 0 (lossless hold!)
    with torch.no_grad():
        vf.head.weight.zero_()
        vf.head.bias[:12].fill_(-20.0)
        vf.head.bias[12:].fill_(5.0)
    dx_locked = vf(x, u)
    assert float(dx_locked.abs().max().item()) < 1e-6

    # Pure adaptive damping: g_in = -20, g_leak = +20 -> dx/dt ~= -leak * x
    with torch.no_grad():
        vf.head.bias[:6].fill_(-20.0)
        vf.head.bias[6:12].fill_(20.0)
    dx_damp = vf(x, u)
    assert torch.allclose(dx_damp, -2.0 * x, atol=1e-5)


def test_gated_3layer_pcn_midpoint_step_and_local_grad() -> None:
    """DeepHierarchicalPCNet(vf_type='gated', integrator='midpoint') runs cleanly & isolates layers."""
    torch.manual_seed(0)
    cfg = DeepNetworkConfig(
        input_dim=4,
        layer_dims=(12, 12, 12),
        hidden_dims=(24, 24, 24),
        num_layers=1,
        integrator="midpoint",
        max_sub_dt=None,
        dt_scales=(1.0, 1.0, 1.0),
        leaks=(2.0, 2.0, 2.0),
        horizons=(1, 1, 1),
        top_down_mode="pred",
        top_down_strengths=(1.0, 1.0),
        observe_then_evolve=True,
        vf_type="gated",
    )
    model = DeepHierarchicalPCNet(cfg)
    st = model.init_state(batch_size=4)
    u = torch.randn(4, 4)
    st, out = model.step(st, u, dt=0.05, observed=True)
    assert out.preds[0].shape == (4, 4)
    assert torch.isfinite(out.preds[0]).all()

    # Check strict interlayer gradient isolation: e1 must NEVER backprop into L2 or L3!
    loss0 = F.mse_loss(out.preds[0], torch.randn(4, 4))
    loss0.backward()
    assert any(p.grad is not None for p in model.layer_parameters(0))
    assert all(p.grad is None for p in model.layer_parameters(1))
    assert all(p.grad is None for p in model.layer_parameters(2))


def test_asymmetric_gated_mlp_pcn() -> None:
    """Per-layer vf_type & num_layers allow fast gated L1 with slow fixed-leak MLP L2/L3."""
    cfg = DeepNetworkConfig(
        input_dim=4,
        layer_dims=(12, 12, 12),
        hidden_dims=(24, 20, 20),
        num_layers=(1, 2, 2),
        integrator="midpoint",
        max_sub_dt=None,
        dt_scales=(1.0, 0.5, 0.25),
        leaks=(2.0, 0.1, 0.1),
        horizons=(1, 1, 1),
        top_down_mode="pred",
        top_down_strengths=(1.0, 1.0),
        observe_then_evolve=True,
        vf_type=("gated", "mlp", "mlp"),
    )
    model = DeepHierarchicalPCNet(cfg)
    assert isinstance(model.layers[0].vector_field, GatedVectorField)
    assert isinstance(model.layers[1].vector_field, MLPVectorField)
    assert isinstance(model.layers[2].vector_field, MLPVectorField)
    st = model.init_state(batch_size=3)
    st, out = model.step(st, torch.randn(3, 4), dt=0.05, observed=True)
    assert all(torch.isfinite(p).all() for p in out.preds)
