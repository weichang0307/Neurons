"""Tests for HierarchicalPCNet shapes, strict gradient isolation, and causality."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from neurons.model import VALID_TOP_DOWN_MODES, HierarchicalPCNet, NetworkConfig


def test_model_shapes_and_batched_forward() -> None:
    cfg = NetworkConfig(input_dim=3, x1_dim=12, x2_dim=6, f1_hidden_dim=32, f2_hidden_dim=24)
    model = HierarchicalPCNet(cfg)
    state = model.init_state(batch_size=4)
    u_t = torch.randn(4, 3)

    next_state, out = model.step(state, u_t, dt=0.05)

    assert next_state.x1.shape == (4, 12)
    assert next_state.x2.shape == (4, 6)
    assert next_state.prev_x1.shape == (4, 12)
    assert out.u_pred.shape == (4, 3)
    assert out.x1_pred.shape == (4, 12)
    assert out.x1_target.shape == (4, 12)
    assert out.dx1_dt.shape == (4, 12)
    assert out.dx2_dt.shape == (4, 6)


@pytest.mark.parametrize("top_down_mode", VALID_TOP_DOWN_MODES)
def test_strict_cross_layer_gradient_isolation(top_down_mode: str) -> None:
    torch.manual_seed(0)
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=8,
        x2_dim=4,
        f1_hidden_dim=16,
        f2_hidden_dim=16,
        top_down_mode=top_down_mode,
        top_down_strength=0.5,
    )
    model = HierarchicalPCNet(cfg)
    state = model.init_state(batch_size=2)
    state.x2 = torch.randn_like(state.x2)

    # Unroll 3 steps so x1 <-> x2 exchange signals in both directions across multiple steps.
    e1_terms = []
    e2_terms = []
    for _ in range(3):
        u_t = torch.randn(2, 1)
        u_next = torch.randn(2, 1)
        state, out = model.step(state, u_t, dt=0.05)
        e1_terms.append(F.mse_loss(out.u_pred, u_next))
        e2_terms.append(F.mse_loss(out.x1_pred, out.x1_target))

    # Backward e1 only -> must touch layer1 only, zero grads on layer2.
    model.zero_grad(set_to_none=True)
    torch.stack(e1_terms).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.layer1_parameters())
    assert all(p.grad is None for p in model.layer2_parameters())

    # Backward e2 only -> must touch layer2 only, zero grads on layer1.
    model.zero_grad(set_to_none=True)
    torch.stack(e2_terms).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.layer2_parameters())
    assert all(p.grad is None for p in model.layer1_parameters())


@pytest.mark.parametrize("top_down_mode", ["pred", "error", "pc_relax"])
def test_closed_loop_x2_influences_x1(top_down_mode: str) -> None:
    torch.manual_seed(3)
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=8,
        x2_dim=4,
        f1_hidden_dim=16,
        f2_hidden_dim=16,
        top_down_mode=top_down_mode,
        top_down_strength=1.0,
    )
    model = HierarchicalPCNet(cfg)
    u_t = torch.tensor([[0.7]])

    s_a = model.init_state(batch_size=1)
    s_b = model.init_state(batch_size=1)
    s_a.x2 = torch.ones_like(s_a.x2)
    s_b.x2 = -torch.ones_like(s_b.x2)

    next_a, _ = model.step(s_a, u_t, dt=0.05)
    next_b, _ = model.step(s_b, u_t, dt=0.05)
    assert not torch.allclose(next_a.x1, next_b.x1)


def test_open_loop_x2_does_not_influence_x1() -> None:
    torch.manual_seed(3)
    cfg = NetworkConfig(input_dim=1, x1_dim=8, x2_dim=4, top_down_mode="none")
    model = HierarchicalPCNet(cfg)
    u_t = torch.tensor([[0.7]])

    s_a = model.init_state(batch_size=1)
    s_b = model.init_state(batch_size=1)
    s_a.x2 = torch.ones_like(s_a.x2)
    s_b.x2 = -torch.ones_like(s_b.x2)

    next_a, _ = model.step(s_a, u_t, dt=0.05)
    next_b, _ = model.step(s_b, u_t, dt=0.05)
    assert torch.allclose(next_a.x1, next_b.x1, atol=1e-7)


def test_invalid_top_down_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unknown top_down_mode"):
        HierarchicalPCNet(NetworkConfig(top_down_mode="magic"))


def test_layer2_horizon_exact_causal_delay() -> None:
    torch.manual_seed(9)
    h = 4
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=8,
        x2_dim=4,
        f1_hidden_dim=16,
        f2_hidden_dim=16,
        layer2_causal=True,
        layer2_horizon=h,
        top_down_mode="none",
    )
    model = HierarchicalPCNet(cfg)

    s_a = model.init_state(batch_size=1)
    s_b = model.init_state(batch_size=1)

    # Perturb only step 0's input u_0; subsequent inputs are identical zeros.
    for step_idx in range(h + 1):
        u_a = torch.tensor([[1.0]]) if step_idx == 0 else torch.zeros(1, 1)
        u_b = torch.tensor([[-1.0]]) if step_idx == 0 else torch.zeros(1, 1)
        s_a, _ = model.step(s_a, u_a, dt=0.05)
        s_b, _ = model.step(s_b, u_b, dt=0.05)
        if step_idx < h:
            # x2 has not yet seen x1(0), so x2 must remain identical across steps 0..h-1.
            assert torch.allclose(s_a.x2, s_b.x2, atol=1e-7)
        else:
            # At step h, x1(0) exits the H-step delay queue into f2, so x2 diverges.
            assert not torch.allclose(s_a.x2, s_b.x2)


def test_layer2_causal_vs_simultaneous_drive() -> None:
    torch.manual_seed(1)
    u_a = torch.tensor([[0.5]])
    u_b = torch.tensor([[-1.5]])

    # Causal mode: Layer 2 uses state.prev_x1, so changing u_t does NOT change x2_next or x1_pred.
    cfg_causal = NetworkConfig(input_dim=1, x1_dim=8, x2_dim=4, layer2_causal=True)
    model_c = HierarchicalPCNet(cfg_causal)
    s0 = model_c.init_state(batch_size=1)
    s0.prev_x1 = torch.randn_like(s0.prev_x1)

    sa, out_a = model_c.step(s0, u_a, dt=0.05)
    sb, out_b = model_c.step(s0, u_b, dt=0.05)
    assert not torch.allclose(sa.x1, sb.x1)
    assert torch.allclose(sa.x2, sb.x2, atol=1e-7)
    assert torch.allclose(out_a.x1_pred, out_b.x1_pred, atol=1e-7)

    # Simultaneous mode: Layer 2 uses x1_next.detach(), so changing u_t DOES change x2_next.
    cfg_sim = NetworkConfig(input_dim=1, x1_dim=8, x2_dim=4, layer2_causal=False)
    model_s = HierarchicalPCNet(cfg_sim)
    s0_s = model_s.init_state(batch_size=1)

    sa_s, _ = model_s.step(s0_s, u_a, dt=0.05)
    sb_s, _ = model_s.step(s0_s, u_b, dt=0.05)
    assert not torch.allclose(sa_s.x2, sb_s.x2)
