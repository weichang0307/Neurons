"""Tests for 3-layer DeepHierarchicalPCNet gradient isolation and top-down cascade."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.learners import DeepLocalTBPTTConfig, DeepLocalTBPTTLearner


@pytest.mark.parametrize("observe_then_evolve", [False, True])
def test_three_layer_strict_gradient_isolation(observe_then_evolve: bool) -> None:
    torch.manual_seed(0)
    cfg = DeepNetworkConfig(
        input_dim=6,
        layer_dims=(12, 8, 4),
        hidden_dims=(24, 24, 16),
        dt_scales=(1.0, 1.0, 0.5),
        leaks=(2.0, 2.0, 1.0),
        horizons=(1, 2, 3),
        top_down_mode="pc_relax",
        top_down_strengths=(1.0, 1.0),
        observe_then_evolve=observe_then_evolve,
    )
    model = DeepHierarchicalPCNet(cfg)
    state = model.init_state(batch_size=2)

    losses_by_layer: list[list[torch.Tensor]] = [[], [], []]
    for _ in range(4):
        u_t = torch.randn(2, 6)
        u_next = torch.randn(2, 6)
        state, out = model.step(state, u_t, dt=0.05)
        losses_by_layer[0].append(F.mse_loss(out.preds[0], u_next))
        losses_by_layer[1].append(F.mse_loss(out.preds[1], out.targets[1]))
        losses_by_layer[2].append(F.mse_loss(out.preds[2], out.targets[2]))

    for target_layer in range(3):
        model.zero_grad(set_to_none=True)
        torch.stack(losses_by_layer[target_layer]).mean().backward()
        for l_idx in range(3):
            params = list(model.layer_parameters(l_idx))
            if l_idx == target_layer:
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
            else:
                assert all(p.grad is None for p in params)


def test_three_layer_top_down_cascade_x3_to_x2_to_x1() -> None:
    torch.manual_seed(5)
    cfg = DeepNetworkConfig(
        input_dim=6,
        layer_dims=(12, 8, 4),
        hidden_dims=(24, 24, 16),
        top_down_mode="pc_relax",
        top_down_strengths=(1.0, 1.0),
        observe_then_evolve=True,
    )
    model = DeepHierarchicalPCNet(cfg)
    u = torch.randn(1, 6)

    sa = model.init_state(1)
    sb = model.init_state(1)
    # Perturb ONLY Layer 3 initial state x3
    sa.states = (sa.states[0], sa.states[1], torch.ones_like(sa.states[2]))
    sb.states = (sb.states[0], sb.states[1], -torch.ones_like(sb.states[2]))

    # Step 1: x3 immediately influences x2 via g3(x3) -> f2, while x1 has not felt it yet
    sa1, _ = model.step(sa, u, dt=0.05)
    sb1, _ = model.step(sb, u, dt=0.05)
    assert torch.allclose(sa1.states[0], sb1.states[0], atol=1e-7)
    assert not torch.allclose(sa1.states[1], sb1.states[1])

    # Step 2: changed x2 now influences x1 via g2(x2) -> f1!
    sa2, _ = model.step(sa1, u, dt=0.05)
    sb2, _ = model.step(sb1, u, dt=0.05)
    assert not torch.allclose(sa2.states[0], sb2.states[0])


def test_deep_tbptt_learner_cadence_and_detachment() -> None:
    torch.manual_seed(11)
    cfg = DeepNetworkConfig(input_dim=6, layer_dims=(12, 8, 4), hidden_dims=(24, 24, 16))
    model = DeepHierarchicalPCNet(cfg)
    learner = DeepLocalTBPTTLearner(model, DeepLocalTBPTTConfig(truncation_k=5, lrs=(1e-2, 1e-2, 1e-2)))
    learner.reset(1)

    for step_idx in range(1, 11):
        rec = learner.step(torch.randn(1, 6), torch.randn(1, 6), dt=0.04)
        assert len(rec.errors) == 3
        assert learner.state is not None
        if step_idx % 5 == 0:
            assert rec.updated is True
            assert all(x.grad_fn is None for x in learner.state.states)
        else:
            assert rec.updated is False
            assert all(x.grad_fn is not None for x in learner.state.states)
    assert learner.update_count == 2
