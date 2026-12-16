"""Tests for LocalTBPTTLearner truncation boundaries and isolated updates."""

from __future__ import annotations

import torch

from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.model import HierarchicalPCNet, NetworkConfig


def test_tbptt_update_cadence_and_detachment() -> None:
    torch.manual_seed(7)
    model = HierarchicalPCNet(NetworkConfig(input_dim=1, x1_dim=8, x2_dim=4, f1_hidden_dim=16, f2_hidden_dim=16))
    learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=5, lr1=1e-2, lr2=1e-2))
    learner.reset(batch_size=1)

    for step_idx in range(1, 11):
        u_t = torch.randn(1, 1)
        u_next = torch.randn(1, 1)
        rec = learner.step(u_t, u_next, dt=0.05)
        assert learner.state is not None
        if step_idx % 5 == 0:
            assert rec.updated is True
            assert learner.state.x1.grad_fn is None
            assert learner.state.x2.grad_fn is None
        else:
            assert rec.updated is False
            assert learner.state.x1.grad_fn is not None
            assert learner.state.x2.grad_fn is not None

    assert learner.update_count == 2


def test_tbptt_independent_layer_optimizers() -> None:
    torch.manual_seed(11)
    cfg = NetworkConfig(input_dim=1, x1_dim=8, x2_dim=4, f1_hidden_dim=16, f2_hidden_dim=16)

    # Freeze Layer 2 via lr2=0.0 -> Layer 2 must remain bit-for-bit identical while Layer 1 changes.
    model1 = HierarchicalPCNet(cfg)
    l1_init = [p.detach().clone() for p in model1.layer1_parameters()]
    l2_init = [p.detach().clone() for p in model1.layer2_parameters()]

    learner1 = LocalTBPTTLearner(model1, LocalTBPTTConfig(truncation_k=3, lr1=1e-2, lr2=0.0))
    learner1.reset(batch_size=1)
    for _ in range(6):
        learner1.step(torch.randn(1, 1), torch.randn(1, 1), dt=0.05)

    assert any(not torch.equal(p, p0) for p, p0 in zip(model1.layer1_parameters(), l1_init))
    assert all(torch.equal(p, p0) for p, p0 in zip(model1.layer2_parameters(), l2_init))

    # Freeze Layer 1 via lr1=0.0 -> Layer 1 must remain bit-for-bit identical while Layer 2 changes.
    model2 = HierarchicalPCNet(cfg)
    l1_init2 = [p.detach().clone() for p in model2.layer1_parameters()]
    l2_init2 = [p.detach().clone() for p in model2.layer2_parameters()]

    learner2 = LocalTBPTTLearner(model2, LocalTBPTTConfig(truncation_k=3, lr1=0.0, lr2=1e-2))
    learner2.reset(batch_size=1)
    for _ in range(6):
        learner2.step(torch.randn(1, 1), torch.randn(1, 1), dt=0.05)

    assert all(torch.equal(p, p0) for p, p0 in zip(model2.layer1_parameters(), l1_init2))
    assert any(not torch.equal(p, p0) for p, p0 in zip(model2.layer2_parameters(), l2_init2))
