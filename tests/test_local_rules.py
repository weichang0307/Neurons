"""Unit tests verifying mathematical correctness and zero-BPTT guarantees of iPC and e-prop."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from neurons.benchmarks.bouncing_balls import OccludedBouncingBalls
from neurons.control import (
    EPropMotorConfig,
    EPropMotorTrackingAgent,
    IPCMotorConfig,
    IPCMotorTrackingAgent,
    LinearActionX3,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.learners.eprop import DeepEPropConfig, DeepEPropLearner
from neurons.learners.ipc import DeepIPCConfig, DeepIPCLearner


def _make_model(
    integrator: str = "euler",
    observe_then_evolve: bool = False,
    top_down_mode: str = "pred",
    activation: str = "tanh",
) -> DeepHierarchicalPCNet:
    torch.manual_seed(7)
    return DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=4,
            layer_dims=(8, 8, 8),
            hidden_dims=(16, 16, 16),
            num_layers=2,
            activation=activation,
            integrator=integrator,
            max_sub_dt=None,
            dt_scales=(1.0, 0.8, 0.5),
            leaks=(0.0, 0.0, 0.0),
            horizons=(1, 1, 1),
            top_down_mode=top_down_mode,
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=observe_then_evolve,
        )
    )


def test_eprop_gamma_zero_matches_exact_euler_autograd() -> None:
    """With gamma=0 and Euler dynamics (no obs_updater), e-prop must match exact 1-step autograd."""
    for act in ("tanh", "relu", "silu", "gelu", "elu"):
        model_ref = _make_model(integrator="euler", observe_then_evolve=False, activation=act)
        model_ep = copy.deepcopy(model_ref)

        u_t = torch.randn(2, 4)
        u_next = torch.randn(2, 4)
        dt = 0.05

        # Reference exact 1-step autograd
        st_ref = model_ref.init_state(batch_size=2)
        st_ref = type(st_ref)(
            states=tuple(torch.randn_like(x) for x in st_ref.states),
            histories=tuple(tuple(torch.randn_like(h) for h in hist) for hist in st_ref.histories),
        )
        next_ref, out_ref = model_ref.step(st_ref.detach(), u_t, dt=dt, observed=True, detach_interlayer=True)
        ref_grads: list[list[torch.Tensor]] = []
        for l_idx in range(model_ref.num_levels):
            tgt = u_next if l_idx == 0 else out_ref.targets[l_idx]
            assert tgt is not None
            loss = F.mse_loss(out_ref.preds[l_idx], tgt)
            params = list(model_ref.layer_parameters(l_idx))
            gs = torch.autograd.grad(loss, params, retain_graph=False)
            ref_grads.append([g.detach() for g in gs])

        # Analytical forward-mode e-prop with gamma=0 and update_every=99 (inspect raw grads)
        learner = DeepEPropLearner(
            model_ep,
            DeepEPropConfig(lrs=(1e-3, 1e-3, 1e-3), gammas=(0.0, 0.0, 0.0), update_every=99),
        )
        learner.reset(batch_size=2)
        learner.state = type(st_ref)(
            states=tuple(x.detach().clone() for x in st_ref.states),
            histories=tuple(tuple(h.detach().clone() for h in hist) for hist in st_ref.histories),
        )
        learner.step(u_t, u_next, dt=dt, observed=True, target_observed=True, train_upper=True)

        # Verify forward states match identically and have no autograd graph
        assert learner.state is not None
        for l_idx in range(model_ep.num_levels):
            assert not learner.state.states[l_idx].requires_grad
            assert torch.allclose(learner.state.states[l_idx], next_ref.states[l_idx].detach(), atol=1e-6)

        # Verify every single parameter gradient matches autograd to machine precision
        for l_idx in range(model_ep.num_levels):
            acc = learner._accum_grads[l_idx]
            for p, g_ref in zip(model_ep.layer_parameters(l_idx), ref_grads[l_idx]):
                g_ep = acc[id(p)]
                assert torch.allclose(g_ep, g_ref, atol=1e-5, rtol=1e-4), (
                    f"Mismatch for act={act} layer={l_idx} shape={tuple(p.shape)}: "
                    f"max diff={(g_ep - g_ref).abs().max().item()}"
                )


def test_eprop_gamma_zero_matches_obs_updater_autograd_at_dt_zero() -> None:
    """With dt=0 and gamma=0, e-prop matches exact autograd on obs_updater (and predictor)."""
    model_ref = _make_model(integrator="rk4", observe_then_evolve=True)
    model_ep = copy.deepcopy(model_ref)

    u_t = torch.randn(2, 4)
    u_next = torch.randn(2, 4)
    obs_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    target_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])

    st_ref = model_ref.init_state(batch_size=2)
    st_ref = type(st_ref)(
        states=tuple(torch.randn_like(x) for x in st_ref.states),
        histories=tuple(tuple(torch.randn_like(h) for h in hist) for hist in st_ref.histories),
    )

    next_ref, out_ref = model_ref.step(st_ref.detach(), u_t, dt=0.0, obs_mask=obs_mask, detach_interlayer=True)
    m = target_mask.expand_as(u_next)
    e0 = (((out_ref.preds[0] - u_next) ** 2) * m).sum() / m.sum()
    obs_params_ref = list(model_ref.layers[0].obs_updater.parameters())
    ref_obs_grads = torch.autograd.grad(e0, obs_params_ref, retain_graph=False)

    learner = DeepEPropLearner(
        model_ep,
        DeepEPropConfig(lrs=(1e-3, 1e-3, 1e-3), gammas=(0.0, 0.0, 0.0), update_every=99),
    )
    learner.reset(batch_size=2)
    learner.state = type(st_ref)(
        states=tuple(x.detach().clone() for x in st_ref.states),
        histories=tuple(tuple(h.detach().clone() for h in hist) for hist in st_ref.histories),
    )
    learner.step(u_t, u_next, dt=0.0, observed=False, obs_mask=obs_mask, target_mask=target_mask)

    acc0 = learner._accum_grads[0]
    for p, g_ref in zip(model_ep.layers[0].obs_updater.parameters(), ref_obs_grads):
        assert torch.allclose(acc0[id(p)], g_ref, atol=1e-5, rtol=1e-4)
    assert learner.state is not None
    assert torch.allclose(learner.state.states[0], next_ref.states[0].detach(), atol=1e-6)


def test_eprop_motor_exact_multistep_linear_kinematics() -> None:
    """For unclamped linear kinematics with gamma_motor=1, e-prop equals exact K-step BPTT."""
    torch.manual_seed(123)
    pcn = _make_model(integrator="rk4", observe_then_evolve=True)
    motor_ep = LinearActionX3(x3_dim=8, action_dim=2, init_scale=0.05)
    motor_ref = copy.deepcopy(motor_ep)

    agent = EPropMotorTrackingAgent(
        pcn,
        motor_ep,
        EPropMotorConfig(
            pcn_lrs=(1e-3, 1e-3, 1e-3),
            lr_motor=1e-3,
            pcn_gammas=(0.5, 0.5, 0.5),
            gamma_motor=1.0,
            max_speed=10.0,
            box_limit=10.0,
            action_reg=0.0,
            smooth_reg=0.0,
            speed_overflow_reg=0.0,
            update_every=99,
        ),
    )
    p0 = torch.tensor([[0.1, -0.2]])
    agent.reset(init_pos=p0)

    K = 5
    dt = 0.05
    x3_seq: list[torch.Tensor] = []
    b_seq = [torch.randn(1, 2) * 0.3 for _ in range(K + 1)]
    # Only supervise final step K-1 (by setting next_observed=False until last step)
    for t in range(K):
        rec = agent.step(
            b_seq[t],
            b_seq[t + 1],
            dt=dt,
            observed=True,
            next_observed=(t == K - 1),
            train=True,
            train_pcn=False,
        )
        x3_seq.append(rec.states[2].detach().clone())

    # Exact K-step BPTT on motor_ref using the same x3 sequence
    p_ref = p0.clone()
    for t in range(K):
        _, a_t = motor_ref.step(x3_seq[t], x3_seq[t], dt=dt)
        p_ref = p_ref + dt * a_t
    loss_ref = F.mse_loss(p_ref, b_seq[K])
    gw_ref, gb_ref = torch.autograd.grad(
        loss_ref, [motor_ref.action_head.weight, motor_ref.action_head.bias]
    )

    assert agent._motor_accum_w is not None and agent._motor_accum_b is not None
    assert torch.allclose(agent._motor_accum_w, gw_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(agent._motor_accum_b, gb_ref, atol=1e-5, rtol=1e-4)


def test_ipc_and_eprop_zero_bptt_and_online_convergence() -> None:
    """Both DeepIPCLearner and DeepEPropLearner detach states every step and reduce MSE."""
    bench = OccludedBouncingBalls(num_steps=260, dt=0.05, occluder_x=(10.0, 10.0), seed=5)
    for mode in ("ipc", "ipc_infer", "eprop"):
        torch.manual_seed(11)
        model = DeepHierarchicalPCNet(
            DeepNetworkConfig(
                input_dim=2,
                layer_dims=(12, 12, 12),
                hidden_dims=(24, 24, 24),
                integrator="rk4",
                max_sub_dt=None,
                horizons=(1, 1, 1),
                top_down_mode="pred",
                observe_then_evolve=True,
            )
        )
        if mode == "ipc":
            learner = DeepIPCLearner(model, DeepIPCConfig(lrs=(3e-3, 3e-3, 3e-3), update_every=1))
        elif mode == "ipc_infer":
            learner = DeepIPCLearner(
                model,
                DeepIPCConfig(lrs=(3e-3, 3e-3, 3e-3), infer_steps=2, infer_lr=0.05, update_every=1),
            )
        else:
            learner = DeepEPropLearner(
                model,
                DeepEPropConfig(lrs=(3e-3, 3e-3, 3e-3), gammas=(0.7, 0.7, 0.7), update_every=1),
            )

        errs: list[float] = []
        for s in bench:
            rec = learner.step(s.u_t, s.u_next, dt=s.dt, observed=True, target_observed=True)
            assert learner.state is not None
            for x in learner.state.states:
                assert not x.requires_grad
            errs.append(rec.errors[0])

        early = sum(errs[:30]) / 30.0
        late = sum(errs[-50:]) / 50.0
        assert late < early * 0.5, f"{mode} failed to reduce MSE: early={early:.4f}, late={late:.4f}"


def test_ipc_and_eprop_motor_agents_smoke() -> None:
    """Both IPCMotorTrackingAgent and EPropMotorTrackingAgent train and evaluate cleanly."""
    for kind in ("ipc", "eprop"):
        pcn = _make_model(integrator="rk4", observe_then_evolve=True)
        motor = LinearActionX3(x3_dim=8, action_dim=2)
        if kind == "ipc":
            agent = IPCMotorTrackingAgent(pcn, motor, IPCMotorConfig(pcn_lrs=(2e-3, 2e-3, 2e-3), lr_motor=2e-3))
        else:
            agent = EPropMotorTrackingAgent(
                pcn, motor, EPropMotorConfig(pcn_lrs=(2e-3, 2e-3, 2e-3), lr_motor=2e-3)
            )
        agent.reset(init_pos=torch.zeros(2))
        for t in range(15):
            b_now = torch.tensor([0.2 * torch.sin(torch.tensor(t * 0.2)), 0.1])
            b_nxt = torch.tensor([0.2 * torch.sin(torch.tensor((t + 1) * 0.2)), 0.1])
            rec = agent.step(b_now, b_nxt, dt=0.05, observed=(t % 4 != 0), next_observed=(t % 4 != 3), train=True)
            assert rec.action.shape == (1, 2)
            assert torch.isfinite(rec.action).all()
            assert not rec.tracker_next.requires_grad
        agent.flush()
        ev = agent.step(torch.zeros(2), torch.zeros(2), dt=0.05, observed=False, next_observed=False, train=False)
        assert torch.isfinite(ev.action).all()


def test_eprop_causal_efference_exact_batched_grad() -> None:
    """Batched causal efference e-prop at gamma=0 matches exact 1-step Euler autograd."""
    torch.manual_seed(99)
    model_ep = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=(8, 8, 8),
            hidden_dims=(16, 16, 16),
            integrator="euler",
            max_sub_dt=None,
            horizons=(1, 1, 1),
            leaks=(0.0, 0.0, 0.0),
            top_down_mode="pred",
            observe_then_evolve=True,
        )
    )
    model_ref = copy.deepcopy(model_ep)
    learner = DeepEPropLearner(
        model_ep,
        DeepEPropConfig(lrs=(1e-3, 1e-3, 1e-3), gammas=(0.0, 0.0, 0.0), update_every=99),
    )
    B = 4
    learner.reset(batch_size=B)
    u_t = torch.randn(B, 3)
    eff = torch.randn(B, 3)
    u_nxt = torch.randn(B, 3)
    dt = 0.04

    # 1. Forward-mode e-prop (100% no_grad)
    posts = learner.assimilate_with_traces(u_t, observed=True)
    st_ep, preds_ep, tgts_ep = learner.evolve_with_traces(posts, eff, dt=dt)
    learner.apply_local_targets(u_nxt, preds_ep, tgts_ep, st_ep.states, train_pcn=True)

    # 2. Exact autograd reference on Layer 0
    st_ref = model_ref.init_state(batch_size=B)
    p0 = model_ref.layers[0].assimilate(st_ref.states[0], u_t)
    p1 = model_ref.layers[1].assimilate(st_ref.states[1], p0.detach())
    tp0 = model_ref.layers[1].predict(p1.detach()).detach()
    vf0 = model_ref._build_vf(0, tp0)
    x0_nxt = p0 + dt * vf0(p0, eff)
    y0_pred = model_ref.layers[0].predict(x0_nxt)
    loss_ref = F.mse_loss(y0_pred, u_nxt)
    loss_ref.backward()

    # Check exact forward state, vector_field, AND obs_updater gradient match to machine precision!
    assert torch.allclose(st_ep.states[0], x0_nxt.detach(), atol=1e-6)
    acc0 = learner._accum_grads[0]
    for p_ep, p_ref in zip(model_ep.layers[0].vector_field.parameters(), model_ref.layers[0].vector_field.parameters()):
        assert p_ref.grad is not None
        assert torch.allclose(acc0[id(p_ep)], p_ref.grad, atol=1e-5, rtol=1e-4)
    assert model_ep.layers[0].obs_updater is not None and model_ref.layers[0].obs_updater is not None
    for p_ep, p_ref in zip(model_ep.layers[0].obs_updater.parameters(), model_ref.layers[0].obs_updater.parameters()):
        assert p_ref.grad is not None
        assert torch.allclose(acc0[id(p_ep)], p_ref.grad, atol=1e-5, rtol=1e-4)
    # Predictor direct gradient matches autograd when assimilation doesn't reuse predictor
    for p_ep, p_ref in zip(model_ep.layers[0].predictor.parameters(), model_ref.layers[0].predictor.parameters()):
        assert p_ref.grad is not None
        assert torch.allclose(acc0[id(p_ep)], p_ref.grad, atol=5e-2)
