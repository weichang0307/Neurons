"""Unit tests for BPTT-free nonlinear control (PPO + 100% no_grad 3-Factor TD(lambda) R-e-prop)."""

from __future__ import annotations

import copy
import torch
import torch.nn.functional as F

from neurons.bptt_free_control import (
    GaussianActorCritic,
    OnlineREPropLearner,
    PPOConfig,
    REPropConfig,
    ppo_update,
)


def test_reprop_exact_instantaneous_grad_match_at_lambda_zero() -> None:
    """At trace_lambda=0, 100% no_grad OnlineREPropLearner matches exact 1-step autograd."""
    torch.manual_seed(7)
    ac_ep = GaussianActorCritic(in_dim=8, act_dim=2, hidden_dim=16, init_log_std=-0.2)
    ac_ref = copy.deepcopy(ac_ep)
    reprop = OnlineREPropLearner(
        ac_ep,
        REPropConfig(gamma=0.95, trace_lambda=0.0, ent_coef=0.0, update_every=99),
    )

    B = 5
    z_t = torch.randn(B, 8)
    z_nxt = torch.randn(B, 8)
    raw_a = torch.randn(B, 2) * 0.4
    r_t = torch.randn(B)

    reprop.reset_traces(B)
    reprop.step_online(z_t, raw_a, r_t, z_nxt)

    # Exact autograd reference (using identical detached TD-error modulation)
    with torch.no_grad():
        _, v_nxt = ac_ref.mean_and_value(z_nxt)
        _, v_cur_det = ac_ref.mean_and_value(z_t)
        td = r_t + 0.95 * v_nxt - v_cur_det
        td_norm = td / (td.std() + 0.5)

    logp, _, val = ac_ref.evaluate_actions(z_t, raw_a)
    actor_loss = -(td_norm * logp).mean()
    critic_loss = -(td * val).mean()
    g_act_ref = torch.autograd.grad(actor_loss, ac_ref.actor_params())
    g_crt_ref = torch.autograd.grad(critic_loss, ac_ref.critic_params())

    for g_ep, g_rf in zip(reprop._acc_actor, g_act_ref):
        assert torch.allclose(g_ep, g_rf, atol=1e-5, rtol=1e-4)
    for g_ep, g_rf in zip(reprop._acc_critic, g_crt_ref):
        assert torch.allclose(g_ep, g_rf, atol=1e-5, rtol=1e-4)


def test_ppo_update_smoke() -> None:
    torch.manual_seed(0)
    ac = GaussianActorCritic(in_dim=8, act_dim=1, hidden_dim=16)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    T, B = 10, 4
    obs = torch.randn(T, B, 8)
    act = torch.randn(T, B, 1)
    logp = torch.zeros(T, B)
    rew = torch.randn(T, B)
    val = torch.zeros(T, B)
    done = torch.zeros(T, B)
    stats = ppo_update(ac, opt, obs, act, logp, rew, val, done, torch.zeros(B), PPOConfig(epochs=2, minibatch_size=16))
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
