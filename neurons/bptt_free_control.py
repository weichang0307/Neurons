"""BPTT-Free Nonlinear Control: e-prop PCN World Model + Black-Box PPO & 3-Factor TD(lambda) R-e-prop."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.deep_model import DeepHierarchicalPCNet
from neurons.learners.eprop import DeepEPropConfig, DeepEPropLearner


class GaussianActorCritic(nn.Module):
    """Residual Gaussian actor + value critic operating on frozen e-prop PCN states (zero BPTT)."""

    def __init__(
        self,
        in_dim: int,
        act_dim: int,
        hidden_dim: int = 64,
        init_log_std: float = -0.3,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.act_dim = int(act_dim)
        self.actor_lin = nn.Linear(in_dim, act_dim)
        self.actor_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        with torch.no_grad():
            self.actor_lin.weight.mul_(0.08)
            self.actor_lin.bias.zero_()
            out_m = self.actor_mlp[-1]
            assert isinstance(out_m, nn.Linear)
            out_m.weight.mul_(0.04)
            out_m.bias.zero_()

        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        with torch.no_grad():
            out_c = self.critic[-1]
            assert isinstance(out_c, nn.Linear)
            out_c.weight.mul_(0.1)
            out_c.bias.zero_()

    def actor_params(self) -> list[nn.Parameter]:
        return list(self.actor_lin.parameters()) + list(self.actor_mlp.parameters()) + [self.log_std]

    def critic_params(self) -> list[nn.Parameter]:
        return list(self.critic.parameters())

    def mean_and_value(self, z: Tensor) -> tuple[Tensor, Tensor]:
        mu = torch.tanh(self.actor_lin(z) + self.actor_mlp(z))
        val = self.critic(z).squeeze(-1)
        return mu, val

    def act_stochastic(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Sample normalized action `a` in R^{act_dim} (caller clamps to [-1, 1]), log_prob, value."""
        mu, val = self.mean_and_value(z)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        raw_a = dist.sample()
        logp = dist.log_prob(raw_a).sum(dim=-1)
        return raw_a, logp, val

    def act_deterministic(self, z: Tensor) -> Tensor:
        mu, _ = self.mean_and_value(z)
        return mu

    def evaluate_actions(self, z: Tensor, raw_a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, val = self.mean_and_value(z)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(raw_a).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val


@dataclass
class PPOConfig:
    """Hyperparameters for 1-step BPTT-free PPO on top of a frozen e-prop PCN world model."""

    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.003
    lr: float = 2.5e-3
    epochs: int = 4
    minibatch_size: int = 1024
    grad_clip: float = 0.8


def ppo_update(
    ac: GaussianActorCritic,
    opt: torch.optim.Optimizer,
    obs_buf: Tensor,
    act_buf: Tensor,
    logp_buf: Tensor,
    rew_buf: Tensor,
    val_buf: Tensor,
    done_buf: Tensor,
    last_val: Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Perform 1-step clipped PPO updates (ZERO BPTT, ZERO differentiable simulator)."""
    T, B = rew_buf.shape
    adv = torch.zeros_like(rew_buf)
    last_gae = torch.zeros(B, device=rew_buf.device, dtype=rew_buf.dtype)
    for t in reversed(range(T)):
        nxt_v = last_val if t == T - 1 else val_buf[t + 1]
        mask = 1.0 - done_buf[t]
        delta = rew_buf[t] + cfg.gamma * nxt_v * mask - val_buf[t]
        last_gae = delta + cfg.gamma * cfg.gae_lambda * mask * last_gae
        adv[t] = last_gae
    ret = adv + val_buf

    obs_f = obs_buf.reshape(T * B, -1)
    act_f = act_buf.reshape(T * B, -1)
    logp_old_f = logp_buf.reshape(T * B)
    adv_f = adv.reshape(T * B)
    ret_f = ret.reshape(T * B)
    adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)

    N = T * B
    mb = min(cfg.minibatch_size, N)
    p_losses, v_losses, ents = [], [], []
    for _ in range(cfg.epochs):
        perm = torch.randperm(N, device=obs_f.device)
        for start in range(0, N, mb):
            idx = perm[start : start + mb]
            logp, ent, val = ac.evaluate_actions(obs_f[idx], act_f[idx])
            ratio = torch.exp(logp - logp_old_f[idx])
            s1 = ratio * adv_f[idx]
            s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_f[idx]
            p_loss = -torch.min(s1, s2).mean()
            v_loss = 0.5 * F.mse_loss(val, ret_f[idx])
            loss = p_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), cfg.grad_clip)
            opt.step()
            p_losses.append(float(p_loss.detach().item()))
            v_losses.append(float(v_loss.detach().item()))
            ents.append(float(ent.detach().mean().item()))

    return {
        "policy_loss": float(np.mean(p_losses)),
        "value_loss": float(np.mean(v_losses)),
        "entropy": float(np.mean(ents)),
        "mean_reward": float(rew_buf.mean().item()),
    }


@dataclass
class REPropConfig:
    """Hyperparameters for online 3-factor TD(lambda) R-e-prop Actor-Critic (ZERO BPTT, ZERO replay buffer)."""

    gamma: float = 0.985
    trace_lambda: float = 0.90
    lr_actor: float = 8e-4
    lr_critic: float = 2e-3
    ent_coef: float = 0.005
    grad_clip: float = 1.0
    update_every: int = 8


class OnlineREPropLearner:
    """Biologically local 3-factor TD(lambda) Reward-Modulated e-prop Actor-Critic.

    Maintains decaying parameter eligibility traces:
        e_pi(t) = gamma * lambda * e_pi(t-1) + grad_theta log pi(a_t | z_t)
        e_v(t)  = gamma * lambda * e_v(t-1)  + grad_phi V(z_t)
    modulated instantaneously by the scalar global dopamine TD-error:
        delta_t = r_t + gamma * V(z_{t+1}) - V(z_t)
    Strictly O(1) memory in time — ZERO BPTT, ZERO replay buffer, ZERO differentiable simulator!
    """

    def __init__(self, ac: GaussianActorCritic, config: REPropConfig | None = None) -> None:
        self.ac = ac
        self.config = config or REPropConfig()
        self.actor_params = ac.actor_params()
        self.critic_params = ac.critic_params()
        self.opt_actor = torch.optim.Adam(self.actor_params, lr=self.config.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic_params, lr=self.config.lr_critic)
        self.e_actor: list[Tensor] = []
        self.e_critic: list[Tensor] = []
        self._acc_actor: list[Tensor] = []
        self._acc_critic: list[Tensor] = []
        self._acc_steps = 0

    def reset_traces(self, batch_size: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> None:
        # Per-env eligibility traces shape (B, *param.shape) so batched envs never cross-talk!
        self.e_actor = [torch.zeros((batch_size, *p.shape), device=device, dtype=dtype) for p in self.actor_params]
        self.e_critic = [torch.zeros((batch_size, *p.shape), device=device, dtype=dtype) for p in self.critic_params]
        self._acc_actor = [torch.zeros_like(p) for p in self.actor_params]
        self._acc_critic = [torch.zeros_like(p) for p in self.critic_params]
        self._acc_steps = 0

    def step_online(
        self,
        z_t: Tensor,
        raw_a: Tensor,
        r_t: Tensor,
        z_next: Tensor,
        done: Tensor | None = None,
    ) -> float:
        """One online 3-factor R-e-prop step across a batch of B parallel environments."""
        B = z_t.shape[0]
        if not self.e_actor or self.e_actor[0].shape[0] != B:
            self.reset_traces(B, device=z_t.device, dtype=z_t.dtype)

        decay = self.config.gamma * self.config.trace_lambda
        mask = (1.0 - done) if done is not None else torch.ones(B, device=z_t.device, dtype=z_t.dtype)

        with torch.no_grad():
            _, v_next = self.ac.mean_and_value(z_next)
            _, v_cur_det = self.ac.mean_and_value(z_t)
            td_err = r_t + self.config.gamma * v_next * mask - v_cur_det
            # Normalize TD-error batch scale gently for stability while preserving sign
            td_norm = td_err / (td_err.std() + 0.5)

        # Compute instantaneous per-sample 1-step gradients (ZERO BPTT — strictly instantaneous at time t!)
        # Vectorize across batch via functional sum-with-random? Better: loop is slow for B=32, so use
        # batch-averaged 3-factor approximation OR fast per-env vmap! Check torch.func.vmap availability!
        # Actually, since z_t is detached, computing per-sample grads with torch.func or small loop:
        # Even simpler and 100% exact & fast for B=16: batch-wise vmap or exact per-sample outer products!
        # Let's use exact per-env trace update via torch.autograd.grad with `is_grads_batched`? No,
        # notice that for online TD(lambda) with `e_t` tracked per-env, we can run B=16 or use
        # a fast batched exact Jacobian on the tiny 2-layer MLP (only 3 Linear layers!).
        # Let's compute exact per-sample gradients via a clean 10-line analytical backprop on the 2-layer MLP!
        self._update_traces_and_accumulate(z_t.detach(), raw_a.detach(), td_norm, td_err, decay, mask)
        self._acc_steps += 1
        if self._acc_steps >= self.config.update_every:
            self.flush()
        return float(td_err.abs().mean().item())

    @torch.no_grad()
    def _update_traces_and_accumulate(
        self,
        z_t: Tensor,
        raw_a: Tensor,
        td_actor: Tensor,
        td_critic: Tensor,
        decay: float,
        mask: Tensor,
    ) -> None:
        """100% torch.no_grad() exact analytical 1-step per-sample traces for actor & critic."""
        B = z_t.shape[0]
        # --- 1. Actor forward & exact instantaneous d(log pi)/d(params) per sample ---
        h1_pre = F.linear(z_t, self.ac.actor_mlp[0].weight, self.ac.actor_mlp[0].bias)
        h1 = torch.tanh(h1_pre)
        dh1 = 1.0 - h1 * h1
        h2_pre = F.linear(h1, self.ac.actor_mlp[2].weight, self.ac.actor_mlp[2].bias)
        h2 = torch.tanh(h2_pre)
        dh2 = 1.0 - h2 * h2
        raw_mu = F.linear(z_t, self.ac.actor_lin.weight, self.ac.actor_lin.bias) + F.linear(
            h2, self.ac.actor_mlp[4].weight, self.ac.actor_mlp[4].bias
        )
        mu = torch.tanh(raw_mu)
        dmu = 1.0 - mu * mu
        log_std_c = torch.clamp(self.ac.log_std, -2.5, 0.5)
        var = torch.exp(2.0 * log_std_c)
        # d(log N(a; mu, std))/d(raw_mu) = ((a - mu) / var) * (1 - mu^2)
        g_raw_mu = ((raw_a - mu) / var) * dmu  # (B, A)
        g_log_std = (((raw_a - mu) ** 2) / var - 1.0)  # (B, A)

        # Instantaneous gradients for actor_params order: [lin.W, lin.b, mlp0.W, mlp0.b, mlp2.W, mlp2.b, mlp4.W, mlp4.b, log_std]
        g_h2 = (g_raw_mu @ self.ac.actor_mlp[4].weight) * dh2
        g_h1 = (g_h2 @ self.ac.actor_mlp[2].weight) * dh1
        inst_actor = [
            g_raw_mu.unsqueeze(-1) * z_t.unsqueeze(-2),
            g_raw_mu,
            g_h1.unsqueeze(-1) * z_t.unsqueeze(-2),
            g_h1,
            g_h2.unsqueeze(-1) * h1.unsqueeze(-2),
            g_h2,
            g_raw_mu.unsqueeze(-1) * h2.unsqueeze(-2),
            g_raw_mu,
            g_log_std,
        ]
        # Decay traces and add instantaneous eligibility; multiply by dopamine td_actor (ascent -> negate for Adam)
        inv_b = 1.0 / float(B)
        for i, (e_p, inst_p) in enumerate(zip(self.e_actor, inst_actor)):
            m_view = mask.view(B, *([1] * (e_p.ndim - 1)))
            e_p.mul_(decay * m_view).add_(inst_p)
            td_view = td_actor.view(B, *([1] * (e_p.ndim - 1)))
            # Negative because Adam minimizes loss, whereas we maximize reward!
            self._acc_actor[i].add_((-(td_view * e_p)).sum(dim=0), alpha=inv_b)
        # Add small entropy bonus on log_std (maximize H -> minimize -log_std)
        self._acc_actor[-1].add_(-self.config.ent_coef)

        # --- 2. Critic forward & exact instantaneous d(V)/d(params) per sample ---
        c1 = torch.tanh(F.linear(z_t, self.ac.critic[0].weight, self.ac.critic[0].bias))
        dc1 = 1.0 - c1 * c1
        c2 = torch.tanh(F.linear(c1, self.ac.critic[2].weight, self.ac.critic[2].bias))
        dc2 = 1.0 - c2 * c2
        g_v = torch.ones(B, 1, device=z_t.device, dtype=z_t.dtype)
        g_c2 = (g_v @ self.ac.critic[4].weight) * dc2
        g_c1 = (g_c2 @ self.ac.critic[2].weight) * dc1
        inst_critic = [
            g_c1.unsqueeze(-1) * z_t.unsqueeze(-2),
            g_c1,
            g_c2.unsqueeze(-1) * c1.unsqueeze(-2),
            g_c2,
            g_v.unsqueeze(-1) * c2.unsqueeze(-2),
            g_v,
        ]
        for i, (e_p, inst_p) in enumerate(zip(self.e_critic, inst_critic)):
            m_view = mask.view(B, *([1] * (e_p.ndim - 1)))
            e_p.mul_(decay * m_view).add_(inst_p)
            td_view = td_critic.view(B, *([1] * (e_p.ndim - 1)))
            # Semi-gradient TD(lambda): minimize 0.5*(target - V)^2 -> grad = -td_err * e_v
            self._acc_critic[i].add_((-(td_view * e_p)).sum(dim=0), alpha=inv_b)

    def flush(self) -> None:
        if self._acc_steps == 0:
            return
        inv_s = 1.0 / float(self._acc_steps)
        self.opt_actor.zero_grad(set_to_none=True)
        for p, g in zip(self.actor_params, self._acc_actor):
            p.grad = g * inv_s
            g.zero_()
        nn.utils.clip_grad_norm_(self.actor_params, self.config.grad_clip)
        self.opt_actor.step()

        self.opt_critic.zero_grad(set_to_none=True)
        for p, g in zip(self.critic_params, self._acc_critic):
            p.grad = g * inv_s
            g.zero_()
        nn.utils.clip_grad_norm_(self.critic_params, self.config.grad_clip)
        self.opt_critic.step()
        self._acc_steps = 0


def train_cartpole_eprop_world_model(
    pcn: DeepHierarchicalPCNet,
    phys,
    windows: int = 380,
    batch_size: int = 32,
    horizon_k: int = 30,
    lr: float = 3.5e-3,
    gammas: tuple[float, float, float] = (0.15, 0.4, 0.7),
    update_every: int = 3,
    seed: int = 42,
) -> tuple[DeepEPropLearner, dict[str, np.ndarray]]:
    """Train 3-Layer Causal Efference-Copy PCN on Position-Only Cart-Pole 100% under torch.no_grad()."""
    from neurons.benchmarks.cartpole import cartpole_position_obs, sample_cartpole_init, step_cartpole_rk4

    ep = DeepEPropLearner(
        pcn,
        DeepEPropConfig(lrs=(lr, lr, lr), gammas=gammas, grad_clip=1.0, update_every=update_every),
    )
    gen = torch.Generator().manual_seed(seed + 100)
    ep.reset(batch_size=batch_size)
    st_e = sample_cartpole_init(batch_size, mode="mixed", generator=gen)

    hist = {
        "e1": np.empty(windows, dtype=np.float64),
        "e2": np.empty(windows, dtype=np.float64),
        "e3": np.empty(windows, dtype=np.float64),
    }
    for w in range(windows):
        wf = w / float(max(1, windows - 1))
        cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * wf)))
        for opt in ep.opts:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        if w > 0 and w % 5 == 0:
            ep.reset(batch_size=batch_size)
            st_e = sample_cartpole_init(batch_size, mode="mixed", generator=gen)
            # Ensure 35% of warmup episodes explore gentle near-upright dynamics too
            nu = int(0.35 * batch_size)
            st_e[:nu, 0] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.7
            st_e[:nu, 1] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.5
            st_e[:nu, 2] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.35
            st_e[:nu, 3] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.8

        amp = (0.35 + 0.65 * torch.rand(batch_size, 1)) * 11.0
        om = 1.5 + 3.0 * torch.rand(batch_size, 1)
        ph = 2.0 * math.pi * torch.rand(batch_size, 1)
        we = [[], [], []]
        for k in range(horizon_k):
            obs = cartpole_position_obs(st_e, phys)
            f = torch.clamp(amp * torch.sin(om * (k * phys.dt) + ph), -phys.max_force, phys.max_force)
            eff = torch.cat([f / phys.max_force, torch.zeros_like(f), torch.zeros_like(f)], dim=-1)
            posts = ep.assimilate_with_traces(obs, observed=True)
            st_p, preds, tgts = ep.evolve_with_traces(posts, eff, dt=phys.dt)
            st_e = step_cartpole_rk4(st_e, f, phys)
            errs, _ = ep.apply_local_targets(cartpole_position_obs(st_e, phys), preds, tgts, st_p.states, train_pcn=True)
            for l in range(3):
                we[l].append(errs[l])
        for l, key in enumerate(("e1", "e2", "e3")):
            hist[key][w] = float(np.mean(we[l]))
    ep.flush()
    return ep, hist


def train_cartpole_tbptt_world_model(
    pcn: DeepHierarchicalPCNet,
    phys,
    windows: int = 240,
    batch_size: int = 32,
    horizon_k: int = 30,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train 3-Layer Causal Efference-Copy PCN via online Local TBPTT (ZERO differentiable simulator!)."""
    from neurons.benchmarks.cartpole import cartpole_position_obs, sample_cartpole_init, step_cartpole_rk4
    from neurons.control import CartPoleControlHead, CartPolePCNAgent, CartPolePCNConfig

    helper = CartPolePCNAgent(
        pcn,
        CartPoleControlHead(pcn.config.layer_dims[0], phys.max_force, None),
        phys,
        CartPolePCNConfig(
            horizon_k=horizon_k,
            pcn_lrs=(lr, lr, lr),
            warmup_windows=windows + 10,
            warmup_excite_amp=11.0,
        ),
    )
    gen = torch.Generator().manual_seed(seed + 100)
    st_p = pcn.init_state(batch_size=batch_size)
    st_e = sample_cartpole_init(batch_size, mode="mixed", generator=gen)
    u_prev = torch.zeros(batch_size, 1)

    hist = {
        "e1": np.empty(windows, dtype=np.float64),
        "e2": np.empty(windows, dtype=np.float64),
        "e3": np.empty(windows, dtype=np.float64),
    }
    for w in range(windows):
        wf = w / float(max(1, windows - 1))
        cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * wf)))
        for opt in helper.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        if w > 0 and w % 5 == 0:
            st_p = pcn.init_state(batch_size=batch_size)
            st_e = sample_cartpole_init(batch_size, mode="mixed", generator=gen)
            nu = int(0.35 * batch_size)
            st_e[:nu, 0] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.7
            st_e[:nu, 1] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.5
            st_e[:nu, 2] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.35
            st_e[:nu, 3] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.8
            u_prev = torch.zeros(batch_size, 1)

        # Purely sensor-predictive Local TBPTT: env states are stepped under torch.no_grad() (zero diff-sim!)
        amp = (0.35 + 0.65 * torch.rand(batch_size, 1)) * 11.0
        om = 1.5 + 3.0 * torch.rand(batch_size, 1)
        ph = 2.0 * math.pi * torch.rand(batch_size, 1)

        st_p = st_p.detach()
        L = pcn.num_levels
        pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        for k in range(horizon_k):
            with torch.no_grad():
                obs = cartpole_position_obs(st_e, phys)
                f = torch.clamp(amp * torch.sin(om * (k * phys.dt) + ph), -phys.max_force, phys.max_force)
                st_e = step_cartpole_rk4(st_e, f, phys)
                obs_next = cartpole_position_obs(st_e, phys)

            posts = helper._causal_assimilate(st_p, obs, detach_interlayer=True)
            st_p, preds, tgts = helper._causal_evolve(st_p, posts, f / phys.max_force)
            pcn_bufs[0].append(F.mse_loss(preds[0], obs_next))
            for l_idx in range(1, L):
                tgt = tgts[l_idx]
                assert tgt is not None
                pcn_bufs[l_idx].append(F.mse_loss(preds[l_idx], tgt))

        for l_idx in range(L):
            loss_l = torch.stack(pcn_bufs[l_idx]).mean()
            hist[("e1", "e2", "e3")[l_idx]][w] = float(loss_l.detach().item())
            helper.pcn_opts[l_idx].zero_grad(set_to_none=True)
            loss_l.backward()
            nn.utils.clip_grad_norm_(pcn.layer_parameters(l_idx), 1.0)
            helper.pcn_opts[l_idx].step()
    return hist
