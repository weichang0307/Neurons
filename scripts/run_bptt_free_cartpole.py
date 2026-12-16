#!/usr/bin/env python3
"""Fully BPTT-Free Nonlinear Control: e-prop 3-Layer PCN + PPO / Online 3-Factor R-e-prop on Cart-Pole."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.cartpole import (
    CartPolePhysicsConfig,
    cartpole_position_obs,
    compute_cartpole_metrics,
    sample_cartpole_init,
    step_cartpole_rk4,
)
from neurons.bptt_free_control import (
    GaussianActorCritic,
    OnlineREPropLearner,
    PPOConfig,
    REPropConfig,
    ppo_update,
    train_cartpole_eprop_world_model,
    train_cartpole_tbptt_world_model,
)
from neurons.control import CartPoleControlHead, CartPolePCNAgent, CartPolePCNConfig
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Black-Box Cart-Pole Swing-Up on 3-Layer PCN (e-prop or Local TBPTT WM)")
    p.add_argument("--wm-algo", type=str, default="eprop", choices=("eprop", "tbptt"))
    p.add_argument("--motor-algo", type=str, default="ppo", choices=("ppo", "reprop", "bptt"))
    p.add_argument("--wm-windows", type=int, default=380, help="World-model warmup windows")
    p.add_argument("--motor-iters", type=int, default=220, help="PPO iterations (or R-e-prop / BPTT episodes)")
    p.add_argument("--num-envs", type=int, default=64, help="Parallel environments for PPO / R-e-prop")
    p.add_argument("--rollout-steps", type=int, default=150, help="Steps per rollout (dt=0.04 -> 6.0s)")
    p.add_argument("--motor-layer", type=int, default=0, help="0 = x1, -1 = x3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/cartpole_eprop_ppo")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def cartpole_scalar_reward(st: torch.Tensor, force: torch.Tensor, phys: CartPolePhysicsConfig) -> torch.Tensor:
    """Dense bounded DM-Control style scalar reward (ZERO simulator gradients used!)."""
    cos_t = torch.cos(st[:, 2])
    upright = 0.5 * (1.0 + cos_t)  # in [0, 1]
    centered = torch.exp(-0.5 * ((st[:, 0] / 1.4) ** 2))
    td = st[:, 3]
    xd = st[:, 1]
    f_n = force[:, 0] / phys.max_force
    rail_pen = 0.6 * (st[:, 0].abs() > (phys.track_limit - 0.15)).to(st.dtype)
    vel_pen = 0.025 * upright * ((td / 4.0) ** 2) + 0.005 * ((td / 7.5) ** 2) + 0.01 * ((xd / 3.0) ** 2)
    return upright * centered - vel_pen - 0.003 * (f_n**2) - rail_pen


def _sample_rl_starts(B: int, gen: torch.Generator) -> torch.Tensor:
    """50% near/dead bottom, 25% near upright, 25% full circle."""
    s = sample_cartpole_init(B, mode="mixed", generator=gen)
    nb = B // 2
    nu = B // 4
    s[:nb] = sample_cartpole_init(nb, mode="bottom", generator=gen)
    s[nb : nb + nu, 0] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.6
    s[nb : nb + nu, 1] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.4
    s[nb : nb + nu, 2] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.35
    s[nb : nb + nu, 3] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.7
    return s


@torch.no_grad()
def _eval_actor(
    pcn: DeepHierarchicalPCNet,
    act_fn,
    phys: CartPolePhysicsConfig,
    motor_layer: int,
    s0: torch.Tensor,
    steps: int,
    kicks: dict[int, float] | None = None,
    blackout_range: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    bsz = s0.shape[0]
    helper = CartPolePCNAgent(pcn, CartPoleControlHead(24, phys.max_force, None), phys, CartPolePCNConfig(motor_layer=motor_layer))
    st_p = pcn.init_state(batch_size=bsz)
    se = s0.clone()
    out = {
        "t": np.arange(steps, dtype=np.float64) * phys.dt,
        "states": np.empty((steps, bsz, 4), dtype=np.float32),
        "forces": np.empty((steps, bsz), dtype=np.float32),
        "x1": np.empty((steps, bsz, 24), dtype=np.float32),
        "x2": np.empty((steps, bsz, 24), dtype=np.float32),
        "x3": np.empty((steps, bsz, 24), dtype=np.float32),
    }
    for t in range(steps):
        if kicks and t in kicks:
            se = se.clone()
            se[:, 3] = se[:, 3] + float(kicks[t])
        if blackout_range is not None and blackout_range[0] <= t < blackout_range[1]:
            ps = list(st_p.states)
        else:
            ps = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
        u = act_fn(ps[motor_layer])
        st_p, _, _ = helper._causal_evolve(st_p, ps, u / phys.max_force)
        se = step_cartpole_rk4(se, u, phys)
        out["states"][t] = se.numpy()
        out["forces"][t] = u[:, 0].numpy()
        out["x1"][t] = ps[0].numpy()
        out["x2"][t] = ps[1].numpy()
        out["x3"][t] = ps[2].numpy()
    return out


def _plot_bptt_free(
    wm_hist: dict[str, np.ndarray],
    motor_curve: list[float],
    ev_kick: dict[str, np.ndarray],
    kicks: dict[int, float],
    dt: float,
    algo_name: str,
    out_path: Path,
    wm_name: str = "e-prop",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), constrained_layout=True)

    w = np.arange(len(wm_hist["e1"]))
    ax = axes[0]
    ax.plot(w, wm_hist["e1"], color="#1f77b4", lw=1.6, label="e1 (Position obs MSE)")
    ax.plot(w, wm_hist["e2"], color="#2ca02c", lw=1.6, label="e2 (L2 -> x1 MSE)")
    ax.plot(w, wm_hist["e3"], color="#9467bd", lw=1.6, label="e3 (L3 -> x2 MSE)")
    ax.set_yscale("log")
    ax.set_xlabel(f"Warmup Window ({wm_name} World Model)")
    ax.set_ylabel("PCN MSE (log)")
    ax.set_title(f"Stage 1: {wm_name} 3-Layer PCN World Model (Zero Diff-Sim, Position-Only Cart-Pole)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    ax = axes[1]
    ax.plot(np.arange(len(motor_curve)), motor_curve, color="#d62728", lw=1.8, label=f"Stage 2 ({algo_name})")
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Mean Step Reward" if algo_name != "bptt" else "Control Loss")
    ax.set_title(f"Stage 2: Motor Learning on Frozen {wm_name} PCN ({algo_name.upper()})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right" if algo_name != "bptt" else "upper right", fontsize=9)

    t = ev_kick["t"]
    ax = axes[2]
    ax.plot(t, np.cos(ev_kick["states"][:, 0, 2]), color="#d62728", lw=2.1, label=f"{wm_name} PCN + {algo_name.upper()} cos(θ)")
    ax.axhline(1.0, color="#2ca02c", ls=":", lw=1.1, label="Upright (cos θ = +1)")
    for ks, kv in kicks.items():
        ax.axvline(ks * dt, color="#ff7f0e", ls="--", lw=1.3, alpha=0.85)
        ax.text(ks * dt + 0.08, -0.85, f"Kick {kv:+.1f} rad/s", color="#ff7f0e", fontsize=8.5, fontweight="bold")
    ax.set_ylim(-1.12, 1.15)
    ax.set_xlabel("Evaluation Time (s) — Start at Dead Bottom (θ = π, cos θ = -1)")
    ax.set_ylabel("cos(θ)")
    ax.set_title("Frozen Evaluation: Dead-Bottom Swing-Up & Zero-Shot Impulse Kicks (Position-Only)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", ncol=2, fontsize=9)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    phys = CartPolePhysicsConfig(dt=0.04, substeps=2)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=(24, 24, 24),
            hidden_dims=(64, 64, 64),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.2, 0.2, 0.2),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )

    # === STAGE 1: World Model (100% no_grad e-prop OR online Local TBPTT — ZERO diff-sim!) ===
    t0 = time.perf_counter()
    if args.wm_algo == "tbptt":
        wm_hist = train_cartpole_tbptt_world_model(
            pcn, phys, windows=args.wm_windows, batch_size=32, horizon_k=30, lr=2.5e-3, seed=args.seed,
        )
        wm_label = "Local TBPTT (K=30, zero diff-sim)"
    else:
        _, wm_hist = train_cartpole_eprop_world_model(
            pcn, phys, windows=args.wm_windows, batch_size=32, horizon_k=30,
            lr=3.5e-3, gammas=(0.15, 0.4, 0.7), update_every=3, seed=args.seed,
        )
        wm_label = "e-prop (100% torch.no_grad, zero BPTT)"
    wm_wall = float(time.perf_counter() - t0)
    for p in pcn.parameters():
        p.requires_grad_(False)

    helper = CartPolePCNAgent(pcn, CartPoleControlHead(24, phys.max_force, None), phys, CartPolePCNConfig(motor_layer=args.motor_layer))
    gen = torch.Generator().manual_seed(args.seed + 500)
    motor_curve: list[float] = []

    # === STAGE 2: Motor Learning on Frozen e-prop PCN ===
    t1 = time.perf_counter()
    ac: GaussianActorCritic | None = None
    bptt_head: CartPoleControlHead | None = None

    if args.motor_algo == "ppo":
        B = args.num_envs
        T = args.rollout_steps
        ac = GaussianActorCritic(in_dim=24, act_dim=1, hidden_dim=64, init_log_std=-0.45)
        ppo_cfg = PPOConfig(lr=2.5e-3, epochs=4, minibatch_size=1024, ent_coef=0.0015)
        opt = torch.optim.Adam(ac.parameters(), lr=ppo_cfg.lr)

        obs_buf = torch.zeros(T, B, 24)
        act_buf = torch.zeros(T, B, 1)
        logp_buf = torch.zeros(T, B)
        rew_buf = torch.zeros(T, B)
        val_buf = torch.zeros(T, B)
        done_buf = torch.zeros(T, B)

        for it in range(args.motor_iters):
            frac = it / float(max(1, args.motor_iters - 1))
            lr_now = ppo_cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            with torch.no_grad():
                se = _sample_rl_starts(B, gen)
                st_p = pcn.init_state(batch_size=B)
                # 4-step passive burn-in so e-prop PCN observes initial velocities
                u0 = torch.zeros(B, 1)
                for _ in range(4):
                    ps = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                    st_p, _, _ = helper._causal_evolve(st_p, ps, u0)
                    se = step_cartpole_rk4(se, u0, phys)

                for t in range(T):
                    ps = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                    z = ps[args.motor_layer]
                    raw_a, logp, val = ac.act_stochastic(z)
                    force = phys.max_force * torch.clamp(raw_a, -1.0, 1.0)
                    st_p, _, _ = helper._causal_evolve(st_p, ps, force / phys.max_force)
                    se = step_cartpole_rk4(se, force, phys)
                    rew = cartpole_scalar_reward(se, force, phys)

                    obs_buf[t] = z
                    act_buf[t] = raw_a
                    logp_buf[t] = logp
                    rew_buf[t] = rew
                    val_buf[t] = val
                    done_buf[t] = 0.0

                ps_last = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                _, last_v = ac.mean_and_value(ps_last[args.motor_layer])

            stats = ppo_update(ac, opt, obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, last_v, ppo_cfg)
            motor_curve.append(stats["mean_reward"])

        act_eval_fn = lambda z: phys.max_force * ac.act_deterministic(z)

    elif args.motor_algo == "reprop":
        # 100% torch.no_grad() Online 3-Factor TD(lambda) R-e-prop Actor-Critic!
        B = args.num_envs
        T = args.rollout_steps
        ac = GaussianActorCritic(in_dim=24, act_dim=1, hidden_dim=64, init_log_std=-0.45)
        reprop = OnlineREPropLearner(
            ac,
            REPropConfig(gamma=0.985, trace_lambda=0.90, lr_actor=1.2e-3, lr_critic=3.0e-3, ent_coef=0.0015, update_every=8),
        )
        for it in range(args.motor_iters):
            frac = it / float(max(1, args.motor_iters - 1))
            sc = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in reprop.opt_actor.param_groups:
                pg["lr"] = 1.2e-3 * sc
            for pg in reprop.opt_critic.param_groups:
                pg["lr"] = 3.0e-3 * sc

            with torch.no_grad():
                se = _sample_rl_starts(B, gen)
                st_p = pcn.init_state(batch_size=B)
                reprop.reset_traces(B)
                u0 = torch.zeros(B, 1)
                for _ in range(4):
                    ps = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                    st_p, _, _ = helper._causal_evolve(st_p, ps, u0)
                    se = step_cartpole_rk4(se, u0, phys)
                ps = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                z_cur = ps[args.motor_layer]
                ep_rews = []
                for t in range(T):
                    raw_a, _, _ = ac.act_stochastic(z_cur)
                    force = phys.max_force * torch.clamp(raw_a, -1.0, 1.0)
                    st_p, _, _ = helper._causal_evolve(st_p, ps, force / phys.max_force)
                    se = step_cartpole_rk4(se, force, phys)
                    rew = cartpole_scalar_reward(se, force, phys)
                    ps_nxt = helper._causal_assimilate(st_p, cartpole_position_obs(se, phys), detach_interlayer=True)
                    z_nxt = ps_nxt[args.motor_layer]
                    reprop.step_online(z_cur, raw_a, rew, z_nxt)
                    ps = ps_nxt
                    z_cur = z_nxt
                    ep_rews.append(float(rew.mean().item()))
                reprop.flush()
                motor_curve.append(float(np.mean(ep_rews)))

        act_eval_fn = lambda z: phys.max_force * ac.act_deterministic(z)

    else:
        # Hybrid Reference: 100% e-prop PCN world model + BPTT motor head (exact same curriculum as BPTT benchmark!)
        bptt_head = CartPoleControlHead(in_dim=24, max_force=phys.max_force, hidden_dim=64)
        ag_bptt = CartPolePCNAgent(
            pcn, bptt_head, phys,
            CartPolePCNConfig(horizon_k=30, lr_motor=5e-3, motor_layer=args.motor_layer, warmup_windows=0),
        )
        B = 32
        n_mwin = 540
        up_w, ramp_w = 100, 240

        def _sample_curr(max_th: float, bot_f: float, up_f: float) -> tuple:
            s = torch.zeros(B, 4)
            s[:, 0] = (torch.rand(B, generator=gen) * 2 - 1) * 1.0
            s[:, 1] = (torch.rand(B, generator=gen) * 2 - 1) * 0.7
            s[:, 2] = (torch.rand(B, generator=gen) * 2 - 1) * max_th
            s[:, 3] = (torch.rand(B, generator=gen) * 2 - 1) * min(3.5, 0.5 + max_th)
            nu = int(round(up_f * B))
            if nu > 0:
                s[:nu, 0] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.6
                s[:nu, 1] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.4
                s[:nu, 2] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.28
                s[:nu, 3] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.55
            if bot_f > 0:
                nb = min(B - nu, max(1, int(round(bot_f * B))))
                s[nu : nu + nb] = sample_cartpole_init(nb, mode="bottom", generator=gen)
            stp = pcn.init_state(B)
            u0 = torch.zeros(B, 1)
            with torch.no_grad():
                for _ in range(4):
                    ps = ag_bptt._causal_assimilate(stp, cartpole_position_obs(s, phys), True)
                    stp, _, _ = ag_bptt._causal_evolve(stp, ps, u0)
                    s = step_cartpole_rk4(s, u0, phys)
            return stp.detach(), s.detach(), u0

        st_p, st_e, u_p = _sample_curr(0.28, 0.0, 1.0)
        for w in range(n_mwin):
            if w >= up_w + ramp_w:
                frac = (w - (up_w + ramp_w)) / float(max(1, n_mwin - (up_w + ramp_w) - 1))
                sc = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in ag_bptt.motor_opt.param_groups:
                    pg["lr"] = 5e-3 * sc
            if w < up_w:
                re = 1 if w < up_w // 2 else 4
                if w % re == 0:
                    st_p, st_e, u_p = _sample_curr(0.28, 0.0, 1.0)
            elif w < up_w + ramp_w:
                rel = w - up_w
                if rel % 5 == 0:
                    prog = rel / float(ramp_w)
                    st_p, st_e, u_p = _sample_curr(0.35 + (math.pi - 0.35) * prog, 0.25 * prog, 0.30)
            else:
                if (w - (up_w + ramp_w)) % 6 == 0:
                    st_p, st_e, u_p = _sample_curr(math.pi, 0.45, 0.25)
            st_p, st_e, u_p, st_d = ag_bptt.train_window(st_p, st_e, u_p, train_motor=True, train_pcn=False)
            motor_curve.append(st_d["ctrl_loss"])

        act_eval_fn = lambda z: bptt_head(z)

    motor_wall = float(time.perf_counter() - t1)

    # Save checkpoint
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        ckpt_path = Path(args.save_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "wm_algo": args.wm_algo,
                "motor_algo": args.motor_algo,
                "motor_layer": args.motor_layer,
                "ac_state_dict": ac.state_dict() if ac is not None else None,
                "head_state_dict": bptt_head.state_dict() if bptt_head is not None else None,
                "physics_config": phys.__dict__,
            },
            ckpt_path,
        )

    # === Frozen Evaluation Suite (identical to BPTT benchmark!) ===
    ev_steps = int(round(10.0 / phys.dt))
    s_bot = sample_cartpole_init(1, mode="bottom_exact")
    ev_bot = _eval_actor(pcn, act_eval_fn, phys, args.motor_layer, s_bot, ev_steps)
    m_bot = compute_cartpole_metrics(ev_bot["states"][:, 0], ev_bot["forces"][:, 0], dt=phys.dt)

    ev_gen = torch.Generator().manual_seed(args.seed + 999)
    s_16 = sample_cartpole_init(16, mode="bottom", generator=ev_gen)
    ev_16 = _eval_actor(pcn, act_eval_fn, phys, args.motor_layer, s_16, ev_steps)
    ms_16 = [compute_cartpole_metrics(ev_16["states"][:, b], ev_16["forces"][:, b], dt=phys.dt) for b in range(16)]

    kick_steps = int(round(12.0 / phys.dt))
    kicks = {int(round(5.4 / phys.dt)): 2.2, int(round(8.8 / phys.dt)): -2.4}
    ev_kick = _eval_actor(pcn, act_eval_fn, phys, args.motor_layer, s_bot, kick_steps, kicks=kicks)
    m_kick = compute_cartpole_metrics(ev_kick["states"][:, 0], ev_kick["forces"][:, 0], dt=phys.dt)

    # Zero-shot 0.40s (10-step) total sensor blackout at t=5.0s across the 16 trials!
    bo_start, bo_end = int(round(5.0 / phys.dt)), int(round(5.4 / phys.dt))
    ev_bo = _eval_actor(pcn, act_eval_fn, phys, args.motor_layer, s_16, ev_steps, blackout_range=(bo_start, bo_end))
    cos_bo = np.cos(ev_bo["states"][:, :, 2])
    post_bo_up = (cos_bo[bo_start:] >= 0.85).mean(axis=0)
    blackout_summary = {
        "post_blackout_upright_fraction": float(post_bo_up.mean()),
        "post_blackout_trials_ge_80pct": float((post_bo_up >= 0.80).mean()),
        "min_cos_during_blackout": float(cos_bo[bo_start:bo_end].min()),
        "mean_cos_during_blackout": float(cos_bo[bo_start:bo_end].mean()),
    }

    # Hidden velocity probes on held-out unseen trials
    st_bt = np.transpose(ev_16["states"][15:], (1, 0, 2)).reshape(-1, 4)
    sin_bt, cos_bt, td_bt = np.sin(st_bt[:, 2]), np.cos(st_bt[:, 2]), st_bt[:, 3]
    tgts = np.column_stack([st_bt[:, 0], st_bt[:, 1], sin_bt, cos_bt, td_bt * cos_bt, -td_bt * sin_bt, td_bt])
    pnames = ("x", "x_dot_hidden", "sin_theta", "cos_theta", "d_sin_dt_hidden", "d_cos_dt_hidden", "theta_dot_hidden")
    probes = {}
    for k_l in ("x1", "x2", "x3"):
        feats = np.transpose(ev_16[k_l][15:], (1, 0, 2)).reshape(-1, 24)
        r2, _, _ = linear_state_probe(feats, tgts, split_frac=0.75, reg=1.0)
        probes[k_l] = {n: float(r2[j]) for j, n in enumerate(pnames)}

    summary = {
        "wm_algo": args.wm_algo,
        "motor_algo": args.motor_algo,
        "world_model_rule": wm_label,
        "dead_bottom": m_bot,
        "batch16_bottom": {
            "success_rate": float(np.mean([m["second_half_upright_fraction"] >= 0.8 for m in ms_16])),
            "mean_second_half_cos": float(np.mean([m["second_half_mean_cos"] for m in ms_16])),
            "mean_second_half_upright": float(np.mean([m["second_half_upright_fraction"] for m in ms_16])),
            "mean_swing_up_time_s": (
                float(np.mean([m["swing_up_time_s"] for m in ms_16 if m["swing_up_time_s"] is not None]))
                if any(m["swing_up_time_s"] is not None for m in ms_16)
                else None
            ),
            "mean_abs_x": float(np.mean([m["mean_abs_x"] for m in ms_16])),
        },
        "kick_recovery": m_kick,
        "zero_shot_blackout_040s": blackout_summary,
        "hidden_state_probes_r2": probes,
        "final_wm_e1": float(wm_hist["e1"][-20:].mean()),
        "wm_wall_seconds": wm_wall,
        "motor_wall_seconds": motor_wall,
        "config": vars(args),
    }

    if not args.no_plot:
        wm_short = "Local TBPTT" if args.wm_algo == "tbptt" else "e-prop"
        plot_p = _plot_bptt_free(
            wm_hist, motor_curve, ev_kick, kicks, phys.dt, args.motor_algo, out_dir / "bptt_free_diagnostics.png", wm_name=wm_short,
        )
        summary["plot_path"] = str(plot_p)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
