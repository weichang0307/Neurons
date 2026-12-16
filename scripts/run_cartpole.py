#!/usr/bin/env python3
"""Train & evaluate 3-Layer PCN (BPTT) on Position-Only Cart-Pole Swing-Up & Balance."""

from __future__ import annotations

import argparse
import json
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
from neurons.control import (
    CartPoleControlHead,
    CartPolePCNAgent,
    CartPolePCNConfig,
    MemorylessCartPoleAgent,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 3-Layer PCN on Position-Only Cart-Pole Swing-Up")
    p.add_argument("--windows", type=int, default=700, help="Total K-step BPTT windows")
    p.add_argument("--windows-per-ep", type=int, default=6, help="Windows before resetting episode")
    p.add_argument("--horizon-k", type=int, default=30, help="BPTT horizon steps per window (dt=0.04 -> 1.2s)")
    p.add_argument("--dt", type=float, default=0.04)
    p.add_argument("--substeps", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup-windows", type=int, default=160)
    p.add_argument("--upright-windows", type=int, default=100, help="Curriculum phase 1: upright balance windows")
    p.add_argument("--ramp-windows", type=int, default=240, help="Curriculum phase 2: angle ramp 0.35->pi windows")
    p.add_argument("--leak", type=float, default=0.2, help="PCN state contraction leak to prevent nullspace drift")
    p.add_argument("--dims", type=int, nargs=3, default=[24, 24, 24])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--motor-layer", type=int, default=0, help="PCN layer index for motor readout (0=x1, -1=x3)")
    p.add_argument("--head-hidden", type=int, default=64, help="0 = pure 25-param Linear, >0 = Residual Linear+MLP")
    p.add_argument("--lr-pcn", type=float, default=2.5e-3)
    p.add_argument("--post-warmup-pcn-scale", type=float, default=0.2, help="PCN LR multiplier after warmup")
    p.add_argument("--lr-motor", type=float, default=5e-3)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--skip-memoryless", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/cartpole_mlpx3")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _plot_cartpole_results(
    hist: dict[str, np.ndarray],
    ev_pcn: dict[str, np.ndarray],
    ev_mem: dict[str, np.ndarray],
    kicks: dict[int, float],
    dt: float,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), constrained_layout=True)

    # Panel 1: PCN local errors during training
    w = np.arange(len(hist["e1"]))
    ax = axes[0]
    ax.plot(w, hist["e1"], color="#1f77b4", lw=1.6, label="e1 (Position obs MSE)")
    ax.plot(w, hist["e2"], color="#2ca02c", lw=1.6, label="e2 (L2 -> x1 MSE)")
    ax.plot(w, hist["e3"], color="#9467bd", lw=1.6, label="e3 (L3 -> x2 MSE)")
    ax.set_yscale("log")
    ax.set_xlabel("Training Window (K-step BPTT)")
    ax.set_ylabel("PCN MSE (log)")
    ax.set_title("Local Predictive Coding Losses (Position-Only Cart-Pole, No Velocities Given)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    # Panel 2: Control loss PCN vs Memoryless
    ax = axes[1]
    ax.plot(w, hist["ctrl_loss"], color="#d62728", lw=1.8, label="3-Layer PCN Control Loss")
    if not np.all(np.isnan(hist["mem_ctrl_loss"])):
        ax.plot(w, hist["mem_ctrl_loss"], color="#7f7f7f", lw=1.6, ls="--", label="Memoryless Position-Only MLP Loss")
    ax.set_xlabel("Training Window")
    ax.set_ylabel("Control Loss")
    ax.set_title("Online Swing-Up & Balance Objective (Position-Only Observations, Upright Velocity Damping)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 3: Dead-bottom swing-up + impulse kicks evaluation
    t = ev_pcn["t"]
    ax = axes[2]
    ax.plot(t, np.cos(ev_pcn["states"][:, 0, 2]), color="#d62728", lw=2.1, label="3-Layer PCN cos(θ)")
    if ev_mem is not None:
        ax.plot(t, np.cos(ev_mem["states"][:, 0, 2]), color="#7f7f7f", lw=1.5, ls="--", label="Memoryless MLP cos(θ)")
    ax.axhline(1.0, color="#2ca02c", ls=":", lw=1.1, label="Upright (cos θ = +1)")
    for k_step, k_val in kicks.items():
        ax.axvline(k_step * dt, color="#ff7f0e", ls="--", lw=1.3, alpha=0.85)
        ax.text(k_step * dt + 0.08, -0.85, f"Kick {k_val:+.1f} rad/s", color="#ff7f0e", fontsize=8.5, fontweight="bold")
    ax.set_ylim(-1.12, 1.15)
    ax.set_xlabel("Evaluation Time (s) — Start at Dead Bottom (θ = π, cos θ = -1)")
    ax.set_ylabel("cos(θ)")
    ax.set_title("Frozen Evaluation: Dead-Bottom Swing-Up & External Impulse Recovery (No Velocities Observed)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", ncol=3, fontsize=9)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    phys = CartPolePhysicsConfig(dt=args.dt, substeps=args.substeps)
    dims = tuple(args.dims)
    lk = float(args.leak)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=dims,
            hidden_dims=tuple(args.hiddens),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(lk, lk, lk),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    head_hidden = None if args.head_hidden <= 0 else int(args.head_hidden)
    motor_dim = dims[args.motor_layer]
    head = CartPoleControlHead(in_dim=motor_dim, max_force=phys.max_force, hidden_dim=head_hidden)
    agent = CartPolePCNAgent(
        pcn,
        head,
        phys,
        CartPolePCNConfig(
            horizon_k=args.horizon_k,
            pcn_lrs=(args.lr_pcn, args.lr_pcn, args.lr_pcn),
            lr_motor=args.lr_motor,
            motor_layer=args.motor_layer,
            warmup_windows=args.warmup_windows,
        ),
    )

    mem_agent = (
        None
        if args.skip_memoryless
        else MemorylessCartPoleAgent(
            phys,
            horizon_k=args.horizon_k,
            hidden_dim=64,
            lr=args.lr_motor,
        )
    )

    gen = torch.Generator().manual_seed(args.seed + 100)
    B = args.batch_size
    n_win = args.windows
    hist = {
        "e1": np.empty(n_win, dtype=np.float64),
        "e2": np.empty(n_win, dtype=np.float64),
        "e3": np.empty(n_win, dtype=np.float64),
        "ctrl_loss": np.empty(n_win, dtype=np.float64),
        "mean_cos": np.empty(n_win, dtype=np.float64),
        "mem_ctrl_loss": np.empty(n_win, dtype=np.float64),
        "mem_mean_cos": np.empty(n_win, dtype=np.float64),
    }

    st_pcn = pcn.init_state(batch_size=B)
    st_env = sample_cartpole_init(B, mode="mixed", generator=gen)
    u_prev = torch.zeros(B, 1)

    st_env_mem = st_env.clone()
    u_prev_mem = torch.zeros(B, 1)

    def _sample_curriculum_state(max_th: float, bottom_frac: float = 0.0, up_frac: float = 0.30) -> torch.Tensor:
        s = torch.zeros(B, 4)
        s[:, 0] = (torch.rand(B, generator=gen) * 2 - 1) * 1.0
        s[:, 1] = (torch.rand(B, generator=gen) * 2 - 1) * 0.7
        s[:, 2] = (torch.rand(B, generator=gen) * 2 - 1) * max_th
        s[:, 3] = (torch.rand(B, generator=gen) * 2 - 1) * min(3.5, 0.5 + max_th)
        nu = int(round(up_frac * B))
        if nu > 0:
            s[:nu, 0] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.6
            s[:nu, 1] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.4
            s[:nu, 2] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.28
            s[:nu, 3] = (torch.rand(nu, generator=gen) * 2 - 1) * 0.55
        if bottom_frac > 0.0:
            nb = min(B - nu, max(1, int(round(bottom_frac * B))))
            s[nu : nu + nb] = sample_cartpole_init(nb, mode="bottom", generator=gen)
        return s

    def _burnin_pcn(se_init: torch.Tensor, burn_steps: int = 4) -> tuple:
        stp = pcn.init_state(batch_size=B)
        se = se_init.clone()
        u0 = torch.zeros(B, 1)
        with torch.no_grad():
            for _ in range(burn_steps):
                ps = agent._causal_assimilate(stp, cartpole_position_obs(se, phys), detach_interlayer=True)
                stp, _, _ = agent._causal_evolve(stp, ps, u0 / phys.max_force)
                se = step_cartpole_rk4(se, u0, phys)
        return stp.detach(), se.detach(), u0

    up_end = args.warmup_windows + args.upright_windows
    ramp_end = up_end + args.ramp_windows
    decay_start = ramp_end
    decay_span = max(1, n_win - decay_start - 1)

    t0 = time.perf_counter()
    for w_idx in range(n_win):
        if args.lr_decay and w_idx >= decay_start:
            frac = min(1.0, (w_idx - decay_start) / float(decay_span))
            scale = 0.06 + 0.94 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
        else:
            scale = 1.0
        # Warmup cosine schedule for PCN world model so e1 sharpens cleanly before motor stage
        if w_idx < args.warmup_windows:
            w_frac = w_idx / float(max(1, args.warmup_windows - 1))
            pcn_lr = args.lr_pcn * (0.15 + 0.85 * 0.5 * (1.0 + float(np.cos(np.pi * w_frac))))
            do_train_pcn = True
        else:
            do_train_pcn = args.post_warmup_pcn_scale > 0.0
            pcn_lr = args.lr_pcn * args.post_warmup_pcn_scale * scale
        for pg in agent.motor_opt.param_groups:
            pg["lr"] = args.lr_motor * scale
        for opt in agent.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = pcn_lr
        if mem_agent is not None:
            for pg in mem_agent.opt.param_groups:
                pg["lr"] = args.lr_motor * scale

        # Curriculum reset schedule (applied identically to PCN and Memoryless baseline)
        need_burnin = False
        if w_idx < args.warmup_windows:
            need_reset = (w_idx > 0) and (w_idx % 5 == 0)
            if need_reset:
                st_env = _sample_curriculum_state(max_th=float(np.pi), bottom_frac=0.25, up_frac=0.35)
        elif w_idx < up_end:
            rel = w_idx - args.warmup_windows
            re = 1 if rel < (args.upright_windows // 2) else 4
            need_reset = (rel % re == 0)
            if need_reset:
                st_env = _sample_curriculum_state(max_th=0.28, bottom_frac=0.0, up_frac=1.0)
                need_burnin = True
        elif w_idx < ramp_end:
            rel = w_idx - up_end
            need_reset = (rel % 5 == 0)
            if need_reset:
                prog = rel / float(max(1, args.ramp_windows))
                st_env = _sample_curriculum_state(
                    max_th=0.35 + (float(np.pi) - 0.35) * prog,
                    bottom_frac=0.25 * prog,
                    up_frac=0.30,
                )
                need_burnin = True
        else:
            rel = w_idx - ramp_end
            need_reset = (rel % args.windows_per_ep == 0)
            if need_reset:
                st_env = _sample_curriculum_state(max_th=float(np.pi), bottom_frac=0.45, up_frac=0.25)
                need_burnin = True

        if need_reset:
            if need_burnin:
                st_pcn, st_env, u_prev = _burnin_pcn(st_env, burn_steps=4)
            else:
                st_pcn = pcn.init_state(batch_size=B)
                u_prev = torch.zeros(B, 1)
            st_env_mem = st_env.clone()
            u_prev_mem = torch.zeros(B, 1)

        st_pcn, st_env, u_prev, stats = agent.train_window(st_pcn, st_env, u_prev, train_pcn=do_train_pcn)
        hist["e1"][w_idx] = stats["e1"]
        hist["e2"][w_idx] = stats["e2"]
        hist["e3"][w_idx] = stats["e3"]
        hist["ctrl_loss"][w_idx] = stats["ctrl_loss"]
        hist["mean_cos"][w_idx] = stats["mean_cos"]
        if mem_agent is not None:
            st_env_mem, u_prev_mem, mstats = mem_agent.train_window(st_env_mem, u_prev_mem)
            hist["mem_ctrl_loss"][w_idx] = mstats["ctrl_loss"]
            hist["mem_mean_cos"][w_idx] = mstats["mean_cos"]
        else:
            hist["mem_ctrl_loss"][w_idx] = np.nan
            hist["mem_mean_cos"][w_idx] = np.nan
    train_seconds = float(time.perf_counter() - t0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        ckpt_path = Path(args.save_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "head_state_dict": head.state_dict(),
                "head_hidden": head_hidden,
                "motor_layer": args.motor_layer,
                "physics_config": phys.__dict__,
            },
            ckpt_path,
        )

    # Eval 1: Dead-bottom exact swing-up (10s)
    ev_steps = int(round(10.0 / phys.dt))
    s_bot = sample_cartpole_init(1, mode="bottom_exact")
    ev_bot_pcn = agent.rollout_eval(s_bot, num_steps=ev_steps)
    m_bot_pcn = compute_cartpole_metrics(ev_bot_pcn["states"][:, 0, :], ev_bot_pcn["forces"][:, 0], dt=phys.dt)
    if mem_agent is not None:
        ev_bot_mem = mem_agent.rollout_eval(s_bot, num_steps=ev_steps)
        m_bot_mem = compute_cartpole_metrics(ev_bot_mem["states"][:, 0, :], ev_bot_mem["forces"][:, 0], dt=phys.dt)
    else:
        m_bot_mem = None

    # Eval 2: 16 random near-bottom starts (10s each)
    ev_gen = torch.Generator().manual_seed(args.seed + 999)
    s_16 = sample_cartpole_init(16, mode="bottom", generator=ev_gen)
    ev_16_pcn = agent.rollout_eval(s_16, num_steps=ev_steps)
    per_trial_pcn = [
        compute_cartpole_metrics(ev_16_pcn["states"][:, b, :], ev_16_pcn["forces"][:, b], dt=phys.dt)
        for b in range(16)
    ]
    pcn_16_summary = {
        "success_rate": float(np.mean([m["second_half_upright_fraction"] >= 0.8 for m in per_trial_pcn])),
        "mean_second_half_cos": float(np.mean([m["second_half_mean_cos"] for m in per_trial_pcn])),
        "mean_second_half_upright": float(np.mean([m["second_half_upright_fraction"] for m in per_trial_pcn])),
        "mean_swing_up_time_s": (
            float(np.mean([m["swing_up_time_s"] for m in per_trial_pcn if m["swing_up_time_s"] is not None]))
            if any(m["swing_up_time_s"] is not None for m in per_trial_pcn)
            else None
        ),
        "mean_abs_x": float(np.mean([m["mean_abs_x"] for m in per_trial_pcn])),
    }
    if mem_agent is not None:
        ev_16_mem = mem_agent.rollout_eval(s_16, num_steps=ev_steps)
        per_trial_mem = [
            compute_cartpole_metrics(ev_16_mem["states"][:, b, :], ev_16_mem["forces"][:, b], dt=phys.dt)
            for b in range(16)
        ]
        mem_16_summary = {
            "success_rate": float(np.mean([m["second_half_upright_fraction"] >= 0.8 for m in per_trial_mem])),
            "mean_second_half_cos": float(np.mean([m["second_half_mean_cos"] for m in per_trial_mem])),
            "mean_second_half_upright": float(np.mean([m["second_half_upright_fraction"] for m in per_trial_mem])),
        }
    else:
        mem_16_summary = None

    # Eval 3: Dead-bottom swing-up + two external impulse kicks (12s)
    kick_steps = int(round(12.0 / phys.dt))
    kicks = {int(round(5.4 / phys.dt)): 2.2, int(round(8.8 / phys.dt)): -2.4}
    ev_kick_pcn = agent.rollout_eval(s_bot, num_steps=kick_steps, kicks=kicks)
    m_kick_pcn = compute_cartpole_metrics(ev_kick_pcn["states"][:, 0, :], ev_kick_pcn["forces"][:, 0], dt=phys.dt)
    if mem_agent is not None:
        ev_kick_mem = mem_agent.rollout_eval(s_bot, num_steps=kick_steps, kicks=kicks)
        m_kick_mem = compute_cartpole_metrics(ev_kick_mem["states"][:, 0, :], ev_kick_mem["forces"][:, 0], dt=phys.dt)
    else:
        ev_kick_mem = None
        m_kick_mem = None

    # Probe hidden unobserved velocities (x_dot, d(sin)/dt, d(cos)/dt, theta_dot) + angle from x1, x2, x3.
    # Flatten trial-major (B, T, D) so split_frac=0.75 trains on 12 trials and evaluates on 4 unseen trials!
    burn = 15
    st_bt = np.transpose(ev_16_pcn["states"][burn:], (1, 0, 2)).reshape(-1, 4)
    sin_bt = np.sin(st_bt[:, 2])
    cos_bt = np.cos(st_bt[:, 2])
    td_bt = st_bt[:, 3]
    targets = np.column_stack(
        [st_bt[:, 0], st_bt[:, 1], sin_bt, cos_bt, td_bt * cos_bt, -td_bt * sin_bt, td_bt]
    )
    probe_names = (
        "x",
        "x_dot_hidden",
        "sin_theta",
        "cos_theta",
        "d_sin_dt_hidden",
        "d_cos_dt_hidden",
        "theta_dot_hidden",
    )
    layer_probes = {}
    for key in ("x1", "x2", "x3"):
        feats = np.transpose(ev_16_pcn[key][burn:], (1, 0, 2)).reshape(-1, ev_16_pcn[key].shape[-1])
        r2, _, _ = linear_state_probe(feats, targets, split_frac=0.75, reg=1.0)
        layer_probes[key] = {name: float(r2[j]) for j, name in enumerate(probe_names)}

    summary = {
        "head_params": sum(p.numel() for p in head.parameters()),
        "dead_bottom_pcn": m_bot_pcn,
        "dead_bottom_memoryless": m_bot_mem,
        "batch16_bottom_pcn": pcn_16_summary,
        "batch16_bottom_memoryless": mem_16_summary,
        "kick_recovery_pcn": m_kick_pcn,
        "kick_recovery_memoryless": m_kick_mem,
        "hidden_state_probes_r2": layer_probes,
        "final_train_stats": {
            "e1": float(hist["e1"][-20:].mean()),
            "e2": float(hist["e2"][-20:].mean()),
            "e3": float(hist["e3"][-20:].mean()),
            "ctrl_loss": float(hist["ctrl_loss"][-20:].mean()),
            "mem_ctrl_loss": None if mem_agent is None else float(hist["mem_ctrl_loss"][-20:].mean()),
        },
        "train_wall_seconds": train_seconds,
        "config": vars(args),
    }

    if not args.no_plot:
        plot_path = _plot_cartpole_results(
            hist, ev_kick_pcn, ev_kick_mem, kicks, phys.dt, out_dir / "cartpole_diagnostics.png"
        )
        summary["plot_path"] = str(plot_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
