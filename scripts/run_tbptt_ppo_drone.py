#!/usr/bin/env python3
"""Black-Box 2D Drone Control: Online Local TBPTT 3-Layer PCN World Model + 1-Step Clipped PPO (ZERO Diff-Sim!)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.drone import (
    DronePhysicsConfig,
    compute_drone_metrics,
    drone_position_obs,
    make_drone_eval_course,
    sample_drone_init,
    step_drone_rk4,
)
from neurons.bptt_free_control import GaussianActorCritic, PPOConfig, ppo_update
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.drone_control import (
    DroneControlHead,
    DronePCNAgent,
    DronePCNConfig,
    _sample_hover_excite,
)
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local TBPTT PCN World Model + Black-Box PPO on 2D Planar Drone")
    p.add_argument("--wm-windows", type=int, default=260, help="Local TBPTT world-model warmup windows (zero diff-sim)")
    p.add_argument("--motor-iters", type=int, default=480, help="PPO iterations on TBPTT PCN")
    p.add_argument("--wm-adapt-lr", type=float, default=2.5e-4, help="Slow online WM TBPTT lr during PPO (0 = frozen)")
    p.add_argument("--wm-adapt-frac", type=float, default=0.65, help="Fraction of PPO iters to anneal WM adapt lr -> 0")
    p.add_argument("--num-envs", type=int, default=64, help="Parallel environments for PPO")
    p.add_argument("--rollout-steps", type=int, default=160, help="Steps per rollout (dt=0.04 -> 6.4s)")
    p.add_argument("--motor-layer", type=int, default=0, help="0 = x1, -1 = x3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/drone_tbptt_ppo_adapt_x1")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def action_to_thrusts(raw_a: Tensor, phys: DronePhysicsConfig) -> Tensor:
    """Map normalized `[a_tot, a_diff]` in [-1, 1]^2 to hover-centered `[T_left, T_right]`."""
    a = torch.clamp(raw_a, -1.0, 1.0)
    a_tot = a[:, 0:1]
    a_diff = a[:, 1:2]
    t_l = phys.hover_thrust + 6.0 * a_tot - 4.0 * a_diff
    t_r = phys.hover_thrust + 6.0 * a_tot + 4.0 * a_diff
    return torch.clamp(torch.cat([t_l, t_r], dim=-1), 0.0, phys.max_thrust)


def drone_scalar_reward(st: Tensor, tgt_xy: Tensor, raw_a: Tensor, phys: DronePhysicsConfig) -> tuple[Tensor, Tensor]:
    """Dense bounded scalar reward + crash mask for 2D Drone tracking under hidden wind (ZERO diff-sim!)."""
    dist = torch.sqrt((st[:, 0] - tgt_xy[:, 0]) ** 2 + (st[:, 1] - tgt_xy[:, 1]) ** 2 + 1e-6)
    pos_rew = 0.75 * torch.exp(-0.65 * dist) + 0.55 * torch.exp(-2.2 * dist) - 0.12 * dist
    cos_t = torch.cos(st[:, 4])
    vx, vy, om = st[:, 2], st[:, 3], st[:, 5]
    a_c = torch.clamp(raw_a, -1.0, 1.0)

    upright_rew = 0.16 * cos_t
    flip_pen = 1.8 * F.relu(0.45 - cos_t)
    vel_pen = 0.010 * (vx**2 + vy**2) + 0.015 * (om**2)
    ctrl_pen = 0.008 * (a_c**2).sum(dim=-1)
    near_oob = ((st[:, 0].abs() > phys.x_limit - 0.20) | (st[:, 1].abs() > phys.y_limit - 0.20)).to(st.dtype)
    crashed = (st[:, 0].abs() > phys.x_limit + 0.25) | (st[:, 1].abs() > phys.y_limit + 0.25) | (cos_t < -0.15)
    rew = pos_rew + upright_rew - flip_pen - vel_pen - ctrl_pen - 0.8 * near_oob - 4.0 * crashed.to(st.dtype)
    return rew, crashed


def train_drone_tbptt_world_model(
    pcn: DeepHierarchicalPCNet,
    phys: DronePhysicsConfig,
    windows: int = 260,
    batch_size: int = 32,
    horizon_k: int = 28,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train 3-Layer Causal Efference-Copy PCN on 2D Drone via online Local TBPTT (ZERO diff-sim!)."""
    helper = DronePCNAgent(
        pcn,
        DroneControlHead(pcn.config.layer_dims[0] + 2, phys, hidden_dim=None),
        phys,
        DronePCNConfig(horizon_k=horizon_k, pcn_lrs=(lr, lr, lr), warmup_windows=windows + 10),
    )
    gen = torch.Generator().manual_seed(seed + 100)
    st_p = pcn.init_state(batch_size=batch_size)
    st_e, _, wind_xy = sample_drone_init(batch_size, phys, mode="mixed", generator=gen)

    hist = {
        "e1": np.empty(windows, dtype=np.float64),
        "e2": np.empty(windows, dtype=np.float64),
        "e3": np.empty(windows, dtype=np.float64),
    }
    L = pcn.num_levels
    for w in range(windows):
        wf = w / float(max(1, windows - 1))
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * wf)))
        for opt in helper.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        if w > 0 and w % 5 == 0:
            st_p = pcn.init_state(batch_size=batch_size)
            st_e, _, wind_xy = sample_drone_init(batch_size, phys, mode="mixed", generator=gen)
        elif w > 0 and w % 3 == 0:
            _, _, wind_xy = sample_drone_init(batch_size, phys, mode="mixed", generator=gen)

        amp_tot = (0.4 + 0.6 * torch.rand(batch_size, 1, generator=gen)) * 2.2
        amp_diff = (0.3 + 0.7 * torch.rand(batch_size, 1, generator=gen)) * 1.3
        omega_f = 1.2 + 2.6 * torch.rand(batch_size, 1, generator=gen)
        phi_f = 2.0 * math.pi * torch.rand(batch_size, 1, generator=gen)

        st_p = st_p.detach()
        pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        for k in range(horizon_k):
            # Step black-box Drone physics inside torch.no_grad() — ZERO simulator gradients!
            with torch.no_grad():
                obs = drone_position_obs(st_e, phys)
                thrusts = _sample_hover_excite(st_e, k, amp_tot, amp_diff, omega_f, phi_f, phys)
                st_e = step_drone_rk4(st_e, thrusts, wind_xy, phys)
                obs_next = drone_position_obs(st_e, phys)

            posts = helper._causal_assimilate(st_p, obs, detach_interlayer=True, observed=True)
            st_p, preds, tgts = helper._causal_evolve(st_p, posts, thrusts)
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


class _DronePPOAdapter(nn.Module):
    """Wraps a deterministic GaussianActorCritic to match DroneControlHead(z_cat) -> [T_left, T_right]."""

    def __init__(self, ac: GaussianActorCritic, phys: DronePhysicsConfig) -> None:
        super().__init__()
        self.ac = ac
        self.phys = phys

    def forward(self, z_cat: Tensor) -> Tensor:
        return action_to_thrusts(self.ac.act_deterministic(z_cat), self.phys)


def _plot_drone_ppo(
    wm_hist: dict[str, np.ndarray],
    ppo_curve: list[float],
    ev_blind: dict[str, np.ndarray],
    targets_np: np.ndarray,
    blind_ranges_s: list[tuple[float, float]],
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), constrained_layout=True)

    w = np.arange(len(wm_hist["e1"]))
    ax = axes[0]
    ax.plot(w, wm_hist["e1"], color="#1f77b4", lw=1.6, label="e1 (Position + Attitude MSE)")
    ax.plot(w, wm_hist["e2"], color="#2ca02c", lw=1.6, label="e2 (L2 -> x1 MSE)")
    ax.plot(w, wm_hist["e3"], color="#9467bd", lw=1.6, label="e3 (L3 -> x2 MSE)")
    ax.set_yscale("log")
    ax.set_xlabel("Warmup Window (Online Local TBPTT, Zero Diff-Sim)")
    ax.set_ylabel("PCN MSE (log)")
    ax.set_title("Stage 1: Local TBPTT 3-Layer PCN World Model (2D Drone — Position & Attitude Only, Hidden Wind)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    ax = axes[1]
    ax.plot(np.arange(len(ppo_curve)), ppo_curve, color="#d62728", lw=1.8, label="Stage 2: Black-Box 1-Step PPO")
    ax.set_xlabel("PPO Iteration")
    ax.set_ylabel("Mean Step Reward")
    ax.set_title("Stage 2: Black-Box PPO on Frozen Local TBPTT 3-Layer PCN (Zero Differentiable Simulator)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)

    t = ev_blind["t"]
    d_pcn = np.linalg.norm(ev_blind["states"][:, 0, :2] - targets_np, axis=-1)
    ax = axes[2]
    ax.plot(t, d_pcn, color="#d62728", lw=2.1, label="TBPTT WM + PPO Dist (m)")
    for b0, b1 in blind_ranges_s:
        ax.axvspan(b0, b1, color="#ff7f0e", alpha=0.22, label="Zero-Shot 0.6s GPS Blackout" if b0 == blind_ranges_s[0][0] else None)
    ax.set_ylim(0.0, min(3.5, max(1.8, float(np.percentile(d_pcn, 98)) * 1.4)))
    ax.set_xlabel("Flight Time (s) — 4 Waypoints + Hidden Switching Wind (±4.2 N) + Two 0.6s GPS Blackouts")
    ax.set_ylabel("Distance to Waypoint (m)")
    ax.set_title("Frozen Evaluation: Hidden Switching Wind & Zero-Shot GPS Blackouts (Zero Diff-Sim)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    phys = DronePhysicsConfig(dt=0.04, substeps=2)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=4,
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

    # === STAGE 1: Online Local TBPTT 3-Layer PCN World Model (ZERO diff-sim!) ===
    t0 = time.perf_counter()
    wm_hist = train_drone_tbptt_world_model(
        pcn, phys, windows=args.wm_windows, batch_size=32, horizon_k=28, lr=2.5e-3, seed=args.seed,
    )
    wm_wall = float(time.perf_counter() - t0)

    # === STAGE 2: 1-Step Clipped PPO + Slow Online WM Adaptation (ZERO diff-sim!) ===
    t1 = time.perf_counter()
    B = args.num_envs
    T = args.rollout_steps
    ac = GaussianActorCritic(in_dim=26, act_dim=2, hidden_dim=64, init_log_std=-0.55)
    ppo_cfg = PPOConfig(gamma=0.985, gae_lambda=0.95, lr=2.5e-3, epochs=4, minibatch_size=1024, ent_coef=0.0015)
    opt = torch.optim.Adam(ac.parameters(), lr=ppo_cfg.lr)

    helper = DronePCNAgent(
        pcn,
        _DronePPOAdapter(ac, phys),
        phys,
        DronePCNConfig(motor_layer=args.motor_layer, pcn_lrs=(args.wm_adapt_lr,) * 3),
    )
    adapt_iters = int(round(args.wm_adapt_frac * args.motor_iters)) if args.wm_adapt_lr > 0.0 else 0
    if adapt_iters == 0:
        for p in pcn.parameters():
            p.requires_grad_(False)

    obs_buf = torch.zeros(T, B, 26)
    act_buf = torch.zeros(T, B, 2)
    logp_buf = torch.zeros(T, B)
    rew_buf = torch.zeros(T, B)
    val_buf = torch.zeros(T, B)
    done_buf = torch.zeros(T, B)
    # Buffers of actual closed-loop flight trajectories for slow online WM adaptation
    raw_obs_buf = torch.zeros(T, B, 4)
    raw_obs_nxt_buf = torch.zeros(T, B, 4)
    thrust_buf = torch.zeros(T, B, 2)

    gen = torch.Generator().manual_seed(args.seed + 500)
    ppo_curve: list[float] = []
    wm_adapt_e1: list[float] = []
    u_hov = torch.full((B, 2), phys.hover_thrust)

    for it in range(args.motor_iters):
        frac = it / float(max(1, args.motor_iters - 1))
        lr_now = ppo_cfg.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        do_wm_adapt = (adapt_iters > 0) and (it < adapt_iters)
        if do_wm_adapt:
            a_frac = it / float(max(1, adapt_iters - 1))
            wm_lr_now = args.wm_adapt_lr * 0.5 * (1.0 + math.cos(math.pi * a_frac))
            for wopt in helper.pcn_opts:
                for pg in wopt.param_groups:
                    pg["lr"] = wm_lr_now
        elif it == adapt_iters and adapt_iters > 0:
            for p in pcn.parameters():
                p.requires_grad_(False)

        switch_t = int(torch.randint(T // 3, (2 * T) // 3, (1,), generator=gen).item())
        with torch.no_grad():
            se, tgt_xy, wind_xy = sample_drone_init(B, phys, mode="mixed", generator=gen)
            st_p = pcn.init_state(batch_size=B)
            # 4-step hover burn-in so PCN observes initial velocity & wind
            for _ in range(4):
                obs_b = drone_position_obs(se, phys)
                ps_b = helper._causal_assimilate(st_p, obs_b, detach_interlayer=True, observed=True)
                st_p, _, _ = helper._causal_evolve(st_p, ps_b, u_hov)
                se = step_drone_rk4(se, u_hov, wind_xy, phys)

            st_wm_snap = None
            wm_start = max(0, switch_t - 10)
            wm_k = 32
            for t in range(T):
                if t == wm_start and do_wm_adapt:
                    st_wm_snap = st_p.detach()
                # Switch waypoint and hidden wind mid-rollout!
                if t == switch_t:
                    _, tgt_xy, wind_xy = sample_drone_init(B, phys, mode="mixed", generator=gen)
                obs_pos = drone_position_obs(se, phys)
                ps = helper._causal_assimilate(st_p, obs_pos, detach_interlayer=True, observed=True)
                rel_tgt = helper._rel_target(obs_pos, tgt_xy)
                z_cat = torch.cat([ps[args.motor_layer], rel_tgt], dim=-1)

                raw_a, logp, val = ac.act_stochastic(z_cat)
                thrusts = action_to_thrusts(raw_a, phys)
                st_p, _, _ = helper._causal_evolve(st_p, ps, thrusts)
                se = step_drone_rk4(se, thrusts, wind_xy, phys)
                obs_nxt_clean = drone_position_obs(se, phys)
                rew, crashed = drone_scalar_reward(se, tgt_xy, raw_a, phys)

                obs_buf[t] = z_cat
                act_buf[t] = raw_a
                logp_buf[t] = logp
                rew_buf[t] = rew
                val_buf[t] = val
                done_buf[t] = crashed.to(rew.dtype)
                raw_obs_buf[t] = obs_pos
                raw_obs_nxt_buf[t] = obs_nxt_clean
                thrust_buf[t] = thrusts

                if crashed.any():
                    idx = torch.nonzero(crashed, as_tuple=False).squeeze(-1)
                    n_rst = int(idx.numel())
                    se_n, tgt_n, w_n = sample_drone_init(n_rst, phys, mode="mixed", generator=gen)
                    se[idx] = se_n
                    tgt_xy[idx] = tgt_n
                    wind_xy[idx] = w_n
                    st_zero = pcn.init_state(batch_size=n_rst)
                    for l_i in range(pcn.num_levels):
                        st_p.states[l_i][idx] = st_zero.states[l_i]

            obs_last = drone_position_obs(se, phys)
            ps_last = helper._causal_assimilate(st_p, obs_last, detach_interlayer=True, observed=True)
            z_last = torch.cat([ps_last[args.motor_layer], helper._rel_target(obs_last, tgt_xy)], dim=-1)
            _, last_v = ac.mean_and_value(z_last)

        # 1. Slow online Local TBPTT world-model update on actual closed-loop PPO flight (spanning wind switch!)
        if do_wm_adapt and st_wm_snap is not None and (wm_start + wm_k <= T):
            # Only use envs that didn't crash inside this K-step window so targets are strictly continuous
            alive = (done_buf[wm_start : wm_start + wm_k].sum(dim=0) == 0.0)
            if int(alive.sum().item()) >= 8:
                alive_idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)[:32]
                st_w = type(st_wm_snap)(
                    states=tuple(s[alive_idx].detach() for s in st_wm_snap.states),
                    histories=tuple(tuple(h[alive_idx].detach() for h in hl) for hl in st_wm_snap.histories),
                )
                L = pcn.num_levels
                pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
                for k_i in range(wm_k):
                    tk = wm_start + k_i
                    ps_w = helper._causal_assimilate(st_w, raw_obs_buf[tk, alive_idx], detach_interlayer=True, observed=True)
                    st_w, preds_w, tgts_w = helper._causal_evolve(st_w, ps_w, thrust_buf[tk, alive_idx])
                    pcn_bufs[0].append(F.mse_loss(preds_w[0], raw_obs_nxt_buf[tk, alive_idx]))
                    for l_i in range(1, L):
                        tgt_w = tgts_w[l_i]
                        assert tgt_w is not None
                        pcn_bufs[l_i].append(F.mse_loss(preds_w[l_i], tgt_w))
                for l_i in range(L):
                    loss_l = torch.stack(pcn_bufs[l_i]).mean()
                    if l_i == 0:
                        wm_adapt_e1.append(float(loss_l.detach().item()))
                    helper.pcn_opts[l_i].zero_grad(set_to_none=True)
                    loss_l.backward()
                    nn.utils.clip_grad_norm_(pcn.layer_parameters(l_i), 1.0)
                    helper.pcn_opts[l_i].step()

        # 2. 1-step clipped PPO motor update
        stats = ppo_update(ac, opt, obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, last_v, ppo_cfg)
        ppo_curve.append(stats["mean_reward"])
    motor_wall = float(time.perf_counter() - t1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        ckpt_path = Path(args.save_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "wm_algo": "tbptt",
                "motor_algo": "ppo",
                "motor_layer": args.motor_layer,
                "ac_state_dict": ac.state_dict(),
                "physics_config": phys.__dict__,
            },
            ckpt_path,
        )

    # === Exact Same Frozen Evaluation Suite as Full-BPTT Drone Benchmark! ===
    ev_steps = int(round(16.0 / phys.dt))
    tgts_np, winds_calm_np = make_drone_eval_course(ev_steps, phys.dt, include_wind=False)
    _, winds_gust_np = make_drone_eval_course(ev_steps, phys.dt, include_wind=True)
    tgts_t = torch.tensor(tgts_np)
    winds_calm_t = torch.tensor(winds_calm_np)
    winds_gust_t = torch.tensor(winds_gust_np)
    s0 = torch.zeros(1, 6)

    blind_ranges_s = [(5.2, 5.8), (10.0, 10.6)]
    blind_steps = set()
    for b0, b1 in blind_ranges_s:
        blind_steps.update(range(int(round(b0 / phys.dt)), int(round(b1 / phys.dt))))
    fault_step = int(round(6.0 / phys.dt))

    ev_calm = helper.rollout_eval(s0, tgts_t, winds_calm_t)
    ev_wind = helper.rollout_eval(s0, tgts_t, winds_gust_t)
    ev_blind = helper.rollout_eval(s0, tgts_t, winds_gust_t, blind_steps=blind_steps)
    ev_fault = helper.rollout_eval(s0, tgts_t, winds_gust_t, rotor_fault_from=fault_step, rotor_fault_scale=(1.0, 0.80))

    eval_res = {
        "calm_course": compute_drone_metrics(ev_calm["states"][:, 0], tgts_np, ev_calm["thrusts"][:, 0], phys),
        "hidden_wind_course": compute_drone_metrics(ev_wind["states"][:, 0], tgts_np, ev_wind["thrusts"][:, 0], phys),
        "wind_plus_gps_blackout": compute_drone_metrics(ev_blind["states"][:, 0], tgts_np, ev_blind["thrusts"][:, 0], phys),
        "wind_plus_rotor_fault": compute_drone_metrics(ev_fault["states"][:, 0], tgts_np, ev_fault["thrusts"][:, 0], phys),
    }

    # Hidden velocity & hidden wind probes across 16 unseen episodes
    pgen = torch.Generator().manual_seed(args.seed + 777)
    s16, t16, w16 = sample_drone_init(16, phys, mode="mixed", generator=pgen)
    p_steps = 150
    tgts_16 = t16.unsqueeze(0).expand(p_steps, -1, -1)
    winds_16 = w16.unsqueeze(0).expand(p_steps, -1, -1)
    ev16 = helper.rollout_eval(s16, tgts_16, winds_16)
    burn = 20
    st_bt = np.transpose(ev16["states"][burn:], (1, 0, 2)).reshape(-1, 6)
    w_bt = np.transpose(winds_16[burn:].numpy(), (1, 0, 2)).reshape(-1, 2)
    probe_tgts = np.column_stack([st_bt[:, 2], st_bt[:, 3], st_bt[:, 5], w_bt[:, 0], w_bt[:, 1]])
    probe_names = ("vx_hidden", "vy_hidden", "omega_hidden", "wind_x_hidden", "wind_y_hidden")
    layer_probes = {}
    for key in ("x1", "x2", "x3"):
        feats = np.transpose(ev16[key][burn:], (1, 0, 2)).reshape(-1, ev16[key].shape[-1])
        r2, _, _ = linear_state_probe(feats, probe_tgts, split_frac=0.75, reg=1.0)
        layer_probes[key] = {name: float(r2[j]) for j, name in enumerate(probe_names)}

    summary = {
        "wm_algo": f"tbptt (K=28 + slow online adapt lr={args.wm_adapt_lr:g}, zero diff-sim)",
        "motor_algo": "ppo (zero BPTT, zero diff-sim)",
        "pcn_eval": eval_res,
        "hidden_probes_r2": layer_probes,
        "final_wm_e1": float(wm_hist["e1"][-20:].mean()),
        "final_wm_adapt_e1": float(np.mean(wm_adapt_e1[-20:])) if wm_adapt_e1 else None,
        "final_ppo_reward": float(np.mean(ppo_curve[-20:])),
        "wm_wall_seconds": wm_wall,
        "motor_wall_seconds": motor_wall,
        "config": vars(args),
    }

    if not args.no_plot:
        plot_path = _plot_drone_ppo(
            wm_hist, ppo_curve, ev_blind, tgts_np, blind_ranges_s, out_dir / "drone_tbptt_ppo_diagnostics.png"
        )
        summary["plot_path"] = str(plot_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
