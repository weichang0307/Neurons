#!/usr/bin/env python3
"""Zero-GPS Goal-Directed Eagle Navigation on a Frozen Self-Supervised 3-Layer PCN Cognitive Map.

- The 3-Layer PCN is loaded from a purely self-supervised landscape-prediction checkpoint and
  kept 100% FROZEN (it NEVER saw GPS (x, y, θ) and NEVER saw the nest!).
- A tiny 1-step PPO policy reads ONLY the frozen PCN state (`x2` or `x1`, or raw `3x3x2` patch
  for the memoryless baseline) and outputs egocentric `[v_fwd, omega]` to fly to a hidden nest.
- Training spawns the Eagle ONLY in quadrants Q1, Q2, Q4 — holding out the far-opposite
  quadrant Q3 (`x < -0.35, y > +0.35`) and holding out ALL cloud cover for strict zero-shot tests!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.eagle_landscape import EagleLandscapeConfig, TopographicLandscape
from neurons.benchmarks.path_integration import step_unicycle_rk4
from neurons.bptt_free_control import GaussianActorCritic, PPOConfig, ppo_update
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig, DeepNetworkState
from neurons.integrators import integrate_step


def _causal_assimilate_eagle(
    pcn: DeepHierarchicalPCNet,
    st: DeepNetworkState,
    patch_t: Tensor,
    is_cloud: bool = False,
) -> list[Tensor]:
    posts: list[Tensor] = []
    for l_idx in range(pcn.num_levels):
        layer = pcn.layers[l_idx]
        if l_idx == 0:
            posts.append(st.states[0] if is_cloud else layer.assimilate(st.states[0], patch_t))
        else:
            posts.append(layer.assimilate(st.states[l_idx], posts[l_idx - 1]))
    return posts


def _causal_evolve_eagle(
    pcn: DeepHierarchicalPCNet,
    st: DeepNetworkState,
    posts: list[Tensor],
    vw_t: Tensor,
    dt: float,
) -> DeepNetworkState:
    L = pcn.num_levels
    top_priors: list[Tensor | None] = [
        pcn.layers[l_idx + 1].predict(posts[l_idx + 1]) for l_idx in range(L - 1)
    ] + [None]
    eff_l0 = torch.zeros(vw_t.shape[0], pcn.config.input_dim, device=vw_t.device, dtype=vw_t.dtype)
    eff_l0[:, :2] = vw_t
    nexts: list[Tensor] = []
    for l_idx in range(L):
        layer = pcn.layers[l_idx]
        vf = pcn._build_vf(l_idx, top_priors[l_idx])
        e_in = eff_l0 if l_idx == 0 else torch.zeros_like(posts[l_idx - 1])
        nexts.append(integrate_step(layer._integrator, vf, posts[l_idx], e_in, dt, pcn.config.max_sub_dt))
    return DeepNetworkState(states=tuple(nexts), histories=st.histories)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-GPS Eagle Navigation on Frozen Self-Supervised PCN")
    p.add_argument("--pcn-checkpoint", type=str, default="outputs/eagle_cloud_deck/ckpt.pt")
    p.add_argument("--obs-source", type=str, default="x2", choices=("x1", "x2", "x3", "x1x2", "raw_patch"))
    p.add_argument("--nest-x", type=float, default=0.85)
    p.add_argument("--nest-y", type=float, default=-0.75)
    p.add_argument("--ppo-iters", type=int, default=320)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=80, help="Steps per episode (dt=0.08 -> 6.4s)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/eagle_nav_x2")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def action_to_vw(raw_a: Tensor) -> Tensor:
    """Map normalized `a in [-1, 1]^2` strictly into Stage-1 soaring envelope: v in [0.25, 1.05], ω in [-2.6, 2.6]."""
    a = torch.clamp(raw_a, -1.0, 1.0)
    v = 0.65 + 0.40 * a[:, 0:1]
    om = 2.6 * a[:, 1:2]
    return torch.cat([v, om], dim=-1)


def sample_nav_starts(
    batch_size: int,
    arena_half: float,
    nest_xy: Tensor,
    mode: str,
    generator: torch.Generator,
) -> Tensor:
    """Sample starting `[x, y, theta]` poses:
    - `train_holdout_q3`: anywhere in [-1.35, 1.35]^2 EXCEPT held-out far-opposite quadrant Q3 (`x < -0.30, y > +0.30`),
      and at least 0.55 m away from the nest.
    - `eval_q3_novel`: strictly INSIDE the never-trained-from Quadrant Q3 (`x in [-1.35, -0.45], y in [+0.45, +1.35]`).
    - `eval_all`: uniform random starts across the whole map (>= 0.85 m from nest).
    """
    lim = arena_half * 0.84
    out = torch.empty(batch_size, 3, dtype=torch.float32)
    filled = 0
    while filled < batch_size:
        n_try = max(32, (batch_size - filled) * 3)
        if mode == "eval_q3_novel":
            x = -1.35 + torch.rand(n_try, generator=generator) * 0.90  # [-1.35, -0.45]
            y = 0.45 + torch.rand(n_try, generator=generator) * 0.90   # [+0.45, +1.35]
            ok = torch.ones(n_try, dtype=torch.bool)
        else:
            x = (torch.rand(n_try, generator=generator) * 2.0 - 1.0) * lim
            y = (torch.rand(n_try, generator=generator) * 2.0 - 1.0) * lim
            d = torch.sqrt((x - nest_xy[0]) ** 2 + (y - nest_xy[1]) ** 2)
            if mode == "train_holdout_q3":
                in_q3 = (x < -0.30) & (y > 0.30)
                ok = (~in_q3) & (d > 0.55)
            else:
                ok = d > 0.85
        idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        take = min(batch_size - filled, int(idx.numel()))
        if take > 0:
            sel = idx[:take]
            th = (torch.rand(take, generator=generator) * 2.0 - 1.0) * math.pi
            out[filled : filled + take, 0] = x[sel]
            out[filled : filled + take, 1] = y[sel]
            out[filled : filled + take, 2] = th
            filled += take
    return out


def extract_obs_feature(obs_source: str, patch_t: Tensor, posts: list[Tensor] | None) -> Tensor:
    if obs_source == "raw_patch":
        return patch_t
    assert posts is not None
    if obs_source == "x1":
        return posts[0]
    if obs_source == "x2":
        return posts[1]
    if obs_source == "x3":
        return posts[2]
    if obs_source == "x1x2":
        return torch.cat([posts[0], posts[1]], dim=-1)
    raise ValueError(obs_source)


@torch.no_grad()
def eval_navigation(
    pcn: DeepHierarchicalPCNet | None,
    ac: GaussianActorCritic,
    land: TopographicLandscape,
    obs_source: str,
    starts: Tensor,
    nest_xy: Tensor,
    steps: int,
    cloud_range: tuple[int, int] | None = None,
) -> dict:
    B = starts.shape[0]
    pose = starts.clone()
    st_p = pcn.init_state(batch_size=B) if pcn is not None else None
    traj = np.empty((steps + 1, B, 3), dtype=np.float32)
    traj[0] = pose.numpy()
    lim = land.cfg.arena_half * 0.98

    last_patch = land.render_egocentric_patch(pose)
    for t in range(steps):
        is_cloud = cloud_range is not None and (cloud_range[0] <= t < cloud_range[1])
        patch_t = land.render_egocentric_patch(pose)
        if not is_cloud:
            last_patch = patch_t

        if pcn is not None and st_p is not None:
            posts = _causal_assimilate_eagle(pcn, st_p, patch_t, is_cloud=is_cloud)
            z = extract_obs_feature(obs_source, patch_t, posts)
            vw = action_to_vw(ac.act_deterministic(z))
            st_p = _causal_evolve_eagle(pcn, st_p, posts, vw, land.cfg.dt)
        else:
            # Memoryless raw-patch baseline: sees zeros (or stale patch) under clouds!
            z = torch.zeros_like(patch_t) if is_cloud else patch_t
            vw = action_to_vw(ac.act_deterministic(z))

        pose = step_unicycle_rk4(pose, vw, land.cfg.dt)
        pose[:, 0] = torch.clamp(pose[:, 0], -lim, lim)
        pose[:, 1] = torch.clamp(pose[:, 1], -lim, lim)
        traj[t + 1] = pose.numpy()

    nest_np = nest_xy.numpy()[None, None, :]
    dists = np.linalg.norm(traj[:, :, :2] - nest_np, axis=-1)  # (steps+1, B)
    min_d = dists.min(axis=0)
    final_d = dists[-1]
    reached_035 = (min_d <= 0.35)
    stayed_045 = (dists[-15:].mean(axis=0) <= 0.45)

    # First arrival step (for trajectories that reached <= 0.35m)
    arr_times = []
    for b in range(B):
        hits = np.where(dists[:, b] <= 0.35)[0]
        if len(hits) > 0:
            arr_times.append(float(hits[0] * land.cfg.dt))

    return {
        "traj": traj,
        "dists": dists,
        "metrics": {
            "reach_rate_035m": float(reached_035.mean()),
            "stay_at_nest_rate_045m": float(stayed_045.mean()),
            "mean_final_dist_m": float(final_d.mean()),
            "median_final_dist_m": float(np.median(final_d)),
            "mean_min_dist_m": float(min_d.mean()),
            "mean_arrival_time_s": float(np.mean(arr_times)) if arr_times else None,
        },
    }


def _plot_nav(
    land: TopographicLandscape,
    nest_xy: np.ndarray,
    ppo_curve: list[float],
    ev_std: dict,
    ev_q3: dict,
    ev_cloud: dict,
    cloud_range: tuple[int, int],
    obs_source: str,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), constrained_layout=True)
    xs, ys, H = land.grid_map(res=120)
    lim = land.cfg.arena_half * 1.06

    # Panel 1: PPO Reward Curve
    ax = axes[0]
    ax.plot(ppo_curve, color="#dc2626", lw=1.8, label=f"Zero-GPS PPO on Frozen {obs_source}")
    ax.set_title(f"Stage 2: Zero-GPS Nest Navigation PPO ({obs_source})", fontweight="bold")
    ax.set_xlabel("PPO Iteration (Trained ONLY in Q1/Q2/Q4, Clear Skies)")
    ax.set_ylabel("Mean Step Reward")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)

    # Panel 2: Zero-Shot Novel Shortcuts from HELD-OUT Quadrant Q3!
    ax = axes[1]
    ax.contourf(xs, ys, H, levels=20, cmap="terrain", alpha=0.78)
    ax.add_patch(Rectangle((-1.45, 0.35), 1.15, 1.10, fc="#38bdf8", ec="#0284c7", alpha=0.22, lw=1.8, ls="--", label="Held-Out Q3 (NEVER spawned here!)"))
    for b in range(min(12, ev_q3["traj"].shape[1])):
        tr = ev_q3["traj"][:, b, :2]
        ax.plot(tr[:, 0], tr[:, 1], color="#111827", lw=1.5, alpha=0.75)
        ax.scatter([tr[0, 0]], [tr[0, 1]], s=28, c="#2563eb", zorder=6)
    ax.add_patch(Circle((nest_xy[0], nest_xy[1]), 0.35, fc="none", ec="#dc2626", lw=2.0, ls="--", zorder=8))
    ax.scatter([nest_xy[0]], [nest_xy[1]], s=130, marker="*", c="#dc2626", edgecolors="#fff", lw=1.0, zorder=9, label="Hidden Nest (Zero GPS)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    m_q3 = ev_q3["metrics"]
    ax.set_title(f"Novel Q3 Shortcuts: Reach={m_q3['reach_rate_035m']:.0%} | Final={m_q3['mean_final_dist_m']:.2f} m", fontweight="bold")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88)

    # Panel 3: Zero-Shot 20-Step Cloud-Bank Blind Navigation!
    ax = axes[2]
    ax.contourf(xs, ys, H, levels=20, cmap="terrain", alpha=0.78)
    c0, c1 = cloud_range
    for b in range(min(10, ev_cloud["traj"].shape[1])):
        tr = ev_cloud["traj"][:, b, :2]
        ax.plot(tr[:, 0], tr[:, 1], color="#111827", lw=1.5, alpha=0.72)
        ax.plot(tr[c0:c1, 0], tr[c0:c1, 1], color="#f97316", lw=3.0, alpha=0.85, label="20-Step Blind Cloud" if b == 0 else None)
        ax.scatter([tr[0, 0]], [tr[0, 1]], s=28, c="#16a34a", zorder=6)
    ax.add_patch(Circle((nest_xy[0], nest_xy[1]), 0.35, fc="none", ec="#dc2626", lw=2.0, ls="--", zorder=8))
    ax.scatter([nest_xy[0]], [nest_xy[1]], s=130, marker="*", c="#dc2626", edgecolors="#fff", lw=1.0, zorder=9, label="Hidden Nest")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    m_cl = ev_cloud["metrics"]
    ax.set_title(f"Zero-Shot Cloud Nav: Reach={m_cl['reach_rate_035m']:.0%} | Final={m_cl['mean_final_dist_m']:.2f} m", fontweight="bold")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt = torch.load(args.pcn_checkpoint, map_location="cpu")
    l_cfg = EagleLandscapeConfig(**ckpt["landscape_config"])
    land = TopographicLandscape(l_cfg)
    P2 = l_cfg.num_channels * l_cfg.patch_grid * l_cfg.patch_grid

    pcn: DeepHierarchicalPCNet | None = None
    if args.obs_source != "raw_patch":
        cfg_d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["pcn_config"].items()}
        pcn = DeepHierarchicalPCNet(DeepNetworkConfig(**cfg_d))
        pcn.load_state_dict(ckpt["pcn_state_dict"])
        # 100% FROZEN self-supervised PCN — ZERO task-reward gradients ever enter the PCN!
        for p in pcn.parameters():
            p.requires_grad_(False)
        D_l = pcn.config.layer_dims[0]
        in_dim = (2 * D_l) if args.obs_source == "x1x2" else D_l
    else:
        in_dim = P2

    nest_xy = torch.tensor([args.nest_x, args.nest_y], dtype=torch.float32)
    B, T = args.num_envs, args.rollout_steps
    lim = l_cfg.arena_half * 0.98

    ac = GaussianActorCritic(in_dim=in_dim, act_dim=2, hidden_dim=64, init_log_std=-0.35)
    ppo_cfg = PPOConfig(gamma=0.98, gae_lambda=0.95, lr=2.5e-3, epochs=4, minibatch_size=1024, ent_coef=0.002)
    opt = torch.optim.Adam(ac.parameters(), lr=ppo_cfg.lr)

    obs_buf = torch.zeros(T, B, in_dim)
    act_buf = torch.zeros(T, B, 2)
    logp_buf = torch.zeros(T, B)
    rew_buf = torch.zeros(T, B)
    val_buf = torch.zeros(T, B)
    done_buf = torch.zeros(T, B)

    gen = torch.Generator().manual_seed(args.seed + 500)
    ppo_curve: list[float] = []
    t0 = time.perf_counter()

    for it in range(args.ppo_iters):
        frac = it / float(max(1, args.ppo_iters - 1))
        lr_now = ppo_cfg.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        with torch.no_grad():
            pose = sample_nav_starts(B, l_cfg.arena_half, nest_xy, mode="train_holdout_q3", generator=gen)
            st_p = pcn.init_state(batch_size=B) if pcn is not None else None
            prev_dist = torch.sqrt((pose[:, 0] - nest_xy[0]) ** 2 + (pose[:, 1] - nest_xy[1]) ** 2 + 1e-6)

            for t in range(T):
                patch_t = land.render_egocentric_patch(pose)
                posts = _causal_assimilate_eagle(pcn, st_p, patch_t, is_cloud=False) if (pcn is not None and st_p is not None) else None
                z = extract_obs_feature(args.obs_source, patch_t, posts)

                raw_a, logp, val = ac.act_stochastic(z)
                vw = action_to_vw(raw_a)
                if pcn is not None and st_p is not None and posts is not None:
                    st_p = _causal_evolve_eagle(pcn, st_p, posts, vw, l_cfg.dt)

                pose = step_unicycle_rk4(pose, vw, l_cfg.dt)
                oob = ((pose[:, 0].abs() > lim) | (pose[:, 1].abs() > lim)).to(pose.dtype)
                pose[:, 0] = torch.clamp(pose[:, 0], -lim, lim)
                pose[:, 1] = torch.clamp(pose[:, 1], -lim, lim)

                dist = torch.sqrt((pose[:, 0] - nest_xy[0]) ** 2 + (pose[:, 1] - nest_xy[1]) ** 2 + 1e-6)
                progress = 2.5 * (prev_dist - dist)
                prox = 0.6 * torch.exp(-1.2 * dist) + 1.0 * torch.exp(-4.0 * dist)
                arrived = (dist <= 0.25).to(pose.dtype)
                a_c = torch.clamp(raw_a, -1.0, 1.0)
                rew = progress + prox + 1.2 * arrived - 0.01 * (a_c[:, 1] ** 2) - 0.8 * oob
                prev_dist = dist

                obs_buf[t] = z
                act_buf[t] = raw_a
                logp_buf[t] = logp
                rew_buf[t] = rew
                val_buf[t] = val
                done_buf[t] = 0.0

            # Bootstrap value at T
            patch_last = land.render_egocentric_patch(pose)
            posts_l = _causal_assimilate_eagle(pcn, st_p, patch_last, is_cloud=False) if (pcn is not None and st_p is not None) else None
            z_last = extract_obs_feature(args.obs_source, patch_last, posts_l)
            _, last_v = ac.mean_and_value(z_last)

        stats = ppo_update(ac, opt, obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, last_v, ppo_cfg)
        ppo_curve.append(stats["mean_reward"])
    train_wall = float(time.perf_counter() - t0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        cp = Path(args.save_checkpoint)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_checkpoint": args.pcn_checkpoint,
                "obs_source": args.obs_source,
                "in_dim": in_dim,
                "nest_xy": [args.nest_x, args.nest_y],
                "ac_state_dict": ac.state_dict(),
            },
            cp,
        )

    # === FROZEN ZERO-SHOT EVALUATION SUITE (32 flights each!) ===
    ev_gen = torch.Generator().manual_seed(args.seed + 999)
    ev_steps = 90
    s_std = sample_nav_starts(32, l_cfg.arena_half, nest_xy, mode="eval_all", generator=ev_gen)
    s_q3 = sample_nav_starts(32, l_cfg.arena_half, nest_xy, mode="eval_q3_novel", generator=ev_gen)
    cloud_range = (14, 34)  # 20 blind steps (1.6s) right in the middle of flight!

    ev_std = eval_navigation(pcn, ac, land, args.obs_source, s_std, nest_xy, ev_steps, cloud_range=None)
    ev_q3 = eval_navigation(pcn, ac, land, args.obs_source, s_q3, nest_xy, ev_steps, cloud_range=None)
    ev_cloud = eval_navigation(pcn, ac, land, args.obs_source, s_std, nest_xy, ev_steps, cloud_range=cloud_range)
    ev_q3_cloud = eval_navigation(pcn, ac, land, args.obs_source, s_q3, nest_xy, ev_steps, cloud_range=cloud_range)

    summary = {
        "obs_source": args.obs_source,
        "pcn_frozen": pcn is not None,
        "nest_xy": [args.nest_x, args.nest_y],
        "train_wall_seconds": train_wall,
        "final_ppo_reward": float(np.mean(ppo_curve[-20:])),
        "eval_random_starts_clear": ev_std["metrics"],
        "eval_novel_Q3_shortcuts": ev_q3["metrics"],
        "eval_zero_shot_cloud_20steps": ev_cloud["metrics"],
        "eval_novel_Q3_plus_cloud": ev_q3_cloud["metrics"],
        "config": vars(args),
    }

    if not args.no_plot:
        plot_p = _plot_nav(
            land, nest_xy.numpy(), ppo_curve, ev_std, ev_q3, ev_cloud, cloud_range, args.obs_source, out_dir / "eagle_nav_diagnostics.png"
        )
        summary["plot_path"] = str(plot_p)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
