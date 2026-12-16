#!/usr/bin/env python3
"""2D Egocentric Path Integration & Landmark Loop Closure: 3-Layer PCN vs Leaky PCN vs 1-Layer Wide Neural ODE."""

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

from neurons.benchmarks.path_integration import (
    PathIntConfig,
    compute_path_integration_metrics,
    pose_to_obs,
    sample_foraging_batch,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig, DeepNetworkState
from neurons.dynamics import ContinuousLayer, MLPVectorField, ObservationUpdater, PredictorHead
from neurons.integrators import integrate_step


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D Egocentric Path Integration benchmark on 3-Layer PCN")
    p.add_argument("--train-windows", type=int, default=1400)
    p.add_argument("--train-steps", type=int, default=50, help="Final dark steps per training trajectory (dt=0.05 -> 2.5s)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/path_integration")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


class PathIntPCNRunner:
    """Wraps a 3-Layer DeepHierarchicalPCNet for egocentric `(v, omega)` path integration + sparse landmarks."""

    def __init__(self, leak: float = 0.0, lr: float = 3e-3) -> None:
        self.pcn = DeepHierarchicalPCNet(
            DeepNetworkConfig(
                input_dim=4,
                layer_dims=(24, 24, 24),
                hidden_dims=(64, 64, 64),
                dt_scales=(1.0, 1.0, 1.0),
                leaks=(leak, leak, leak),
                horizons=(1, 1, 1),
                max_sub_dt=None,
                top_down_mode="pred",
                top_down_strengths=(1.0, 1.0),
                observe_then_evolve=True,
            )
        )
        self.opts = [torch.optim.Adam(self.pcn.layer_parameters(l), lr=lr) for l in range(self.pcn.num_levels)]
        self.num_params = sum(p.numel() for p in self.pcn.parameters())

    def set_lr(self, lr: float) -> None:
        for opt in self.opts:
            for pg in opt.param_groups:
                pg["lr"] = lr

    def _step(
        self,
        st: DeepNetworkState,
        obs_t: Tensor | None,
        vw_t: Tensor,
        dt: float,
        observed_mask: Tensor | None = None,
    ) -> tuple[DeepNetworkState, list[Tensor], list[Tensor | None], list[Tensor]]:
        """One causal path-integration step:
        - L0 assimilates `obs_t` ONLY where `observed_mask` is 1 (dark steps skip external obs!).
        - L1, L2 always assimilate internally from the layer below so the 3-layer hierarchy stays coupled in the dark.
        - L0 evolves under egocentric `[v, omega, 0, 0]` + top-down prediction from L1.
        """
        L = self.pcn.num_levels
        posts: list[Tensor] = []
        for l_idx in range(L):
            layer = self.pcn.layers[l_idx]
            if l_idx == 0:
                if obs_t is None:
                    posts.append(st.states[0])
                elif observed_mask is None:
                    posts.append(layer.assimilate(st.states[0], obs_t))
                else:
                    # Per-sample mask (B, 1) so some trajectories can get a landmark flash while others stay dark
                    x_ass = layer.assimilate(st.states[0], obs_t)
                    posts.append(observed_mask * x_ass + (1.0 - observed_mask) * st.states[0])
            else:
                posts.append(layer.assimilate(st.states[l_idx], posts[l_idx - 1].detach()))

        top_priors: list[Tensor | None] = []
        with torch.no_grad():
            for l_idx in range(L - 1):
                top_priors.append(self.pcn.layers[l_idx + 1].predict(posts[l_idx + 1].detach()).detach())
            top_priors.append(None)

        eff_l0 = torch.cat([vw_t, torch.zeros_like(vw_t)], dim=-1)
        nexts: list[Tensor] = []
        preds: list[Tensor] = []
        tgts: list[Tensor | None] = []
        for l_idx in range(L):
            layer = self.pcn.layers[l_idx]
            vf = self.pcn._build_vf(l_idx, top_priors[l_idx])
            e_in = eff_l0 if l_idx == 0 else torch.zeros_like(posts[l_idx - 1])
            x_nxt = integrate_step(layer._integrator, vf, posts[l_idx], e_in, dt, self.pcn.config.max_sub_dt)
            nexts.append(x_nxt)
            preds.append(layer.predict(x_nxt))
            tgts.append(None if l_idx == 0 else nexts[l_idx - 1].detach())
        return DeepNetworkState(states=tuple(nexts), histories=st.histories), preds, tgts, posts

    def train_episode(
        self,
        poses: Tensor,
        vw: Tensor,
        cfg: PathIntConfig,
        landmark_step: Tensor | None = None,
    ) -> tuple[float, float, float]:
        """Train 1 dark trajectory window with strictly layer-local TBPTT (`e1, e2, e3`)."""
        T, B, _ = vw.shape
        obs_all = pose_to_obs(poses, cfg)  # (T+1, B, 4)
        st = self.pcn.init_state(batch_size=B, device=vw.device, dtype=vw.dtype)
        L = self.pcn.num_levels
        bufs: list[list[Tensor]] = [[] for _ in range(L)]

        for t in range(T):
            if t == 0:
                obs_t = obs_all[0]
                mask_t = None  # Anchor initial pose at t=0
            elif landmark_step is not None and bool((landmark_step == t).any().item()):
                obs_t = obs_all[t]
                mask_t = (landmark_step == t).to(vw.dtype).unsqueeze(-1)
            else:
                obs_t = None
                mask_t = None

            st, preds, tgts, _ = self._step(st, obs_t, vw[t], cfg.dt, observed_mask=mask_t)
            bufs[0].append(F.mse_loss(preds[0], obs_all[t + 1]))
            for l_idx in range(1, L):
                tgt = tgts[l_idx]
                assert tgt is not None
                bufs[l_idx].append(F.mse_loss(preds[l_idx], tgt))

        vals = []
        for l_idx in range(L):
            loss_l = torch.stack(bufs[l_idx]).mean()
            vals.append(float(loss_l.detach().item()))
            self.opts[l_idx].zero_grad(set_to_none=True)
            loss_l.backward()
            nn.utils.clip_grad_norm_(self.pcn.layer_parameters(l_idx), 1.0)
            self.opts[l_idx].step()
        return vals[0], vals[1], vals[2]

    @torch.no_grad()
    def rollout_eval(
        self,
        poses: Tensor,
        vw: Tensor,
        cfg: PathIntConfig,
        landmark_steps: set[int] | None = None,
        record_states: bool = False,
    ) -> dict[str, np.ndarray]:
        T, B, _ = vw.shape
        obs_all = pose_to_obs(poses, cfg)
        st = self.pcn.init_state(batch_size=B, device=vw.device, dtype=vw.dtype)
        preds_out = np.empty((T, B, 4), dtype=np.float32)
        states_out = (
            {k: np.empty((T, B, 24), dtype=np.float32) for k in ("x1", "x2", "x3")}
            if record_states
            else {}
        )
        for t in range(T):
            use_obs = (t == 0) or (landmark_steps is not None and t in landmark_steps)
            obs_t = obs_all[t] if use_obs else None
            st, preds, _, _ = self._step(st, obs_t, vw[t], cfg.dt, observed_mask=None)
            preds_out[t] = preds[0].cpu().numpy()
            if record_states:
                states_out["x1"][t] = st.states[0].cpu().numpy()
                states_out["x2"][t] = st.states[1].cpu().numpy()
                states_out["x3"][t] = st.states[2].cpu().numpy()
        out = {"pred_obs": preds_out}
        out.update(states_out)
        return out


class PathIntSingleLayerODERunner:
    """Parameter-matched 1-Layer Continuous Neural ODE baseline (`state_dim=48, hidden=128`)."""

    def __init__(self, state_dim: int = 48, hidden_dim: int = 128, leak: float = 0.0, lr: float = 3e-3) -> None:
        vf = MLPVectorField(
            state_dim=state_dim, input_dim=4, hidden_dim=hidden_dim, num_layers=2,
            activation="tanh", dt_scale=1.0, leak=leak, output_init_scale=0.1,
        )
        pred = PredictorHead(state_dim=state_dim, target_dim=4)
        obs_up = ObservationUpdater(
            state_dim=state_dim, input_dim=4, hidden_dim=hidden_dim, activation="tanh", output_init_scale=0.1,
        )
        self.layer = ContinuousLayer(vf, pred, integrator="rk4", max_sub_dt=None, obs_updater=obs_up)
        self.state_dim = state_dim
        self.opt = torch.optim.Adam(self.layer.parameters(), lr=lr)
        self.num_params = sum(p.numel() for p in self.layer.parameters())

    def set_lr(self, lr: float) -> None:
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    def train_episode(
        self,
        poses: Tensor,
        vw: Tensor,
        cfg: PathIntConfig,
        landmark_step: Tensor | None = None,
    ) -> float:
        T, B, _ = vw.shape
        obs_all = pose_to_obs(poses, cfg)
        z = torch.zeros(B, self.state_dim, device=vw.device, dtype=vw.dtype)
        losses: list[Tensor] = []
        for t in range(T):
            if t == 0:
                z = self.layer.assimilate(z, obs_all[0])
            elif landmark_step is not None and bool((landmark_step == t).any().item()):
                m = (landmark_step == t).to(vw.dtype).unsqueeze(-1)
                z = m * self.layer.assimilate(z, obs_all[t]) + (1.0 - m) * z
            eff = torch.cat([vw[t], torch.zeros_like(vw[t])], dim=-1)
            z = self.layer.step(z, eff, cfg.dt)
            losses.append(F.mse_loss(self.layer.predict(z), obs_all[t + 1]))
        loss = torch.stack(losses).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.layer.parameters(), 1.0)
        self.opt.step()
        return float(loss.detach().item())

    @torch.no_grad()
    def rollout_eval(
        self,
        poses: Tensor,
        vw: Tensor,
        cfg: PathIntConfig,
        landmark_steps: set[int] | None = None,
    ) -> dict[str, np.ndarray]:
        T, B, _ = vw.shape
        obs_all = pose_to_obs(poses, cfg)
        z = torch.zeros(B, self.state_dim, device=vw.device, dtype=vw.dtype)
        preds_out = np.empty((T, B, 4), dtype=np.float32)
        for t in range(T):
            if (t == 0) or (landmark_steps is not None and t in landmark_steps):
                z = self.layer.assimilate(z, obs_all[t])
            eff = torch.cat([vw[t], torch.zeros_like(vw[t])], dim=-1)
            z = self.layer.step(z, eff, cfg.dt)
            preds_out[t] = self.layer.predict(z).cpu().numpy()
        return {"pred_obs": preds_out}


def _compute_spatial_rate_maps(
    xy: np.ndarray, acts: np.ndarray, arena_half: float, bins: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Bin 2D arena positions `(N, 2)` and neural activations `(N, D)` -> `(D, bins, bins)` mean maps + spatial R^2."""
    D = acts.shape[-1]
    edges = np.linspace(-arena_half, arena_half, bins + 1)
    ix = np.clip(np.digitize(xy[:, 0], edges) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(xy[:, 1], edges) - 1, 0, bins - 1)
    counts = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(counts, (iy, ix), 1.0)

    maps = np.zeros((D, bins, bins), dtype=np.float64)
    scores = np.zeros(D, dtype=np.float64)
    valid = counts > 0
    for d in range(D):
        sums = np.zeros((bins, bins), dtype=np.float64)
        np.add.at(sums, (iy, ix), acts[:, d])
        m = np.where(valid, sums / np.maximum(1.0, counts), np.nan)
        maps[d] = m
        # Fraction of variance explained purely by 2D (x, y) spatial location (spatial tuning score!)
        pred_d = np.where(counts[iy, ix] > 0, sums[iy, ix] / np.maximum(1.0, counts[iy, ix]), 0.0)
        var_tot = float(np.var(acts[:, d])) + 1e-8
        var_res = float(np.mean((acts[:, d] - pred_d) ** 2))
        scores[d] = max(0.0, 1.0 - var_res / var_tot)
    return maps, scores


def _plot_diagnostics(
    hist: dict[str, list[float]],
    poses_200: np.ndarray,
    preds_200: dict[str, np.ndarray],
    poses_lc: np.ndarray,
    preds_lc: dict[str, np.ndarray],
    lc_step: int,
    maps_x1: np.ndarray,
    scores_x1: np.ndarray,
    maps_x3: np.ndarray,
    scores_x3: np.ndarray,
    cfg: PathIntConfig,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15.5, 11.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1.05, 0.95])

    # Panel A (top-left, 2 cols): 2D Trajectory in 100% Darkness (Zero-Shot 4x = 200 steps!)
    ax_traj = fig.add_subplot(gs[0, :2])
    b_idx = 0
    tx, ty = poses_200[1:, b_idx, 0], poses_200[1:, b_idx, 1]
    ax_traj.plot(tx, ty, color="#111827", lw=2.4, label="Ground Truth (200 blind steps = 4× train!)")
    colors = {"pcn_3L_noleak": "#dc2626", "pcn_3L_leak02": "#f59e0b", "ode_1L_noleak": "#2563eb"}
    labels = {
        "pcn_3L_noleak": "3-Layer PCN (leak=0.0)",
        "pcn_3L_leak02": "3-Layer PCN (leak=0.2)",
        "ode_1L_noleak": "1-Layer Wide ODE (leak=0.0)",
    }
    for k in ("pcn_3L_noleak", "ode_1L_noleak", "pcn_3L_leak02"):
        px = preds_200[k][:, b_idx, 0] * cfg.arena_half
        py = preds_200[k][:, b_idx, 1] * cfg.arena_half
        ax_traj.plot(px, py, color=colors[k], lw=1.8, ls="--" if k != "pcn_3L_noleak" else "-", alpha=0.9, label=labels[k])
    ax_traj.scatter([poses_200[0, b_idx, 0]], [poses_200[0, b_idx, 1]], s=90, c="#16a34a", zorder=10, label="Start Anchor (t=0 ONLY)")
    ax_traj.set_xlim(-cfg.arena_half * 1.1, cfg.arena_half * 1.1)
    ax_traj.set_ylim(-cfg.arena_half * 1.1, cfg.arena_half * 1.1)
    ax_traj.set_aspect("equal")
    ax_traj.set_title("Zero-Shot 4× Dark Path Integration (200 Steps = 10s, NO GPS!)", fontweight="bold")
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.grid(True, alpha=0.25)
    ax_traj.legend(loc="upper right", fontsize=8.2)

    # Panel B (top-right, 2 cols): Training Loss Curve
    ax_loss = fig.add_subplot(gs[0, 2:])
    for k in ("pcn_3L_noleak", "ode_1L_noleak", "pcn_3L_leak02"):
        ax_loss.plot(hist[k], color=colors[k], lw=1.6, label=labels[k])
    ax_loss.set_yscale("log")
    ax_loss.set_title("Training Pose MSE (50-Step Dark Trajectories, Egocentric [v, ω] Only)", fontweight="bold")
    ax_loss.set_xlabel("Training Window")
    ax_loss.set_ylabel("MSE (log)")
    ax_loss.grid(True, alpha=0.25)
    ax_loss.legend(loc="upper right", fontsize=8.5)

    # Panel C (middle-left, 2 cols): Drift vs Time across 200 blind steps (64 unseen trials)
    ax_drift = fig.add_subplot(gs[1, :2])
    t_axis = np.arange(1, poses_200.shape[0]) * cfg.dt
    for k in ("pcn_3L_noleak", "ode_1L_noleak", "pcn_3L_leak02"):
        p_xy = preds_200[k][..., :2] * cfg.arena_half
        err_t = np.linalg.norm(poses_200[1:, :, :2] - p_xy, axis=-1).mean(axis=1)
        ax_drift.plot(t_axis, err_t, color=colors[k], lw=2.0, label=labels[k])
    ax_drift.axvline(50 * cfg.dt, color="#6b7280", ls=":", lw=1.3, label="Train Horizon (2.5s)")
    ax_drift.set_title("Accumulated Dark Drift Over Time (Mean over 64 Unseen Trajectories)", fontweight="bold")
    ax_drift.set_xlabel("Time in Total Darkness (s)")
    ax_drift.set_ylabel("Position Error (m)")
    ax_drift.grid(True, alpha=0.25)
    ax_drift.legend(loc="upper left", fontsize=8.5)

    # Panel D (middle-right, 2 cols): Landmark Loop Closure (1-frame glimpse at t=150)
    ax_lc = fig.add_subplot(gs[1, 2:])
    t_lc = np.arange(1, poses_lc.shape[0]) * cfg.dt
    for k in ("pcn_3L_noleak", "ode_1L_noleak", "pcn_3L_leak02"):
        p_xy = preds_lc[k][..., :2] * cfg.arena_half
        err_t = np.linalg.norm(poses_lc[1:, :, :2] - p_xy, axis=-1).mean(axis=1)
        ax_lc.plot(t_lc, err_t, color=colors[k], lw=2.0, label=labels[k])
    ax_lc.axvline(lc_step * cfg.dt, color="#16a34a", ls="--", lw=1.8, label=f"1-Frame Landmark Flash (t={lc_step*cfg.dt:.1f}s)")
    ax_lc.set_title("Landmark Loop Closure: 150 Blind Steps → 1-Frame Glimpse → 100 Blind Steps", fontweight="bold")
    ax_lc.set_xlabel("Time (s)")
    ax_lc.set_ylabel("Position Error (m)")
    ax_lc.grid(True, alpha=0.25)
    ax_lc.legend(loc="upper left", fontsize=8.5)

    # Panel E (bottom row, 4 cols): Top Emergent 2D Spatial Tuning Maps in x1 & x3 (in total darkness!)
    top_x1 = np.argsort(scores_x1)[::-1][:2]
    top_x3 = np.argsort(scores_x3)[::-1][:2]
    panels = [
        ("x1", top_x1[0], maps_x1[top_x1[0]], scores_x1[top_x1[0]]),
        ("x1", top_x1[1], maps_x1[top_x1[1]], scores_x1[top_x1[1]]),
        ("x3", top_x3[0], maps_x3[top_x3[0]], scores_x3[top_x3[0]]),
        ("x3", top_x3[1], maps_x3[top_x3[1]], scores_x3[top_x3[1]]),
    ]
    for c_i, (lname, uid, mp, sc) in enumerate(panels):
        ax_m = fig.add_subplot(gs[2, c_i])
        im = ax_m.imshow(mp, origin="lower", cmap="viridis", extent=[-cfg.arena_half, cfg.arena_half, -cfg.arena_half, cfg.arena_half])
        ax_m.set_title(f"{lname}[{uid}] Dark Map (R²={sc:.2f})", fontsize=9.0, fontweight="bold")
        ax_m.set_xlabel("x (m)", fontsize=8.5)
        ax_m.set_ylabel("y (m)", fontsize=8.5)
        fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = PathIntConfig(arena_half=1.5, dt=0.05)

    pcn_noleak = PathIntPCNRunner(leak=0.0, lr=args.lr)
    pcn_leak02 = PathIntPCNRunner(leak=0.2, lr=args.lr)
    ode_noleak = PathIntSingleLayerODERunner(state_dim=48, hidden_dim=128, leak=0.0, lr=args.lr)

    gen = torch.Generator().manual_seed(args.seed + 100)
    hist: dict[str, list[float]] = {"pcn_3L_noleak": [], "pcn_3L_leak02": [], "ode_1L_noleak": []}

    t0 = time.perf_counter()
    for w in range(args.train_windows):
        frac = w / float(max(1, args.train_windows - 1))
        # Horizon curriculum: short (16) -> medium (32) -> full (50) dark runs so all models cross
        # the nonlinear ring-attractor grokking transition rapidly and converge cleanly!
        if frac < 0.20:
            cur_steps = max(12, args.train_steps // 3)
        elif frac < 0.45:
            cur_steps = max(20, (2 * args.train_steps) // 3)
        else:
            cur_steps = args.train_steps
        lr_now = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        pcn_noleak.set_lr(lr_now)
        pcn_leak02.set_lr(lr_now)
        ode_noleak.set_lr(lr_now)

        poses, vw = sample_foraging_batch(args.batch_size, cur_steps, cfg=cfg, generator=gen)
        # 25% of training trajectories receive 1 random mid-run landmark flash so obs_updater learns loop closure!
        lm_step = torch.full((args.batch_size,), -1, dtype=torch.long)
        n_lm = max(1, args.batch_size // 4)
        lo_lm = max(4, cur_steps // 3)
        hi_lm = max(lo_lm + 1, cur_steps - max(4, cur_steps // 5))
        lm_step[:n_lm] = torch.randint(lo_lm, hi_lm, (n_lm,), generator=gen)

        e1_nl, _, _ = pcn_noleak.train_episode(poses, vw, cfg, landmark_step=lm_step)
        e1_lk, _, _ = pcn_leak02.train_episode(poses, vw, cfg, landmark_step=lm_step)
        e1_od = ode_noleak.train_episode(poses, vw, cfg, landmark_step=lm_step)

        hist["pcn_3L_noleak"].append(e1_nl)
        hist["pcn_3L_leak02"].append(e1_lk)
        hist["ode_1L_noleak"].append(e1_od)
    wall = float(time.perf_counter() - t0)

    # === Frozen Evaluation Suite (64 unseen trajectories across 50, 100, 200, 400 blind steps!) ===
    eval_gen = torch.Generator().manual_seed(args.seed + 999)
    poses_400, vw_400 = sample_foraging_batch(64, 400, cfg=cfg, generator=eval_gen)
    poses_400_np = poses_400.numpy()

    models = {
        "pcn_3L_noleak": pcn_noleak,
        "pcn_3L_leak02": pcn_leak02,
        "ode_1L_noleak": ode_noleak,
    }
    eval_dark: dict[str, dict[str, dict[str, float]]] = {}
    preds_400_all: dict[str, np.ndarray] = {}
    pcn_noleak_states: dict[str, np.ndarray] = {}

    for name, mdl in models.items():
        if name in ("pcn_3L_noleak", "pcn_3L_leak02"):
            ev = mdl.rollout_eval(poses_400, vw_400, cfg, landmark_steps=None, record_states=True)
            pcn_noleak_states[name] = {"x1": ev["x1"], "x2": ev["x2"], "x3": ev["x3"]}
        else:
            ev = mdl.rollout_eval(poses_400, vw_400, cfg, landmark_steps=None)
        p_all = ev["pred_obs"]
        preds_400_all[name] = p_all
        eval_dark[name] = {}
        for horizon in (50, 100, 200, 400):
            eval_dark[name][f"blind_{horizon}_steps"] = compute_path_integration_metrics(
                poses_400_np[1 : horizon + 1], p_all[:horizon], cfg
            )

    # Pick whichever 3-Layer PCN has lower 200-step dark error for spatial map visualization
    best_pcn_key = (
        "pcn_3L_noleak"
        if eval_dark["pcn_3L_noleak"]["blind_200_steps"]["mean_pos_err_m"]
        <= eval_dark["pcn_3L_leak02"]["blind_200_steps"]["mean_pos_err_m"]
        else "pcn_3L_leak02"
    )
    best_states = pcn_noleak_states[best_pcn_key]

    # === Landmark Loop Closure Test: 250 steps blind with 1-frame landmark flash at t=150 ===
    lc_step = 150
    poses_lc, vw_lc = poses_400[:251], vw_400[:250]
    poses_lc_np = poses_lc.numpy()
    preds_lc_all: dict[str, np.ndarray] = {}
    eval_lc: dict[str, dict[str, float]] = {}
    for name, mdl in models.items():
        ev_lc = mdl.rollout_eval(poses_lc, vw_lc, cfg, landmark_steps={lc_step})
        p_lc = ev_lc["pred_obs"]
        preds_lc_all[name] = p_lc
        err_t = np.linalg.norm(poses_lc_np[1:, :, :2] - p_lc[..., :2] * cfg.arena_half, axis=-1).mean(axis=1)
        eval_lc[name] = {
            "err_before_flash_t149_m": float(err_t[lc_step - 1]),
            "err_after_flash_t151_m": float(err_t[lc_step + 1]),
            "err_drop_pct": float(100.0 * (1.0 - err_t[lc_step + 1] / max(1e-6, err_t[lc_step - 1]))),
            "err_100steps_later_t250_m": float(err_t[-1]),
        }

    # === Spatial Tuning Maps on Dark 200-step Trajectories (best 3-Layer PCN) ===
    xy_flat = poses_400_np[1:201, :, :2].reshape(-1, 2)
    maps_x1, scores_x1 = _compute_spatial_rate_maps(xy_flat, best_states["x1"][:200].reshape(-1, 24), cfg.arena_half)
    maps_x2, scores_x2 = _compute_spatial_rate_maps(xy_flat, best_states["x2"][:200].reshape(-1, 24), cfg.arena_half)
    maps_x3, scores_x3 = _compute_spatial_rate_maps(xy_flat, best_states["x3"][:200].reshape(-1, 24), cfg.arena_half)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "params": {k: m.num_params for k, m in models.items()},
        "train_wall_seconds": wall,
        "final_train_mse": {k: float(np.mean(v[-20:])) for k, v in hist.items()},
        "dark_path_integration": eval_dark,
        "landmark_loop_closure": eval_lc,
        "dark_spatial_tuning_r2": {
            "x1_top3": [float(v) for v in np.sort(scores_x1)[::-1][:3]],
            "x2_top3": [float(v) for v in np.sort(scores_x2)[::-1][:3]],
            "x3_top3": [float(v) for v in np.sort(scores_x3)[::-1][:3]],
            "x1_mean": float(scores_x1.mean()),
            "x2_mean": float(scores_x2.mean()),
            "x3_mean": float(scores_x3.mean()),
        },
        "config": vars(args),
    }

    if not args.no_plot:
        plot_p = _plot_diagnostics(
            hist,
            poses_400_np[:201],
            {k: v[:200] for k, v in preds_400_all.items()},
            poses_lc_np,
            preds_lc_all,
            lc_step,
            maps_x1,
            scores_x1,
            maps_x3,
            scores_x3,
            cfg,
            out_dir / "path_integration_diagnostics.png",
        )
        summary["plot_path"] = str(plot_p)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
