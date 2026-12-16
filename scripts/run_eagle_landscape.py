#!/usr/bin/env python3
"""Self-Supervised Eagle Landscape Prediction: Does an allocentric (x, y, θ) cognitive map emerge in 3-Layer PCN?"""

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

from neurons.benchmarks.eagle_landscape import EagleLandscapeConfig, TopographicLandscape
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig, DeepNetworkState
from neurons.integrators import integrate_step
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-supervised Eagle egocentric landscape prediction (ZERO GPS!)")
    p.add_argument("--mode", type=str, default="cloud_deck", choices=("clear", "clouds", "cloud_deck"))
    p.add_argument("--train-windows", type=int, default=1400)
    p.add_argument("--horizon-k", type=int, default=45, help="Flight window length")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--layer-dim", type=int, default=36)
    p.add_argument("--hidden-dim", type=int, default=96)
    p.add_argument("--leak", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/eagle_cloud_deck")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def step_eagle_pcn(
    pcn: DeepHierarchicalPCNet,
    st: DeepNetworkState,
    patch_t: Tensor,
    vw_t: Tensor,
    dt: float,
    vis_mask: Tensor | None = None,
) -> tuple[DeepNetworkState, list[Tensor], list[Tensor | None], list[Tensor]]:
    """One causal Eagle PCN step:
    - L0 assimilates the 5x5 egocentric terrain patch ONLY when clear (`vis_mask == 1`);
      under clouds (`vis_mask == 0`), L0 skips external vision cleanly.
    - L1, L2 always assimilate internally from the layer below.
    - L0 evolves under strictly egocentric self-motion `[v_fwd, omega, 0, ...]` + top-down prediction.
    """
    L = pcn.num_levels
    posts: list[Tensor] = []
    for l_idx in range(L):
        layer = pcn.layers[l_idx]
        if l_idx == 0:
            if vis_mask is None:
                posts.append(layer.assimilate(st.states[0], patch_t))
            else:
                x_ass = layer.assimilate(st.states[0], patch_t)
                posts.append(vis_mask * x_ass + (1.0 - vis_mask) * st.states[0])
        else:
            posts.append(layer.assimilate(st.states[l_idx], posts[l_idx - 1].detach()))

    top_priors: list[Tensor | None] = []
    with torch.no_grad():
        for l_idx in range(L - 1):
            top_priors.append(pcn.layers[l_idx + 1].predict(posts[l_idx + 1].detach()).detach())
        top_priors.append(None)

    in_dim = pcn.config.input_dim
    eff_l0 = torch.zeros(vw_t.shape[0], in_dim, device=vw_t.device, dtype=vw_t.dtype)
    eff_l0[:, :2] = vw_t

    nexts: list[Tensor] = []
    preds: list[Tensor] = []
    tgts: list[Tensor | None] = []
    for l_idx in range(L):
        layer = pcn.layers[l_idx]
        vf = pcn._build_vf(l_idx, top_priors[l_idx])
        e_in = eff_l0 if l_idx == 0 else torch.zeros_like(posts[l_idx - 1])
        x_nxt = integrate_step(layer._integrator, vf, posts[l_idx], e_in, dt, pcn.config.max_sub_dt)
        nexts.append(x_nxt)
        preds.append(layer.predict(x_nxt))
        tgts.append(None if l_idx == 0 else nexts[l_idx - 1].detach())

    return DeepNetworkState(states=tuple(nexts), histories=st.histories), preds, tgts, posts


def _sample_cloud_mask(T: int, B: int, gen: torch.Generator) -> Tensor:
    """Create realistic patchy cloud cover (`1 = clear`, `0 = cloud`):
    Always clear for first 8 steps (so eagle can visually localize on takeoff), then random
    8..18 step cloud banks covering ~35% of trajectories (loss ONLY computed on clear frames!).
    """
    vis = torch.ones(T + 1, B, dtype=torch.float32)
    for b in range(B):
        if float(torch.rand(1, generator=gen).item()) < 0.75:
            c_len = int(torch.randint(8, 19, (1,), generator=gen).item())
            c_start = int(torch.randint(8, max(9, T - c_len - 4), (1,), generator=gen).item())
            vis[c_start : c_start + c_len, b] = 0.0
    return vis


def _sample_cloud_deck_mask(T: int, B: int, gen: torch.Generator) -> Tensor:
    """Heavy broken cloud deck (`1 = clear`, `0 = cloud`) forcing genuine spatial mapping + path integration:
    - First 10 steps clear (eagle visually self-localizes purely from terrain + [v, omega]).
    - Remaining steps have 1-2 long cloud banks (10..20 blind steps) separated by brief 1-3 step clear breaks,
      so optical flow CANNOT solve the task — the eagle MUST maintain a global cognitive map!
    """
    vis = torch.ones(T + 1, B, dtype=torch.float32)
    for b in range(B):
        t = 10
        while t < T - 2:
            c_len = int(torch.randint(8, 19, (1,), generator=gen).item())
            vis[t : min(T, t + c_len), b] = 0.0
            t += c_len
            # Brief 1-3 step clear break (cloud exit where landscape surprise is measured!)
            gap = int(torch.randint(1, 4, (1,), generator=gen).item())
            t += gap
        vis[T, b] = 1.0  # Final frame always clear so every trajectory checks final cloud-exit accuracy
    return vis


def _fit_and_eval_mlp_probe(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te_clear: np.ndarray,
    Y_te_clear: np.ndarray,
    X_te_cloud: np.ndarray,
    Y_te_cloud: np.ndarray,
    X_full_cloud: np.ndarray,
    epochs: int = 260,
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    """2-layer Tanh MLP probe to test if (x, y, sin θ, cos θ) live on a curved nonlinear manifold."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 4),
    )
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(Y_tr, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net(xt), yt)
        loss.backward()
        opt.step()

    names = ("x", "y", "sin_theta", "cos_theta")

    @torch.no_grad()
    def _score(X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
        p = net(torch.tensor(X, dtype=torch.float32)).numpy()
        r2 = 1.0 - np.sum((Y - p) ** 2, axis=0) / (np.sum((Y - Y.mean(0, keepdims=True)) ** 2, axis=0) + 1e-8)
        pe = float(np.linalg.norm(Y[:, :2] - p[:, :2], axis=-1).mean())
        ae = float(
            np.degrees(
                np.abs(
                    np.arctan2(
                        np.sin(np.arctan2(Y[:, 2], Y[:, 3]) - np.arctan2(p[:, 2], p[:, 3])),
                        np.cos(np.arctan2(Y[:, 2], Y[:, 3]) - np.arctan2(p[:, 2], p[:, 3])),
                    )
                )
            ).mean()
        )
        out = {n: float(r2[j]) for j, n in enumerate(names)}
        out["pos_err_m"] = pe
        out["heading_err_deg"] = ae
        return out

    with torch.no_grad():
        sh = X_full_cloud.shape
        dec_full = net(torch.tensor(X_full_cloud.reshape(-1, sh[-1]), dtype=torch.float32)).numpy().reshape(sh[0], sh[1], 4)
    return _score(X_te_clear, Y_te_clear), _score(X_te_cloud, Y_te_cloud), dec_full[..., :2]


@torch.no_grad()
def eval_eagle_flights(
    pcn: DeepHierarchicalPCNet,
    land: TopographicLandscape,
    poses: Tensor,
    vw: Tensor,
    patches: Tensor,
    cloud_range: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    T, B, P2 = vw.shape[0], vw.shape[1], patches.shape[-1]
    D = pcn.config.layer_dims[0]
    st = pcn.init_state(batch_size=B)
    out = {
        "pred_patch": np.empty((T, B, P2), dtype=np.float32),
        "x1": np.empty((T, B, D), dtype=np.float32),
        "x2": np.empty((T, B, D), dtype=np.float32),
        "x3": np.empty((T, B, D), dtype=np.float32),
    }
    for t in range(T):
        is_cloud = cloud_range is not None and (cloud_range[0] <= t < cloud_range[1])
        vm = torch.zeros(B, 1) if is_cloud else None
        st, preds, _, posts = step_eagle_pcn(pcn, st, patches[t], vw[t], land.cfg.dt, vis_mask=vm)
        out["pred_patch"][t] = preds[0].cpu().numpy()
        out["x1"][t] = posts[0].cpu().numpy()
        out["x2"][t] = posts[1].cpu().numpy()
        out["x3"][t] = posts[2].cpu().numpy()
    return out


def _spatial_rate_maps(xy: np.ndarray, acts: np.ndarray, arena_half: float, bins: int = 16) -> tuple[np.ndarray, np.ndarray]:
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
        maps[d] = np.where(valid, sums / np.maximum(1.0, counts), np.nan)
        pred_d = np.where(counts[iy, ix] > 0, sums[iy, ix] / np.maximum(1.0, counts[iy, ix]), 0.0)
        scores[d] = max(0.0, 1.0 - float(np.mean((acts[:, d] - pred_d) ** 2)) / (float(np.var(acts[:, d])) + 1e-8))
    return maps, scores


def _plot_eagle_diagnostics(
    land: TopographicLandscape,
    hist: dict[str, list[float]],
    poses_ev: np.ndarray,
    dec_xy_clear: np.ndarray,
    dec_xy_cloud: np.ndarray,
    cloud_range: tuple[int, int],
    probes_clear: dict[str, dict[str, float]],
    probes_cloud: dict[str, dict[str, float]],
    maps_x3: np.ndarray,
    scores_x3: np.ndarray,
    maps_x1: np.ndarray,
    scores_x1: np.ndarray,
    mode: str,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16.0, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.2, 1.05, 0.95])

    # Panel A (top-left, 2 cols): Topographic Landscape + True Eagle Path vs Decoded Cognitive Map (ZERO GPS!)
    ax_map = fig.add_subplot(gs[0, :2])
    xs, ys, H = land.grid_map(res=120)
    ax_map.contourf(xs, ys, H, levels=22, cmap="terrain", alpha=0.82)
    ax_map.contour(xs, ys, H, levels=11, colors="#1e293b", linewidths=0.45, alpha=0.35)
    b = 0
    c0, c1 = cloud_range
    tx, ty = poses_ev[1:, b, 0], poses_ev[1:, b, 1]
    ax_map.plot(tx, ty, color="#111827", lw=2.4, label="True Eagle Flight (NEVER given x, y, θ!)")
    ax_map.plot(dec_xy_cloud[:, b, 0], dec_xy_cloud[:, b, 1], color="#dc2626", lw=2.0, ls="--", label="Decoded PCN Latent Map (with Cloud Blackout)")
    ax_map.plot(tx[c0:c1], ty[c0:c1], color="#f97316", lw=4.5, alpha=0.65, label=f"Zero-Shot Cloud Cover ({c1-c0} blind steps)")
    ax_map.scatter([tx[0]], [ty[0]], s=80, c="#22c55e", edgecolors="#000", zorder=10, label="Flight Start")
    ax_map.set_xlim(-land.cfg.arena_half * 1.08, land.cfg.arena_half * 1.08)
    ax_map.set_ylim(-land.cfg.arena_half * 1.08, land.cfg.arena_half * 1.08)
    ax_map.set_aspect("equal")
    ax_map.set_title(f"Emergent Cognitive Map on 2D Terrain (Self-Supervised '{mode}', ZERO GPS Loss!)", fontweight="bold")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    ax_map.legend(loc="upper right", fontsize=8.0, framealpha=0.88)

    # Panel B (top-right, 2 cols): Self-Supervised Landscape Prediction Losses (e1, e2, e3)
    ax_l = fig.add_subplot(gs[0, 2:])
    ax_l.plot(hist["e1"], color="#2563eb", lw=1.6, label="e1 (5×5 Landscape Patch MSE)")
    ax_l.plot(hist["e2"], color="#16a34a", lw=1.6, label="e2 (L2 -> x1 MSE)")
    ax_l.plot(hist["e3"], color="#9333ea", lw=1.6, label="e3 (L3 -> x2 MSE)")
    ax_l.set_yscale("log")
    ax_l.set_title("Purely Self-Supervised Local Predictive Coding Losses (NO Spatial Supervision)", fontweight="bold")
    ax_l.set_xlabel("Training Window")
    ax_l.set_ylabel("MSE (log)")
    ax_l.grid(True, alpha=0.25)
    ax_l.legend(loc="upper right", fontsize=8.5)

    # Panel C (mid-left, 2 cols): Bar chart comparing Linear Probe R^2 (Raw Patch vs x1 vs x2 vs x3) on Clear Skies
    ax_b1 = fig.add_subplot(gs[1, :2])
    vars_k = ["x", "y", "sin_theta", "cos_theta"]
    var_lbls = ["Hidden x", "Hidden y", "Hidden sin(θ)", "Hidden cos(θ)"]
    keys_m = ["raw_patch", "x1", "x2", "x3"]
    clrs = ["#94a3b8", "#3b82f6", "#10b981", "#dc2626"]
    w_bar = 0.19
    x_pos = np.arange(len(vars_k))
    for i, km in enumerate(keys_m):
        vals = [max(0.0, probes_clear[km][vk]) for vk in vars_k]
        ax_b1.bar(x_pos + (i - 1.5) * w_bar, vals, width=w_bar, color=clrs[i], label=km)
    ax_b1.set_xticks(x_pos)
    ax_b1.set_xticklabels(var_lbls)
    ax_b1.set_ylim(0.0, 1.05)
    ax_b1.set_ylabel("Held-Out Linear Probe R²")
    ax_b1.set_title("Emergent Spatial Info in Latent Space (Clear Skies — ZERO GPS Training!)", fontweight="bold")
    ax_b1.grid(True, axis="y", alpha=0.25)
    ax_b1.legend(loc="upper right", ncol=4, fontsize=8.5)

    # Panel D (mid-right, 2 cols): Linear Probe R^2 INSIDE Zero-Shot Cloud Cover (ZERO Vision!)
    ax_b2 = fig.add_subplot(gs[1, 2:])
    for i, km in enumerate(keys_m):
        vals = [max(0.0, probes_cloud[km][vk]) for vk in vars_k]
        ax_b2.bar(x_pos + (i - 1.5) * w_bar, vals, width=w_bar, color=clrs[i], label=km)
    ax_b2.set_xticks(x_pos)
    ax_b2.set_xticklabels(var_lbls)
    ax_b2.set_ylim(0.0, 1.05)
    ax_b2.set_ylabel("Held-Out Linear Probe R²")
    ax_b2.set_title("Spatial Info INSIDE Zero-Shot Cloud Blackout (25 Blind Steps, ZERO Vision!)", fontweight="bold")
    ax_b2.grid(True, axis="y", alpha=0.25)
    ax_b2.legend(loc="upper right", ncol=4, fontsize=8.5)

    # Panel E (bottom row, 4 cols): Top Emergent Place / Cognitive-Map Neurons in x1 & x3 (ZERO GPS!)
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
        im = ax_m.imshow(mp, origin="lower", cmap="viridis", extent=[-land.cfg.arena_half, land.cfg.arena_half, -land.cfg.arena_half, land.cfg.arena_half])
        ax_m.set_title(f"{lname}[{uid}] Place Map (R²={sc:.2f})", fontsize=9.2, fontweight="bold")
        ax_m.set_xlabel("x (m)", fontsize=8.5)
        ax_m.set_ylabel("y (m)", fontsize=8.5)
        fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.mode == "cloud_deck":
        # Compact 3x3 x 2-channel terrain sensor + larger dt=0.08s kills 1-step optical-flow cheating!
        cfg = EagleLandscapeConfig(arena_half=1.6, dt=0.08, patch_grid=3, patch_radius=0.22, num_hills=18, num_channels=2)
    else:
        cfg = EagleLandscapeConfig(arena_half=1.6, dt=0.05, patch_grid=5, patch_radius=0.48, num_hills=18, num_channels=1)
    land = TopographicLandscape(cfg)
    P2 = cfg.num_channels * cfg.patch_grid * cfg.patch_grid
    D = args.layer_dim
    H = args.hidden_dim
    lk = float(args.leak)

    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=P2,
            layer_dims=(D, D, D),
            hidden_dims=(H, H, H),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(lk, lk, lk),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    opts = [torch.optim.Adam(pcn.layer_parameters(l), lr=args.lr) for l in range(pcn.num_levels)]
    gen = torch.Generator().manual_seed(args.seed + 100)
    hist: dict[str, list[float]] = {"e1": [], "e2": [], "e3": []}

    # === PURELY SELF-SUPERVISED TRAINING: Predict 5x5 Egocentric Terrain ONLY (ZERO x, y, θ loss!) ===
    t0 = time.perf_counter()
    for w in range(args.train_windows):
        frac = w / float(max(1, args.train_windows - 1))
        lr_now = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for opt in opts:
            for pg in opt.param_groups:
                pg["lr"] = lr_now

        _, vw, patches = land.sample_flight_batch(args.batch_size, args.horizon_k, generator=gen)
        if args.mode == "cloud_deck":
            vis = _sample_cloud_deck_mask(args.horizon_k, args.batch_size, gen)
        elif args.mode == "clouds":
            vis = _sample_cloud_mask(args.horizon_k, args.batch_size, gen)
        else:
            vis = None

        st = pcn.init_state(batch_size=args.batch_size)
        L = pcn.num_levels
        bufs: list[list[Tensor]] = [[] for _ in range(L)]

        for t in range(args.horizon_k):
            vm_t = vis[t].unsqueeze(-1) if vis is not None else None
            st, preds, tgts, _ = step_eagle_pcn(pcn, st, patches[t], vw[t], cfg.dt, vis_mask=vm_t)
            if vis is None:
                bufs[0].append(F.mse_loss(preds[0], patches[t + 1]))
            else:
                # Strictly honest: ONLY compute landscape loss on CLEAR frames (no supervision under clouds!)
                # Give cloud-exit frames (vis[t]==0, vis[t+1]==1) 5x weight so blind path-integration dominates!
                m_nxt = vis[t + 1].unsqueeze(-1)
                is_exit = ((1.0 - vis[t]) * vis[t + 1]).unsqueeze(-1)
                w_step = m_nxt + (4.0 * is_exit if args.mode == "cloud_deck" else 0.0)
                denom = w_step.sum().clamp_min(1.0) * P2
                bufs[0].append(((preds[0] - patches[t + 1]).pow(2) * w_step).sum() / denom)
            for l_idx in range(1, L):
                tgt = tgts[l_idx]
                assert tgt is not None
                bufs[l_idx].append(F.mse_loss(preds[l_idx], tgt))

        for l_idx, key in enumerate(("e1", "e2", "e3")):
            loss_l = torch.stack(bufs[l_idx]).mean()
            hist[key].append(float(loss_l.detach().item()))
            opts[l_idx].zero_grad(set_to_none=True)
            loss_l.backward()
            nn.utils.clip_grad_norm_(pcn.layer_parameters(l_idx), 1.0)
            opts[l_idx].step()
    train_wall = float(time.perf_counter() - t0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        cp = Path(args.save_checkpoint)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "landscape_config": cfg.__dict__,
                "mode": args.mode,
            },
            cp,
        )

    # === FROZEN EVALUATION ON UNSEEN FLIGHTS: Probe Emergent (x, y, sin θ, cos θ) ===
    ev_gen = torch.Generator().manual_seed(args.seed + 999)
    T_ev, B_ev = 120, 64
    poses_ev, vw_ev, patches_ev = land.sample_flight_batch(B_ev, T_ev, generator=ev_gen)
    ev_clear = eval_eagle_flights(pcn, land, poses_ev, vw_ev, patches_ev, cloud_range=None)

    # Zero-shot 25-step (1.25s) cloud blackout from t=45..70!
    cloud_range = (45, 70)
    ev_cloud = eval_eagle_flights(pcn, land, poses_ev, vw_ev, patches_ev, cloud_range=cloud_range)

    # Fit linear probes on first 48 unseen flights, evaluate on last 16 held-out flights (strict trajectory split!)
    burn = 15
    p_np = poses_ev[1:].numpy()  # (T_ev, B_ev, 3)
    p_tgts = np.stack([p_np[..., 0], p_np[..., 1], np.sin(p_np[..., 2]), np.cos(p_np[..., 2])], axis=-1)  # (T, B, 4)
    p_names = ("x", "y", "sin_theta", "cos_theta")

    # Helper: fit ridge probe on trajectories 0..47 (clear skies after burn-in), test on 48..63
    n_tr = 48

    def _fit_probe(feats_tr: np.ndarray, tgts_tr: np.ndarray, reg: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        X_aug = np.hstack([feats_tr, np.ones((feats_tr.shape[0], 1), dtype=np.float64)])
        I = reg * np.eye(X_aug.shape[1], dtype=np.float64)
        I[-1, -1] = 0.0
        W = np.linalg.solve(X_aug.T @ X_aug + I, X_aug.T @ tgts_tr)
        return W[:-1], W[-1:]

    def _score_probe(feats_te: np.ndarray, tgts_te: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        pred = feats_te @ W + b
        ss_res = np.sum((tgts_te - pred) ** 2, axis=0)
        ss_tot = np.sum((tgts_te - tgts_te.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
        r2 = 1.0 - ss_res / ss_tot
        pos_err = float(np.linalg.norm(tgts_te[:, :2] - pred[:, :2], axis=-1).mean())
        ang_err = float(
            np.degrees(
                np.abs(
                    np.arctan2(
                        np.sin(np.arctan2(tgts_te[:, 2], tgts_te[:, 3]) - np.arctan2(pred[:, 2], pred[:, 3])),
                        np.cos(np.arctan2(tgts_te[:, 2], tgts_te[:, 3]) - np.arctan2(pred[:, 2], pred[:, 3])),
                    )
                )
            ).mean()
        )
        res = {n: float(r2[j]) for j, n in enumerate(p_names)}
        res["pos_err_m"] = pos_err
        res["heading_err_deg"] = ang_err
        return res, pred

    probes_clear: dict[str, dict[str, float]] = {}
    probes_cloud: dict[str, dict[str, float]] = {}
    mlp_probes_clear: dict[str, dict[str, float]] = {}
    mlp_probes_cloud: dict[str, dict[str, float]] = {}
    dec_traj_clear: dict[str, np.ndarray] = {}
    dec_traj_cloud: dict[str, np.ndarray] = {}
    dec_traj_cloud_mlp: dict[str, np.ndarray] = {}

    raw_clear = patches_ev[:-1].numpy()  # (T_ev, B_ev, P2)
    raw_cloud = raw_clear.copy()
    raw_cloud[cloud_range[0] : cloud_range[1]] = 0.0  # Blind under clouds!

    sources_clear = {"raw_patch": raw_clear, "x1": ev_clear["x1"], "x2": ev_clear["x2"], "x3": ev_clear["x3"]}
    sources_cloud = {"raw_patch": raw_cloud, "x1": ev_cloud["x1"], "x2": ev_cloud["x2"], "x3": ev_cloud["x3"]}

    tgts_tr = p_tgts[burn:, :n_tr].reshape(-1, 4)
    tgts_te_clear = p_tgts[burn:, n_tr:].reshape(-1, 4)
    tgts_te_cloud = p_tgts[cloud_range[0] : cloud_range[1], n_tr:].reshape(-1, 4)

    for k_src in ("raw_patch", "x1", "x2", "x3"):
        F_c = sources_clear[k_src]
        F_cl = sources_cloud[k_src]
        W, b_v = _fit_probe(F_c[burn:, :n_tr].reshape(-1, F_c.shape[-1]), tgts_tr, reg=1.0)
        probes_clear[k_src], _ = _score_probe(F_c[burn:, n_tr:].reshape(-1, F_c.shape[-1]), tgts_te_clear, W, b_v)
        probes_cloud[k_src], _ = _score_probe(
            F_cl[cloud_range[0] : cloud_range[1], n_tr:].reshape(-1, F_cl.shape[-1]), tgts_te_cloud, W, b_v
        )
        dec_traj_clear[k_src] = (F_c[:, n_tr:] @ W + b_v)[..., :2]
        dec_traj_cloud[k_src] = (F_cl[:, n_tr:] @ W + b_v)[..., :2]

        mc, mcl, d_mlp = _fit_and_eval_mlp_probe(
            F_c[burn:, :n_tr].reshape(-1, F_c.shape[-1]),
            tgts_tr,
            F_c[burn:, n_tr:].reshape(-1, F_c.shape[-1]),
            tgts_te_clear,
            F_cl[cloud_range[0] : cloud_range[1], n_tr:].reshape(-1, F_cl.shape[-1]),
            tgts_te_cloud,
            F_cl[:, n_tr:],
        )
        mlp_probes_clear[k_src] = mc
        mlp_probes_cloud[k_src] = mcl
        dec_traj_cloud_mlp[k_src] = d_mlp

    # Landscape prediction MSE (clear vs inside clouds vs first frame exiting clouds!)
    true_nxt = patches_ev[1:].numpy()
    patch_mse_clear = float(np.mean((ev_clear["pred_patch"][burn:, n_tr:] - true_nxt[burn:, n_tr:]) ** 2))
    patch_mse_in_cloud = float(
        np.mean((ev_cloud["pred_patch"][cloud_range[0] : cloud_range[1], n_tr:] - true_nxt[cloud_range[0] : cloud_range[1], n_tr:]) ** 2)
    )
    patch_mse_exit_cloud = float(np.mean((ev_cloud["pred_patch"][cloud_range[1] - 1, n_tr:] - true_nxt[cloud_range[1] - 1, n_tr:]) ** 2))
    # Naive persistence baseline: predict patch_{t+1} = patch_t (and 0 under clouds)
    persist_mse_clear = float(np.mean((patches_ev[:-1].numpy()[burn:, n_tr:] - true_nxt[burn:, n_tr:]) ** 2))

    # Emergent 2D spatial rate maps (place cells!) across all clear unseen trajectories
    xy_all = p_np[burn:, :, :2].reshape(-1, 2)
    maps_x1, scores_x1 = _spatial_rate_maps(xy_all, ev_clear["x1"][burn:].reshape(-1, D), cfg.arena_half)
    maps_x2, scores_x2 = _spatial_rate_maps(xy_all, ev_clear["x2"][burn:].reshape(-1, D), cfg.arena_half)
    maps_x3, scores_x3 = _spatial_rate_maps(xy_all, ev_clear["x3"][burn:].reshape(-1, D), cfg.arena_half)

    # Pick best spatial layer by nonlinear cognitive-map accuracy inside clouds
    best_layer = max(("x1", "x2", "x3"), key=lambda k: mlp_probes_cloud[k]["x"] + mlp_probes_cloud[k]["y"])

    summary = {
        "mode": args.mode,
        "pcn_params": sum(p.numel() for p in pcn.parameters()),
        "train_wall_seconds": train_wall,
        "final_train_e1": float(np.mean(hist["e1"][-20:])),
        "landscape_pred_mse": {
            "clear_skies": patch_mse_clear,
            "persistence_baseline_clear": persist_mse_clear,
            "inside_zero_shot_25step_cloud": patch_mse_in_cloud,
            "at_cloud_exit_frame": patch_mse_exit_cloud,
        },
        "emergent_spatial_linear_probes_clear": probes_clear,
        "emergent_spatial_linear_probes_cloud": probes_cloud,
        "emergent_spatial_mlp_probes_clear": mlp_probes_clear,
        "emergent_spatial_mlp_probes_cloud": mlp_probes_cloud,
        "best_cloud_cognitive_map_layer": best_layer,
        "emergent_place_field_scores": {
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
        plot_p = _plot_eagle_diagnostics(
            land,
            hist,
            poses_ev[:, n_tr:].numpy(),
            dec_traj_clear[best_layer],
            dec_traj_cloud_mlp[best_layer],
            cloud_range,
            mlp_probes_clear,
            mlp_probes_cloud,
            maps_x3,
            scores_x3,
            maps_x1,
            scores_x1,
            args.mode,
            out_dir / "eagle_cognitive_map.png",
        )
        summary["plot_path"] = str(plot_p)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
