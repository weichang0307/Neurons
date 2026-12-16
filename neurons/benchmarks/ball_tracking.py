"""Benchmark 5: Occluded 2D Ball Tracking with continuous velocity actions (vx, vy)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from neurons.benchmarks.bouncing_balls import OccludedBouncingBalls, OccludedStreamSample


def step_tracker(
    pos: Tensor,
    action: Tensor,
    dt: float,
    box_limit: float = 1.0,
    max_speed: float | None = None,
) -> Tensor:
    """Differentiable 2D point-tracker kinematics driven by velocity action (vx, vy)."""
    vel = action if max_speed is None else torch.clamp(action, -max_speed, max_speed)
    return torch.clamp(pos + float(dt) * vel, -box_limit, box_limit)


@dataclass
class TrackingStepInfo:
    """Per-step record emitted by BallTrackingEnv."""

    step: int
    t: float
    dt: float
    ball_obs: Tensor
    ball_true: Tensor
    ball_next_true: Tensor
    observed: bool
    next_observed: bool
    tracker_pos: Tensor
    tracker_next: Tensor
    action: Tensor
    distance: float
    hit: bool


class BallTrackingEnv:
    """Interactive 2D occluded bouncing-ball tracking environment.

    The target ball follows elastic billiard dynamics in `[-box_limit, box_limit]^2`
    behind an opaque central curtain `occluder_x`. A controllable tracking point
    `p(t) = (px, py)` moves via continuous velocity actions `a(t) = (vx, vy)`.
    """

    def __init__(
        self,
        num_steps: int = 8000,
        dt: float = 0.05,
        box_limit: float = 1.0,
        occluder_x: tuple[float, float] = (-0.45, 0.45),
        speed_range: tuple[float, float] = (0.85, 1.25),
        gravity: float = 0.0,
        max_tracker_speed: float = 1.6,
        capture_radius: float = 0.15,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.ball_bench = OccludedBouncingBalls(
            num_steps=num_steps,
            dt=dt,
            box_limit=box_limit,
            occluder_x=occluder_x,
            speed_range=speed_range,
            gravity=gravity,
            noise_std=noise_std,
            seed=seed,
        )
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.box_limit = float(box_limit)
        self.occluder_x = (float(occluder_x[0]), float(occluder_x[1]))
        self.gravity = float(gravity)
        self.max_tracker_speed = float(max_tracker_speed)
        self.capture_radius = float(capture_radius)
        self.seed = int(seed)

        self._step_idx = 0
        self._tracker_pos = torch.zeros(1, 2, dtype=torch.float32)

    @property
    def tracker_pos(self) -> Tensor:
        return self._tracker_pos

    def reset(self, init_pos: Tensor | None = None) -> tuple[OccludedStreamSample, Tensor]:
        """Reset episode to step 0 and return initial ball observation + tracker position."""
        self._step_idx = 0
        if init_pos is None:
            self._tracker_pos = torch.zeros(1, 2, dtype=torch.float32)
        else:
            p = init_pos.detach().clone().to(dtype=torch.float32)
            if p.ndim == 1:
                p = p.unsqueeze(0)
            self._tracker_pos = torch.clamp(p, -self.box_limit, self.box_limit)
        return self._sample_at(0), self._tracker_pos.clone()

    def _sample_at(self, idx: int) -> OccludedStreamSample:
        vis_now = bool(self.ball_bench.visible[idx])
        vis_next = bool(self.ball_bench.visible[idx + 1])
        return OccludedStreamSample(
            step=idx,
            t=float(self.ball_bench.t[idx]),
            dt=self.dt,
            u_t=torch.from_numpy(self.ball_bench.u_obs[idx].copy()),
            u_next=torch.from_numpy(self.ball_bench.u_obs[idx + 1].copy()),
            hidden_state=torch.from_numpy(self.ball_bench.hidden[idx].copy()),
            observed=vis_now,
            next_observed=vis_next,
            true_u_next=torch.from_numpy(self.ball_bench.positions[idx + 1].copy()),
        )

    def step(self, action: Tensor) -> tuple[OccludedStreamSample | None, TrackingStepInfo]:
        """Apply velocity action (vx, vy) to the tracker and advance ball by one step."""
        if self._step_idx >= self.num_steps:
            raise StopIteration("Episode finished; call reset().")

        idx = self._step_idx
        sample = self._sample_at(idx)
        act = action.detach().to(dtype=torch.float32)
        if act.ndim == 1:
            act = act.unsqueeze(0)
        act_clamped = torch.clamp(act, -self.max_tracker_speed, self.max_tracker_speed)

        p_prev = self._tracker_pos
        p_next = step_tracker(
            p_prev,
            act_clamped,
            dt=self.dt,
            box_limit=self.box_limit,
            max_speed=self.max_tracker_speed,
        ).detach()
        self._tracker_pos = p_next

        ball_true = torch.from_numpy(self.ball_bench.positions[idx].copy()).unsqueeze(0)
        ball_next_true = torch.from_numpy(self.ball_bench.positions[idx + 1].copy()).unsqueeze(0)
        dist = float(torch.linalg.norm(p_next - ball_next_true, dim=-1).item())
        info = TrackingStepInfo(
            step=idx,
            t=sample.t,
            dt=self.dt,
            ball_obs=sample.u_t.unsqueeze(0),
            ball_true=ball_true,
            ball_next_true=ball_next_true,
            observed=sample.observed,
            next_observed=sample.next_observed,
            tracker_pos=p_prev.clone(),
            tracker_next=p_next.clone(),
            action=act_clamped.clone(),
            distance=dist,
            hit=dist <= self.capture_radius,
        )

        self._step_idx += 1
        next_sample = self._sample_at(self._step_idx) if self._step_idx < self.num_steps else None
        return next_sample, info


def compute_ball_tracking_metrics(
    history: dict[str, np.ndarray],
    occluder_x: tuple[float, float] = (-0.45, 0.45),
    capture_radius: float = 0.15,
    burn_in: int = 150,
) -> dict[str, Any]:
    """Compute visible, occluded, and re-emergence tracking error & capture rates."""
    b = min(burn_in, len(history["ball_next"]) // 5)
    ball_next = np.asarray(history["ball_next"][b:], dtype=np.float64)
    tracker_next = np.asarray(history["tracker_next"][b:], dtype=np.float64)
    action = np.asarray(history["action"][b:], dtype=np.float64)
    obs = np.asarray(history["observed"][b:], dtype=bool)
    next_obs = np.asarray(history["next_observed"][b:], dtype=bool)

    dists = np.linalg.norm(tracker_next - ball_next, axis=-1)
    sq_err = np.mean((tracker_next - ball_next) ** 2, axis=-1)
    hits = dists <= capture_radius

    occ_mask = ~next_obs
    vis_mask = next_obs
    reem_mask = (~obs) & next_obs

    # Freeze-at-entry baseline (tracker stops at last visible ball position before step t+1)
    freeze_pos = np.empty_like(ball_next)
    last_vis = ball_next[0].copy()
    for i in range(len(ball_next)):
        freeze_pos[i] = last_vis
        if next_obs[i]:
            last_vis = ball_next[i].copy()
    freeze_dist = np.linalg.norm(freeze_pos - ball_next, axis=-1)
    freeze_sq = np.mean((freeze_pos - ball_next) ** 2, axis=-1)

    occ_mse = float(np.mean(sq_err[occ_mask])) if np.any(occ_mask) else float("nan")
    occ_freeze_mse = float(np.mean(freeze_sq[occ_mask])) if np.any(occ_mask) else float("nan")
    occ_skill = (
        float(1.0 - occ_mse / max(occ_freeze_mse, 1e-12))
        if np.isfinite(occ_mse)
        else float("nan")
    )

    reem_mse = float(np.mean(sq_err[reem_mask])) if np.any(reem_mask) else float("nan")
    reem_freeze_mse = float(np.mean(freeze_sq[reem_mask])) if np.any(reem_mask) else float("nan")
    reem_skill = (
        float(1.0 - reem_mse / max(reem_freeze_mse, 1e-12))
        if np.isfinite(reem_mse)
        else float("nan")
    )

    speed_mag = np.linalg.norm(action, axis=-1)
    jerk = np.linalg.norm(np.diff(action, axis=0), axis=-1) if len(action) > 1 else np.array([0.0])

    return {
        "eval_steps": int(len(ball_next)),
        "occluded_steps": int(np.sum(occ_mask)),
        "reemergence_events": int(np.sum(reem_mask)),
        "occluder_x": [float(occluder_x[0]), float(occluder_x[1])],
        "capture_radius": float(capture_radius),
        "overall_mean_dist": float(np.mean(dists)),
        "visible_mean_dist": float(np.mean(dists[vis_mask])) if np.any(vis_mask) else float("nan"),
        "occluded_mean_dist": float(np.mean(dists[occ_mask])) if np.any(occ_mask) else float("nan"),
        "occluded_freeze_mean_dist": float(np.mean(freeze_dist[occ_mask])) if np.any(occ_mask) else float("nan"),
        "reemergence_mean_dist": float(np.mean(dists[reem_mask])) if np.any(reem_mask) else float("nan"),
        "visible_mse": float(np.mean(sq_err[vis_mask])) if np.any(vis_mask) else float("nan"),
        "occluded_mse": occ_mse,
        "occluded_tracking_skill": occ_skill,
        "reemergence_mse": reem_mse,
        "reemergence_tracking_skill": reem_skill,
        "overall_capture_rate": float(np.mean(hits)),
        "visible_capture_rate": float(np.mean(hits[vis_mask])) if np.any(vis_mask) else float("nan"),
        "occluded_capture_rate": float(np.mean(hits[occ_mask])) if np.any(occ_mask) else float("nan"),
        "mean_action_speed": float(np.mean(speed_mag)),
        "mean_action_delta": float(np.mean(jerk)),
    }


def plot_ball_tracking_diagnostics(
    train_hist: dict[str, np.ndarray],
    eval_hist: dict[str, np.ndarray],
    metrics: dict[str, Any],
    out_path: str | Path,
    baseline_eval_hist: dict[str, np.ndarray] | None = None,
) -> Path:
    """Save 4-panel diagnostic figure for Occluded Ball Tracking."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    occ_lo, occ_hi = metrics["occluder_x"]
    b = min(150, len(eval_hist["ball_next"]) // 5)
    t = eval_hist["t"][b:]
    ball = eval_hist["ball_next"][b:]
    trk = eval_hist["tracker_next"][b:]
    act = eval_hist["action"][b:]
    occ = ~eval_hist["next_observed"][b:]
    dist = np.linalg.norm(trk - ball, axis=-1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    # 1. 2D Arena Trajectory (first 240 steps after burn-in)
    ax = axes[0, 0]
    w = min(240, len(ball))
    ax.axvspan(occ_lo, occ_hi, color="gray", alpha=0.35, label="Opaque Occluder")
    ax.plot(ball[:w, 0], ball[:w, 1], color="#1f77b4", lw=1.8, label="True Ball")
    ax.plot(trk[:w, 0], trk[:w, 1], color="#d62728", lw=1.5, ls="--", label="PCN Tracker p(t)")
    if baseline_eval_hist is not None:
        b_trk = baseline_eval_hist["tracker_next"][b : b + w]
        ax.plot(b_trk[:, 0], b_trk[:, 1], color="#7f7f7f", lw=1.1, ls=":", alpha=0.8, label="Reactive Stop Baseline")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"2D Tracking (Occ Skill: {metrics['occluded_tracking_skill']:.1%}, "
        f"Occ Dist: {metrics['occluded_mean_dist']:.3f})"
    )
    ax.legend(loc="upper right", fontsize=8)

    # 2. Time series of tracking error & action velocity across blind spots
    ax = axes[0, 1]
    ws = min(320, len(t))
    ts = t[:ws]
    in_occ = False
    start_t = ts[0]
    for i in range(ws):
        if occ[i] and not in_occ:
            start_t = ts[i]
            in_occ = True
        elif not occ[i] and in_occ:
            ax.axvspan(start_t, ts[i], color="gray", alpha=0.22)
            in_occ = False
    if in_occ:
        ax.axvspan(start_t, ts[-1], color="gray", alpha=0.22)

    ax.plot(ts, dist[:ws], color="#d62728", lw=1.5, label="PCN ||p - b||")
    if baseline_eval_hist is not None:
        b_ball = baseline_eval_hist["ball_next"][b : b + ws]
        b_trk = baseline_eval_hist["tracker_next"][b : b + ws]
        b_dist = np.linalg.norm(b_trk - b_ball, axis=-1)
        ax.plot(ts, b_dist, color="#7f7f7f", lw=1.1, ls="--", label="Reactive Stop ||p - b||")
    ax.axhline(metrics["capture_radius"], color="#2ca02c", lw=1.0, ls=":", label=f"Capture r={metrics['capture_radius']:.2f}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Tracking Distance ||p - b||")
    ax.set_title("Unseen Tracking Error Across Blind Spots (Gray = Occluded)")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Online training progress (tracking distance & PCN e1)
    ax = axes[1, 0]
    tr_t = train_hist["t"]
    win = max(20, len(tr_t) // 80)
    kernel = np.ones(win) / win
    tr_dist = np.linalg.norm(train_hist["tracker_next"] - train_hist["ball_next"], axis=-1)
    sm_dist = np.convolve(tr_dist, kernel, mode="valid")
    sm_e1 = np.convolve(train_hist["e1"], kernel, mode="valid")
    sm_t = tr_t[win - 1 :]
    ax.plot(sm_t, sm_dist, color="#d62728", lw=1.5, label="Tracking Dist ||p - b|| (incl. blind)")
    ax.plot(sm_t, np.sqrt(np.maximum(sm_e1, 1e-12)), color="#1f77b4", lw=1.3, alpha=0.85, label="PCN Visible Pred RMSE")
    ax.set_yscale("log")
    ax.set_xlabel("Online Training Time (s)")
    ax.set_ylabel("Error (log scale)")
    ax.set_title("Online World-Model + Policy Co-Adaptation (No Blind-Spot Supervision)")
    ax.legend(loc="upper right", fontsize=8)

    # 4. Velocity actions (vx, vy) vs true ball velocity through blind spots
    ax = axes[1, 1]
    ball_vel = eval_hist["ball_vel"][b : b + ws]
    for i in range(ws):
        if occ[i] and (i == 0 or not occ[i - 1]):
            start_t = ts[i]
        if occ[i] and (i == ws - 1 or not occ[i + 1]):
            ax.axvspan(start_t, ts[i], color="gray", alpha=0.22)
    ax.plot(ts, ball_vel[:, 0], color="#1f77b4", lw=1.4, label="Ball vx")
    ax.plot(ts, act[:ws, 0], color="#ff7f0e", lw=1.2, ls="--", label="Action vx")
    ax.plot(ts, ball_vel[:, 1] - 3.0, color="#2ca02c", lw=1.4, label="Ball vy (-3)")
    ax.plot(ts, act[:ws, 1] - 3.0, color="#d62728", lw=1.2, ls="--", label="Action vy (-3)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (offset)")
    ax.set_title("Continuous Velocity Actions (vx, vy) vs. True Ball Velocity")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Hierarchical PCN (pred, no leak) — Benchmark 5: Occluded Ball Tracking Control",
        fontsize=13,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
