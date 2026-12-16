"""Benchmark 6: Continuous-time 1v1 Occluded Pong with paddle spin and mid-court blind spot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def step_paddle(
    paddle_y: Tensor,
    action_vy: Tensor,
    dt: float,
    y_limit: float = 0.82,
    max_speed: float = 1.6,
) -> Tensor:
    """Differentiable 1D continuous-time paddle kinematics: y_{t+1} = clamp(y_t + dt * vy, -y_limit, y_limit)."""
    vel = torch.clamp(action_vy, -max_speed, max_speed)
    return torch.clamp(paddle_y + float(dt) * vel, -y_limit, y_limit)


@dataclass
class PongSample:
    """Observation emitted before taking a Pong action."""

    step: int
    t: float
    dt: float
    ball_obs: Tensor        # (1, 2) visible ball (bx, by), zeroed when occluded
    ball_true: Tensor       # (1, 2) true ball (bx, by) for logging/eval only
    pcn_y: Tensor           # (1, 1) right paddle y
    opp_y: Tensor           # (1, 1) left paddle y
    observed: bool


@dataclass
class PongStepInfo:
    """Transition diagnostics returned after advancing OccludedPongEnv by one step."""

    step: int
    t: float
    ball_next_true: Tensor  # (1, 2)
    ball_next_obs: Tensor   # (1, 2)
    ball_vel_next: Tensor   # (1, 2)
    pcn_y_next: Tensor      # (1, 1)
    opp_y_next: Tensor      # (1, 1)
    action: Tensor          # (1, 1)
    observed: bool
    next_observed: bool
    pcn_hit: bool
    opp_hit: bool
    scored_by: str | None   # "pcn", "opp", or None
    pcn_score: int
    opp_score: int
    rally_len: int


class PongPaddleAI:
    """Configurable opponent / baseline paddle controller for Occluded Pong.

    Modes:
    - `reactive`: Moves toward ball `y` when visible; freezes (`vy = 0`) when behind curtain.
    - `full_vision`: Sees through the curtain and tracks true ball `y` (speed-capped).
    - `coast`: Estimates ball velocity from visible frames and coasts linearly (no wall bounces).
    """

    def __init__(
        self,
        mode: str = "reactive",
        max_speed: float = 1.6,
        gain: float = 10.0,
    ) -> None:
        if mode not in ("reactive", "full_vision", "coast"):
            raise ValueError(f"Unknown PongPaddleAI mode '{mode}'")
        self.mode = mode
        self.max_speed = float(max_speed)
        self.gain = float(gain)
        self._est_y: float | None = None
        self._est_vy: float = 0.0
        self._prev_obs_y: float | None = None

    def reset(self) -> None:
        self._est_y = None
        self._est_vy = 0.0
        self._prev_obs_y = None

    def act(
        self,
        ball_obs: Tensor,
        ball_true: Tensor,
        paddle_y: Tensor,
        dt: float,
        observed: bool,
    ) -> Tensor:
        py = float(paddle_y.reshape(-1)[0].item())
        if self.mode == "full_vision":
            by = float(ball_true.reshape(-1)[1].item())
            vy = max(-self.max_speed, min(self.max_speed, self.gain * (by - py)))
            return torch.tensor([[vy]], dtype=paddle_y.dtype, device=paddle_y.device)

        if observed:
            by = float(ball_obs.reshape(-1)[1].item())
            if self._prev_obs_y is not None:
                self._est_vy = (by - self._prev_obs_y) / float(dt)
            self._prev_obs_y = by
            self._est_y = by
            target_y = by + (float(dt) * self._est_vy if self.mode == "coast" else 0.0)
            vy = self.gain * (target_y - py) + (self._est_vy if self.mode == "coast" else 0.0)
            vy = max(-self.max_speed, min(self.max_speed, vy))
            return torch.tensor([[vy]], dtype=paddle_y.dtype, device=paddle_y.device)

        self._prev_obs_y = None
        if self.mode == "reactive" or self._est_y is None:
            return torch.zeros(1, 1, dtype=paddle_y.dtype, device=paddle_y.device)
        # Linear coast without top/bottom wall reflection knowledge
        self._est_y = float(np.clip(self._est_y + float(dt) * self._est_vy, -1.0, 1.0))
        vy = self.gain * (self._est_y - py) + self._est_vy
        vy = max(-self.max_speed, min(self.max_speed, vy))
        return torch.tensor([[vy]], dtype=paddle_y.dtype, device=paddle_y.device)


class OccludedPongEnv:
    """Continuous-time 1v1 Pong arena in [-1, 1]^2 with an opaque central curtain.

    - Left paddle (`x = -0.92`): controlled by an AI opponent (`PongPaddleAI`).
    - Right paddle (`x = +0.92`): controlled by the PCN agent via vertical velocity `vy`.
    - Opaque curtain (`occluder_x[0] <= ball_x <= occluder_x[1]`): hides ball position
      in mid-flight; top/bottom wall bounces inside the curtain must be anticipated.
    - Paddle spin: off-center paddle impacts add vertical spin velocity, creating fast
      diagonal shots and genuine rallies.
    """

    def __init__(
        self,
        num_steps: int = 8000,
        dt: float = 0.05,
        substeps: int = 10,
        occluder_x: tuple[float, float] = (-0.45, 0.45),
        paddle_x: float = 0.92,
        paddle_half_h: float = 0.18,
        ball_radius: float = 0.035,
        max_paddle_speed: float = 1.6,
        opp_mode: str = "reactive",
        opp_speed: float = 1.6,
        speed_boost: float = 1.04,
        max_ball_vx: float = 2.0,
        practice_wall: bool = False,
        seed: int = 42,
    ) -> None:
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.occluder_x = (float(occluder_x[0]), float(occluder_x[1]))
        self.paddle_x = float(paddle_x)
        self.paddle_half_h = float(paddle_half_h)
        self.ball_radius = float(ball_radius)
        self.y_limit = 1.0 - self.paddle_half_h
        self.max_paddle_speed = float(max_paddle_speed)
        self.speed_boost = float(speed_boost)
        self.max_ball_vx = float(max_ball_vx)
        self.practice_wall = bool(practice_wall)
        self.seed = int(seed)

        self.opponent = PongPaddleAI(mode=opp_mode, max_speed=opp_speed)
        self._rng = np.random.default_rng(self.seed)

        self._step_idx = 0
        self._serve_dir = 1.0  # +1 serves right (toward PCN), -1 serves left (toward opp)
        self.ball_pos = np.zeros(2, dtype=np.float64)
        self.ball_vel = np.zeros(2, dtype=np.float64)
        self.pcn_y = 0.0
        self.opp_y = 0.0
        self.pcn_score = 0
        self.opp_score = 0
        self.rally_len = 0

    def _is_observed(self, bx: float) -> bool:
        lo, hi = self.occluder_x
        return not (lo <= bx <= hi)

    def _serve(self) -> None:
        """Launch ball from the server's visible side so both players see initial trajectory."""
        direction = self._serve_dir
        self._serve_dir *= -1.0
        # Start clearly outside the curtain on the server's side
        serve_x = -0.78 * direction
        serve_y = float(self._rng.uniform(-0.55, 0.55))
        vx = float(self._rng.uniform(1.15, 1.45)) * direction
        vy = float(self._rng.uniform(-1.05, 1.05))
        if abs(vy) < 0.35:
            vy = 0.45 if vy >= 0 else -0.45
        self.ball_pos = np.array([serve_x, serve_y], dtype=np.float64)
        self.ball_vel = np.array([vx, vy], dtype=np.float64)
        self.rally_len = 0
        self.opponent.reset()

    def _make_sample(self) -> PongSample:
        obs = self._is_observed(float(self.ball_pos[0]))
        b_true = torch.tensor([[self.ball_pos[0], self.ball_pos[1]]], dtype=torch.float32)
        b_obs = b_true.clone() if obs else torch.zeros_like(b_true)
        return PongSample(
            step=self._step_idx,
            t=self._step_idx * self.dt,
            dt=self.dt,
            ball_obs=b_obs,
            ball_true=b_true,
            pcn_y=torch.tensor([[self.pcn_y]], dtype=torch.float32),
            opp_y=torch.tensor([[self.opp_y]], dtype=torch.float32),
            observed=obs,
        )

    def reset(self, seed: int | None = None) -> PongSample:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._step_idx = 0
        self._serve_dir = 1.0
        self.pcn_y = 0.0
        self.opp_y = 0.0
        self.pcn_score = 0
        self.opp_score = 0
        self._serve()
        return self._make_sample()

    def step(self, pcn_action_vy: Tensor | float) -> tuple[PongSample | None, PongStepInfo]:
        if isinstance(pcn_action_vy, Tensor):
            vy_pcn = float(pcn_action_vy.detach().reshape(-1)[0].item())
        else:
            vy_pcn = float(pcn_action_vy)
        vy_pcn = max(-self.max_paddle_speed, min(self.max_paddle_speed, vy_pcn))

        cur_sample = self._make_sample()
        obs_now = cur_sample.observed
        opp_act = self.opponent.act(
            cur_sample.ball_obs, cur_sample.ball_true, cur_sample.opp_y, dt=self.dt, observed=obs_now
        )
        vy_opp = float(opp_act.reshape(-1)[0].item())

        sub_dt = self.dt / float(self.substeps)
        wall_y = 1.0 - self.ball_radius
        pcn_hit = False
        opp_hit = False
        scored_by: str | None = None

        for _ in range(self.substeps):
            self.pcn_y = float(np.clip(self.pcn_y + sub_dt * vy_pcn, -self.y_limit, self.y_limit))
            self.opp_y = float(np.clip(self.opp_y + sub_dt * vy_opp, -self.y_limit, self.y_limit))

            prev_x = self.ball_pos[0]
            self.ball_pos[0] += sub_dt * self.ball_vel[0]
            self.ball_pos[1] += sub_dt * self.ball_vel[1]

            # Elastic top/bottom wall bounces
            if self.ball_pos[1] > wall_y:
                self.ball_pos[1] = 2.0 * wall_y - self.ball_pos[1]
                self.ball_vel[1] = -abs(self.ball_vel[1])
            elif self.ball_pos[1] < -wall_y:
                self.ball_pos[1] = -2.0 * wall_y - self.ball_pos[1]
                self.ball_vel[1] = abs(self.ball_vel[1])

            # Right paddle (PCN) collision check
            hit_x_r = self.paddle_x - self.ball_radius
            if self.ball_vel[0] > 0.0 and prev_x <= hit_x_r and self.ball_pos[0] >= hit_x_r:
                if abs(self.ball_pos[1] - self.pcn_y) <= (self.paddle_half_h + self.ball_radius):
                    self.ball_pos[0] = 2.0 * hit_x_r - self.ball_pos[0]
                    offset = float(np.clip((self.ball_pos[1] - self.pcn_y) / self.paddle_half_h, -1.0, 1.0))
                    new_vx = min(abs(self.ball_vel[0]) * self.speed_boost, self.max_ball_vx)
                    self.ball_vel[0] = -new_vx
                    new_vy = float(np.clip(self.ball_vel[1] + 1.15 * offset, -1.65, 1.65))
                    if abs(new_vy) < 0.30:
                        new_vy = 0.35 if new_vy >= 0.0 else -0.35
                    self.ball_vel[1] = new_vy
                    pcn_hit = True
                    self.rally_len += 1

            # Left paddle (AI opponent) collision check
            hit_x_l = -self.paddle_x + self.ball_radius
            if self.ball_vel[0] < 0.0 and prev_x >= hit_x_l and self.ball_pos[0] <= hit_x_l:
                if abs(self.ball_pos[1] - self.opp_y) <= (self.paddle_half_h + self.ball_radius):
                    self.ball_pos[0] = 2.0 * hit_x_l - self.ball_pos[0]
                    offset = float(np.clip((self.ball_pos[1] - self.opp_y) / self.paddle_half_h, -1.0, 1.0))
                    new_vx = min(abs(self.ball_vel[0]) * self.speed_boost, self.max_ball_vx)
                    self.ball_vel[0] = new_vx
                    new_vy = float(np.clip(self.ball_vel[1] + 1.15 * offset, -1.65, 1.65))
                    if abs(new_vy) < 0.30:
                        new_vy = 0.35 if new_vy >= 0.0 else -0.35
                    self.ball_vel[1] = new_vy
                    opp_hit = True
                    self.rally_len += 1

            # Scoring check (or elastic back-wall bounce during continuous rally practice)
            wall_x = 1.0 - self.ball_radius
            if self.practice_wall:
                if self.ball_pos[0] > wall_x:
                    self.ball_pos[0] = 2.0 * wall_x - self.ball_pos[0]
                    self.ball_vel[0] = -max(1.15, min(abs(self.ball_vel[0]), 1.6))
                elif self.ball_pos[0] < -wall_x:
                    self.ball_pos[0] = -2.0 * wall_x - self.ball_pos[0]
                    self.ball_vel[0] = max(1.15, min(abs(self.ball_vel[0]), 1.6))
            else:
                if self.ball_pos[0] > 1.0 + self.ball_radius:
                    scored_by = "opp"
                    self.opp_score += 1
                    break
                if self.ball_pos[0] < -(1.0 + self.ball_radius):
                    scored_by = "pcn"
                    self.pcn_score += 1
                    break

        # Capture end-of-step ball state before any serve teleport
        b_next_true = torch.tensor([[self.ball_pos[0], self.ball_pos[1]]], dtype=torch.float32)
        next_obs = self._is_observed(float(self.ball_pos[0])) if scored_by is None else False
        b_next_obs = b_next_true.clone() if next_obs else torch.zeros_like(b_next_true)
        b_vel_next = torch.tensor([[self.ball_vel[0], self.ball_vel[1]]], dtype=torch.float32)
        rally_at_step = self.rally_len

        if scored_by is not None:
            self._serve()

        info = PongStepInfo(
            step=self._step_idx,
            t=(self._step_idx + 1) * self.dt,
            ball_next_true=b_next_true,
            ball_next_obs=b_next_obs,
            ball_vel_next=b_vel_next,
            pcn_y_next=torch.tensor([[self.pcn_y]], dtype=torch.float32),
            opp_y_next=torch.tensor([[self.opp_y]], dtype=torch.float32),
            action=torch.tensor([[vy_pcn]], dtype=torch.float32),
            observed=obs_now,
            next_observed=next_obs,
            pcn_hit=pcn_hit,
            opp_hit=opp_hit,
            scored_by=scored_by,
            pcn_score=self.pcn_score,
            opp_score=self.opp_score,
            rally_len=rally_at_step,
        )

        self._step_idx += 1
        next_sample = None if self._step_idx >= self.num_steps else self._make_sample()
        return next_sample, info


def compute_pong_metrics(history: dict[str, np.ndarray], burn_in: int = 0) -> dict:
    """Summarize Pong match performance: score, win rate, return rate, rallies, and alignment."""
    pcn_hits = history["pcn_hit"][burn_in:]
    opp_hits = history["opp_hit"][burn_in:]
    scored_pcn = history["scored_pcn"][burn_in:]
    scored_opp = history["scored_opp"][burn_in:]
    rally = history["rally_len"][burn_in:]
    ball_y = history["ball_next"][burn_in:, 1]
    pcn_y = history["pcn_y"][burn_in:]
    next_obs = history["next_observed"][burn_in:]
    act = history["action"][burn_in:]

    n_pcn_hits = int(pcn_hits.sum())
    n_opp_hits = int(opp_hits.sum())
    pts_pcn = int(scored_pcn.sum())
    pts_opp = int(scored_opp.sum())
    tot_pts = pts_pcn + pts_opp
    pcn_return_rate = n_pcn_hits / float(max(1, n_pcn_hits + pts_opp))
    opp_return_rate = n_opp_hits / float(max(1, n_opp_hits + pts_pcn))
    win_rate = pts_pcn / float(max(1, tot_pts))

    # Completed rally lengths (at each point scored)
    point_mask = scored_pcn | scored_opp
    completed_rallies = rally[point_mask]
    mean_rally = float(completed_rallies.mean()) if len(completed_rallies) > 0 else float(rally.max())
    max_rally = int(rally.max()) if len(rally) > 0 else 0

    y_err = np.abs(pcn_y - ball_y)
    occ = ~next_obs
    vis_y_err = float(y_err[next_obs].mean()) if np.any(next_obs) else 0.0
    occ_y_err = float(y_err[occ].mean()) if np.any(occ) else 0.0
    mean_act_delta = float(np.abs(np.diff(act)).mean()) if len(act) > 1 else 0.0

    return {
        "pcn_score": pts_pcn,
        "opp_score": pts_opp,
        "score_diff": pts_pcn - pts_opp,
        "point_win_rate": float(win_rate),
        "pcn_hits": n_pcn_hits,
        "opp_hits": n_opp_hits,
        "pcn_return_rate": float(pcn_return_rate),
        "opp_return_rate": float(opp_return_rate),
        "mean_rally_len": mean_rally,
        "max_rally_len": max_rally,
        "visible_y_mae": vis_y_err,
        "occluded_y_mae": occ_y_err,
        "mean_action_delta": mean_act_delta,
    }
