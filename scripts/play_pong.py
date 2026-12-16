#!/usr/bin/env python3
"""Interactive 1v1 Occluded Pong web arcade: YOU vs. your trained 3-Layer PCN (BPTT)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.pong import OccludedPongEnv, PongSample
from neurons.control import LinearActionX3, PongPCNAgent, PongPCNConfig
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig


class HumanVsPCNSession:
    """Thread-safe interactive Pong game session backed by a live PyTorch PongPCNAgent."""

    def __init__(self, ckpt_path: Path, seed: int = 2026) -> None:
        self.ckpt_path = ckpt_path
        self._lock = threading.Lock()
        self._base_seed = int(seed)
        self._match_num = 0

        data = torch.load(ckpt_path, map_location="cpu")
        self._ckpt = data
        cfg_dict = dict(data["pcn_config"])
        # Ensure tuples (torch.load preserves them, defensive cast just in case)
        for k in ("layer_dims", "hidden_dims", "dt_scales", "leaks", "horizons", "top_down_strengths"):
            if k in cfg_dict:
                cfg_dict[k] = tuple(cfg_dict[k])
        self.pcn_cfg = DeepNetworkConfig(**cfg_dict)
        self.dt = float(data.get("dt", 0.05))
        self.max_speed = float(data.get("max_speed", 1.6))
        self.paddle_half_h = float(data.get("paddle_half_h", 0.18))
        self.occ_half_width = float(data.get("occ_half_width", 0.45))
        self.motor_layer = int(data.get("motor_layer", -1))

        self.curtain_enabled = True
        self.online_learning = False
        self.ball_speed_scale = 1.0

        self._init_model_and_env(reload_weights=True)

    def _init_model_and_env(self, reload_weights: bool = False) -> None:
        if reload_weights or not hasattr(self, "agent"):
            self.pcn = DeepHierarchicalPCNet(self.pcn_cfg)
            self.pcn.load_state_dict(self._ckpt["pcn_state_dict"])
            self.motor = LinearActionX3(x3_dim=self.pcn_cfg.layer_dims[-1], action_dim=1)
            self.motor.load_state_dict(self._ckpt["motor_state_dict"])
            self.agent = PongPCNAgent(
                self.pcn,
                self.motor,
                PongPCNConfig(
                    motor_truncation_k=8,
                    pcn_lrs=(3e-4, 3e-4, 3e-4),
                    lr_motor=3e-4,
                    max_speed=self.max_speed,
                    y_limit=1.0 - self.paddle_half_h,
                    motor_layer=self.motor_layer,
                ),
            )

        self._match_num += 1
        occ_x = (-self.occ_half_width, self.occ_half_width) if self.curtain_enabled else (10.0, 10.0)
        self.env = OccludedPongEnv(
            num_steps=10_000_000,
            dt=self.dt,
            occluder_x=occ_x,
            paddle_half_h=self.paddle_half_h,
            max_paddle_speed=self.max_speed,
            opp_mode="reactive",
            opp_speed=self.max_speed,
            seed=self._base_seed + self._match_num,
        )
        self.sample: PongSample = self.env.reset()
        self.agent.reset(init_y=float(self.sample.pcn_y.item()))
        self.last_pred = [float(self.env.ball_pos[0]), float(self.env.ball_pos[1])]
        self.last_errors = [0.0, 0.0, 0.0]
        self.last_pcn_vy = 0.0
        self.human_hits = 0
        self.pcn_hits = 0
        self.max_rally = 0
        self.last_event = ""

    def reset(self, reload_weights: bool = False) -> dict:
        with self._lock:
            self._init_model_and_env(reload_weights=reload_weights)
            return self._snapshot(scored_by=None, pcn_hit=False, human_hit=False)

    def configure(self, curtain: bool | None = None, online_learning: bool | None = None, speed: float | None = None) -> dict:
        with self._lock:
            if curtain is not None:
                self.curtain_enabled = bool(curtain)
                self.env.occluder_x = (
                    (-self.occ_half_width, self.occ_half_width) if self.curtain_enabled else (10.0, 10.0)
                )
            if online_learning is not None:
                if self.online_learning and not bool(online_learning):
                    self.agent.flush()
                self.online_learning = bool(online_learning)
            if speed is not None:
                self.ball_speed_scale = float(np.clip(speed, 0.5, 1.5))
            return self._snapshot(scored_by=None, pcn_hit=False, human_hit=False)

    def step(self, human_vy: float | None = None, human_target_y: float | None = None) -> dict:
        with self._lock:
            env = self.env
            # Compute human left-paddle velocity from keyboard vy or mouse target_y
            if human_target_y is not None:
                ty = float(np.clip(human_target_y, -env.y_limit, env.y_limit))
                vy_human = float(np.clip(14.0 * (ty - env.opp_y), -self.max_speed, self.max_speed))
            else:
                vy_human = float(np.clip(human_vy or 0.0, -self.max_speed, self.max_speed))

            # Build current sample for PCN (respecting curtain toggle)
            obs_now = env._is_observed(float(env.ball_pos[0]))
            b_true = torch.tensor([[env.ball_pos[0], env.ball_pos[1]]], dtype=torch.float32)
            b_obs = b_true.clone() if obs_now else torch.zeros_like(b_true)
            sample = PongSample(
                step=env._step_idx,
                t=env._step_idx * self.dt,
                dt=self.dt,
                ball_obs=b_obs,
                ball_true=b_true,
                pcn_y=torch.tensor([[env.pcn_y]], dtype=torch.float32),
                opp_y=torch.tensor([[env.opp_y]], dtype=torch.float32),
                observed=obs_now,
            )

            # PCN chooses action causally
            pcn_act = self.agent.act(sample, train=self.online_learning)
            vy_pcn = float(pcn_act.detach().reshape(-1)[0].item())
            vy_pcn = max(-self.max_speed, min(self.max_speed, vy_pcn))
            self.last_pcn_vy = vy_pcn

            # Advance exact sub-stepped Pong physics with human left paddle + PCN right paddle
            sub_dt = (self.dt * self.ball_speed_scale) / float(env.substeps)
            pad_sub_dt = self.dt / float(env.substeps)
            wall_y = 1.0 - env.ball_radius
            pcn_hit = False
            human_hit = False
            scored_by: str | None = None

            for _ in range(env.substeps):
                env.pcn_y = float(np.clip(env.pcn_y + pad_sub_dt * vy_pcn, -env.y_limit, env.y_limit))
                env.opp_y = float(np.clip(env.opp_y + pad_sub_dt * vy_human, -env.y_limit, env.y_limit))

                prev_x = env.ball_pos[0]
                env.ball_pos[0] += sub_dt * env.ball_vel[0]
                env.ball_pos[1] += sub_dt * env.ball_vel[1]

                if env.ball_pos[1] > wall_y:
                    env.ball_pos[1] = 2.0 * wall_y - env.ball_pos[1]
                    env.ball_vel[1] = -abs(env.ball_vel[1])
                elif env.ball_pos[1] < -wall_y:
                    env.ball_pos[1] = -2.0 * wall_y - env.ball_pos[1]
                    env.ball_vel[1] = abs(env.ball_vel[1])

                hit_x_r = env.paddle_x - env.ball_radius
                if env.ball_vel[0] > 0.0 and prev_x <= hit_x_r and env.ball_pos[0] >= hit_x_r:
                    if abs(env.ball_pos[1] - env.pcn_y) <= (env.paddle_half_h + env.ball_radius):
                        env.ball_pos[0] = 2.0 * hit_x_r - env.ball_pos[0]
                        offset = float(np.clip((env.ball_pos[1] - env.pcn_y) / env.paddle_half_h, -1.0, 1.0))
                        new_vx = min(abs(env.ball_vel[0]) * env.speed_boost, env.max_ball_vx)
                        env.ball_vel[0] = -new_vx
                        new_vy = float(np.clip(env.ball_vel[1] + 1.15 * offset, -1.65, 1.65))
                        if abs(new_vy) < 0.30:
                            new_vy = 0.35 if new_vy >= 0.0 else -0.35
                        env.ball_vel[1] = new_vy
                        pcn_hit = True
                        env.rally_len += 1
                        self.pcn_hits += 1

                hit_x_l = -env.paddle_x + env.ball_radius
                if env.ball_vel[0] < 0.0 and prev_x >= hit_x_l and env.ball_pos[0] <= hit_x_l:
                    if abs(env.ball_pos[1] - env.opp_y) <= (env.paddle_half_h + env.ball_radius):
                        env.ball_pos[0] = 2.0 * hit_x_l - env.ball_pos[0]
                        offset = float(np.clip((env.ball_pos[1] - env.opp_y) / env.paddle_half_h, -1.0, 1.0))
                        new_vx = min(abs(env.ball_vel[0]) * env.speed_boost, env.max_ball_vx)
                        env.ball_vel[0] = new_vx
                        new_vy = float(np.clip(env.ball_vel[1] + 1.15 * offset, -1.65, 1.65))
                        if abs(new_vy) < 0.30:
                            new_vy = 0.35 if new_vy >= 0.0 else -0.35
                        env.ball_vel[1] = new_vy
                        human_hit = True
                        env.rally_len += 1
                        self.human_hits += 1

                if env.ball_pos[0] > 1.0 + env.ball_radius:
                    scored_by = "opp"  # Human (left) scored!
                    env.opp_score += 1
                    break
                if env.ball_pos[0] < -(1.0 + env.ball_radius):
                    scored_by = "pcn"  # PCN (right) scored!
                    env.pcn_score += 1
                    break

            self.max_rally = max(self.max_rally, env.rally_len)

            from neurons.benchmarks.pong import PongStepInfo

            b_next_true = torch.tensor([[env.ball_pos[0], env.ball_pos[1]]], dtype=torch.float32)
            next_obs = env._is_observed(float(env.ball_pos[0])) if scored_by is None else False
            b_next_obs = b_next_true.clone() if next_obs else torch.zeros_like(b_next_true)
            info = PongStepInfo(
                step=env._step_idx,
                t=(env._step_idx + 1) * self.dt,
                ball_next_true=b_next_true,
                ball_next_obs=b_next_obs,
                ball_vel_next=torch.tensor([[env.ball_vel[0], env.ball_vel[1]]], dtype=torch.float32),
                pcn_y_next=torch.tensor([[env.pcn_y]], dtype=torch.float32),
                opp_y_next=torch.tensor([[env.opp_y]], dtype=torch.float32),
                action=torch.tensor([[vy_pcn]], dtype=torch.float32),
                observed=obs_now,
                next_observed=next_obs,
                pcn_hit=pcn_hit,
                opp_hit=human_hit,
                scored_by=scored_by,
                pcn_score=env.pcn_score,
                opp_score=env.opp_score,
                rally_len=env.rally_len,
            )
            rec = self.agent.observe(info, train=self.online_learning)
            self.last_pred = [float(rec.ball_pred[0, 0].item()), float(rec.ball_pred[0, 1].item())]
            self.last_errors = [float(e) for e in rec.pcn_errors]

            if scored_by is not None:
                self.last_event = "YOU SCORED!" if scored_by == "opp" else "PCN SCORED!"
                env._serve()
            elif pcn_hit:
                self.last_event = "PCN SAVE!"
            elif human_hit:
                self.last_event = "NICE RETURN!"

            env._step_idx += 1
            return self._snapshot(scored_by=scored_by, pcn_hit=pcn_hit, human_hit=human_hit)

    def _snapshot(self, scored_by: str | None, pcn_hit: bool, human_hit: bool) -> dict:
        env = self.env
        obs = env._is_observed(float(env.ball_pos[0]))
        return {
            "bx": float(env.ball_pos[0]),
            "by": float(env.ball_pos[1]),
            "vx": float(env.ball_vel[0]),
            "vy": float(env.ball_vel[1]),
            "human_y": float(env.opp_y),
            "pcn_y": float(env.pcn_y),
            "pcn_vy": float(self.last_pcn_vy),
            "pred_x": float(self.last_pred[0]),
            "pred_y": float(self.last_pred[1]),
            "observed": obs,
            "curtain": self.curtain_enabled,
            "occ_lo": -self.occ_half_width,
            "occ_hi": self.occ_half_width,
            "paddle_half_h": self.paddle_half_h,
            "human_score": int(env.opp_score),
            "pcn_score": int(env.pcn_score),
            "rally": int(env.rally_len),
            "max_rally": int(self.max_rally),
            "human_hits": int(self.human_hits),
            "pcn_hits": int(self.pcn_hits),
            "errors": self.last_errors,
            "online_learning": self.online_learning,
            "speed_scale": self.ball_speed_scale,
            "scored_by": scored_by,
            "pcn_hit": pcn_hit,
            "human_hit": human_hit,
            "event": self.last_event,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Occluded Pong — YOU vs. 3-Layer PCN</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0e15;
    color: #e2e8f0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 100vh;
    padding: 18px 16px;
    user-select: none;
  }
  .header { text-align: center; margin-bottom: 12px; }
  .header h1 { font-size: 22px; font-weight: 800; letter-spacing: 0.4px; color: #f8fafc; }
  .header p { font-size: 13px; color: #94a3b8; margin-top: 4px; }
  .scoreboard {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 28px;
    background: #121722;
    border: 1px solid #263144;
    border-radius: 12px;
    padding: 10px 26px;
    margin-bottom: 12px;
    font-variant-numeric: tabular-nums;
  }
  .score-side { display: flex; align-items: baseline; gap: 10px; }
  .score-label { font-size: 12px; font-weight: 700; letter-spacing: 1px; }
  .you-col { color: #38bdf8; }
  .pcn-col { color: #fb7185; }
  .score-num { font-size: 32px; font-weight: 900; }
  .rally-pill {
    font-size: 13px;
    font-weight: 700;
    color: #fde047;
    background: rgba(253, 224, 71, 0.12);
    border: 1px solid rgba(253, 224, 71, 0.35);
    border-radius: 999px;
    padding: 4px 12px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 12px;
  }
  button {
    background: #1a2233;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 7px 13px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s;
  }
  button:hover { background: #243047; border-color: #60a5fa; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  button.warn-active { background: #b45309; border-color: #fbbf24; color: #fff; }
  label.slider-wrap {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    color: #cbd5e1;
    background: #121722;
    border: 1px solid #263144;
    border-radius: 8px;
    padding: 5px 11px;
  }
  .stage {
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 18px 50px rgba(0,0,0,0.55);
    border: 2px solid #2c384e;
    cursor: none;
  }
  canvas { display: block; background: #101520; }
  .hud {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 18px;
    margin-top: 12px;
    font-size: 12.5px;
    color: #94a3b8;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .hud span b { color: #e2e8f0; }
  .hint { margin-top: 8px; font-size: 12px; color: #64748b; }
</style>
</head>
<body>
  <div class="header">
    <h1>Occluded 1v1 Pong — YOU vs. 3-Layer PCN</h1>
    <p>Your trained 3-layer Continuous-Time Predictive Coding Network (24-24-24, BPTT, 25-param Linear(x3)) running live in PyTorch</p>
  </div>

  <div class="scoreboard">
    <div class="score-side">
      <span class="score-label you-col">YOU (LEFT)</span>
      <span id="sc-human" class="score-num you-col">0</span>
    </div>
    <span id="rally-pill" class="rally-pill">RALLY: 0</span>
    <div class="score-side">
      <span id="sc-pcn" class="score-num pcn-col">0</span>
      <span class="score-label pcn-col">3-LAYER PCN (RIGHT)</span>
    </div>
  </div>

  <div class="controls">
    <button id="btn-pause">Pause (Space)</button>
    <button id="btn-curtain" class="active">Curtain: ON</button>
    <button id="btn-belief" class="active">L1 Belief (+): ON</button>
    <button id="btn-xray">Show Hidden Ball: OFF</button>
    <button id="btn-learn">Live Learning: FROZEN</button>
    <label class="slider-wrap">
      Speed <input id="rng-speed" type="range" min="0.6" max="1.3" step="0.05" value="1.0" />
      <span id="lbl-speed">1.00×</span>
    </label>
    <button id="btn-reset">Reset Match</button>
  </div>

  <div class="stage">
    <canvas id="court" width="840" height="600"></canvas>
  </div>

  <div class="hud">
    <span>Max Rally: <b id="hud-maxrally">0</b></span>
    <span>PCN Return: <b id="hud-ret">—</b></span>
    <span>PCN vy: <b id="hud-vy">+0.00</b></span>
    <span>e1: <b id="hud-e1">0.0000</b></span>
    <span>e3: <b id="hud-e3">0.0000</b></span>
    <span id="hud-event" style="color:#fde047;font-weight:700;"></span>
  </div>
  <div class="hint">Controls: Move mouse over court (or touch/drag), or hold W/S or ↑/↓ arrows • Space to Pause • R to Reset</div>

<script>
const canvas = document.getElementById("court");
const ctx = canvas.getContext("2d");
const W = canvas.width, H = canvas.height;
const PAD = 28;
const CW = W - 2 * PAD, CH = H - 2 * PAD;

const toX = x => PAD + ((x + 1) * 0.5) * CW;
const toY = y => PAD + ((1 - y) * 0.5) * CH;
const fromCanvasY = cy => 1 - 2 * ((cy - PAD) / CH);

let state = null;
let paused = false;
let showBelief = true;
let showHiddenBall = false;
let curtainOn = true;
let liveLearn = false;
let mouseTargetY = null;
let keys = { up: false, down: false };
let trail = [];
let inflight = false;

window.addEventListener("keydown", e => {
  if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") { keys.up = true; mouseTargetY = null; e.preventDefault(); }
  if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") { keys.down = true; mouseTargetY = null; e.preventDefault(); }
  if (e.key === " ") { togglePause(); e.preventDefault(); }
  if (e.key === "r" || e.key === "R") { resetMatch(false); }
});
window.addEventListener("keyup", e => {
  if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") keys.up = false;
  if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") keys.down = false;
});
canvas.addEventListener("mousemove", e => {
  const rect = canvas.getBoundingClientRect();
  const cy = (e.clientY - rect.top) * (H / rect.height);
  mouseTargetY = Math.max(-1, Math.min(1, fromCanvasY(cy)));
});
canvas.addEventListener("touchmove", e => {
  const rect = canvas.getBoundingClientRect();
  const cy = (e.touches[0].clientY - rect.top) * (H / rect.height);
  mouseTargetY = Math.max(-1, Math.min(1, fromCanvasY(cy)));
  e.preventDefault();
}, { passive: false });

function togglePause() {
  paused = !paused;
  const b = document.getElementById("btn-pause");
  b.textContent = paused ? "Resume (Space)" : "Pause (Space)";
  b.classList.toggle("active", paused);
}

document.getElementById("btn-pause").onclick = togglePause;
document.getElementById("btn-curtain").onclick = async () => {
  curtainOn = !curtainOn;
  const b = document.getElementById("btn-curtain");
  b.textContent = curtainOn ? "Curtain: ON" : "Curtain: OFF";
  b.classList.toggle("active", curtainOn);
  await post("/api/config", { curtain: curtainOn });
};
document.getElementById("btn-belief").onclick = () => {
  showBelief = !showBelief;
  const b = document.getElementById("btn-belief");
  b.textContent = showBelief ? "L1 Belief (+): ON" : "L1 Belief (+): OFF";
  b.classList.toggle("active", showBelief);
};
document.getElementById("btn-xray").onclick = () => {
  showHiddenBall = !showHiddenBall;
  const b = document.getElementById("btn-xray");
  b.textContent = showHiddenBall ? "Show Hidden Ball: ON" : "Show Hidden Ball: OFF";
  b.classList.toggle("active", showHiddenBall);
};
document.getElementById("btn-learn").onclick = async () => {
  liveLearn = !liveLearn;
  const b = document.getElementById("btn-learn");
  b.textContent = liveLearn ? "Live Learning: ADAPTING!" : "Live Learning: FROZEN";
  b.classList.toggle("warn-active", liveLearn);
  await post("/api/config", { online_learning: liveLearn });
};
document.getElementById("rng-speed").oninput = async e => {
  const v = parseFloat(e.target.value);
  document.getElementById("lbl-speed").textContent = v.toFixed(2) + "×";
  await post("/api/config", { speed: v });
};
document.getElementById("btn-reset").onclick = () => resetMatch(false);

async function post(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {})
  });
  return res.json();
}

async function resetMatch(reloadWeights) {
  trail = [];
  state = await post("/api/reset", { reload_weights: !!reloadWeights });
  updateHUD();
}

function updateHUD() {
  if (!state) return;
  document.getElementById("sc-human").textContent = state.human_score;
  document.getElementById("sc-pcn").textContent = state.pcn_score;
  document.getElementById("rally-pill").textContent = "RALLY: " + state.rally;
  document.getElementById("hud-maxrally").textContent = state.max_rally;
  const denom = state.pcn_hits + state.human_score;
  document.getElementById("hud-ret").textContent = denom > 0 ? ((100 * state.pcn_hits / denom).toFixed(0) + "%") : "—";
  document.getElementById("hud-vy").textContent = (state.pcn_vy >= 0 ? "+" : "") + state.pcn_vy.toFixed(2);
  document.getElementById("hud-e1").textContent = state.errors[0].toFixed(4);
  document.getElementById("hud-e3").textContent = state.errors[2].toFixed(4);
  document.getElementById("hud-event").textContent = state.event || "";
}

async function tickPhysics() {
  if (paused || inflight || !state) return;
  inflight = true;
  try {
    let payload = {};
    if (mouseTargetY !== null) {
      payload.human_target_y = mouseTargetY;
    } else {
      let vy = 0;
      if (keys.up) vy += 1.6;
      if (keys.down) vy -= 1.6;
      payload.human_vy = vy;
    }
    const next = await post("/api/step", payload);
    if (next.scored_by) {
      trail = [];
    } else {
      trail.push([next.bx, next.by, next.observed]);
      if (trail.length > 22) trail.shift();
    }
    state = next;
    updateHUD();
  } finally {
    inflight = false;
  }
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  // Court background & border
  ctx.fillStyle = "#121722";
  ctx.fillRect(PAD, PAD, CW, CH);
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(PAD, PAD, CW, CH);

  // Center dashed line
  ctx.save();
  ctx.setLineDash([8, 8]);
  ctx.strokeStyle = "#2b3648";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(toX(0), PAD);
  ctx.lineTo(toX(0), PAD + CH);
  ctx.stroke();
  ctx.restore();

  if (state) {
    // Opaque mid-court curtain
    if (state.curtain) {
      const cx0 = toX(state.occ_lo), cx1 = toX(state.occ_hi);
      ctx.fillStyle = showHiddenBall ? "rgba(30, 41, 59, 0.55)" : "rgba(25, 34, 52, 0.94)";
      ctx.fillRect(cx0, PAD + 1, cx1 - cx0, CH - 2);
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(cx0, PAD + 1, cx1 - cx0, CH - 2);
      ctx.restore();
      ctx.fillStyle = "#93c5fd";
      ctx.font = "bold 12px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("OPAQUE MID-COURT CURTAIN", (cx0 + cx1) * 0.5, PAD + 22);
    }

    // Ball trail (hidden behind curtain unless X-Ray is enabled)
    if (trail.length > 1) {
      for (let i = 1; i < trail.length; i++) {
        const [x0, y0, o0] = trail[i - 1];
        const [x1, y1, o1] = trail[i];
        if (!o1 && state.curtain && !showHiddenBall) continue;
        const alpha = (i / trail.length) * (o1 ? 0.65 : 0.25);
        ctx.strokeStyle = `rgba(253, 224, 71, ${alpha})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(toX(x0), toY(y0));
        ctx.lineTo(toX(x1), toY(y1));
        ctx.stroke();
      }
    }

    // True ball (visible outside curtain, or translucent if X-Ray ON)
    if (state.observed || !state.curtain || showHiddenBall) {
      ctx.save();
      ctx.globalAlpha = state.observed ? 1.0 : 0.35;
      ctx.fillStyle = "#fde047";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(toX(state.bx), toY(state.by), 9.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // PCN Layer 1 internal ball belief g1(x1)
    if (showBelief) {
      const px = toX(Math.max(-1, Math.min(1, state.pred_x)));
      const py = toY(Math.max(-1, Math.min(1, state.pred_y)));
      ctx.strokeStyle = "#fb923c";
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(px - 10, py); ctx.lineTo(px + 10, py);
      ctx.moveTo(px, py - 10); ctx.lineTo(px, py + 10);
      ctx.stroke();
    }

    // Paddles
    const phPx = state.paddle_half_h * CH;
    const pwPx = 14;
    // Left paddle (YOU)
    const lx = toX(-0.92) - pwPx;
    const ly = toY(state.human_y) - phPx * 0.5;
    ctx.fillStyle = state.human_hit ? "#4ade80" : "#38bdf8";
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(lx, ly, pwPx, phPx, 6);
    ctx.fill();
    ctx.stroke();

    // Right paddle (3-Layer PCN)
    const rx = toX(0.92);
    const ry = toY(state.pcn_y) - phPx * 0.5;
    ctx.fillStyle = state.pcn_hit ? "#4ade80" : "#fb7185";
    ctx.strokeStyle = "#ffe4e6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(rx, ry, pwPx, phPx, 6);
    ctx.fill();
    ctx.stroke();

    if (paused) {
      ctx.fillStyle = "rgba(11, 14, 21, 0.65)";
      ctx.fillRect(PAD, PAD, CW, CH);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 28px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("PAUSED — Press Space to Resume", W * 0.5, H * 0.5);
    }
  }
  requestAnimationFrame(draw);
}

setInterval(tickPhysics, 50); // Exact dt = 0.05s (20 Hz continuous-time PCN ticks)
resetMatch(false).then(() => requestAnimationFrame(draw));
</script>
</body>
</html>
"""


def make_handler(session: HumanVsPCNSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
            if self.path == "/api/reset":
                self._send_json(session.reset(reload_weights=bool(payload.get("reload_weights", False))))
            elif self.path == "/api/config":
                self._send_json(
                    session.configure(
                        curtain=payload.get("curtain"),
                        online_learning=payload.get("online_learning"),
                        speed=payload.get("speed"),
                    )
                )
            elif self.path == "/api/step":
                self._send_json(
                    session.step(
                        human_vy=payload.get("human_vy"),
                        human_target_y=payload.get("human_target_y"),
                    )
                )
            else:
                self.send_error(404)

    return Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Play interactive 1v1 Occluded Pong against your trained 3-Layer PCN")
    p.add_argument("--checkpoint", type=str, default="outputs/pong_pw_x3_zs24k/pong_pcn.pt")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Run scripts/run_pong.py --save-checkpoint {ckpt} first."
        )
    session = HumanVsPCNSession(ckpt, seed=args.seed)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"Occluded Pong ready! Open http://{args.host}:{args.port} in your browser to play vs. your 3-Layer PCN.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
