"""Online policy head and sensorimotor tracking agents built on HierarchicalPCNet."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.benchmarks.ball_tracking import step_tracker
from neurons.benchmarks.cartpole import (
    CartPolePhysicsConfig,
    cartpole_position_obs,
    step_cartpole_rk4,
)
from neurons.benchmarks.pong import PongSample, PongStepInfo, step_paddle
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkState
from neurons.dynamics import MLPVectorField
from neurons.integrators import get_integrator, integrate_step
from neurons.learners.eprop import DeepEPropConfig, DeepEPropLearner
from neurons.learners.ipc import DeepIPCConfig, DeepIPCLearner
from neurons.learners.local_tbptt import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.model import HierarchicalPCNet


class TrackingPolicyHead(nn.Module):
    """Continuous velocity policy pi(x1, p, [g1(x1) - p]) -> (vx, vy) in [-max_speed, max_speed]^2."""

    def __init__(
        self,
        latent_dim: int,
        tracker_dim: int = 2,
        hidden_dim: int = 64,
        max_speed: float = 1.6,
        action_dim: int = 2,
        include_pred_delta: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.tracker_dim = int(tracker_dim)
        self.max_speed = float(max_speed)
        self.include_pred_delta = bool(include_pred_delta)
        in_dim = self.latent_dim + self.tracker_dim + (self.tracker_dim if self.include_pred_delta else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        # Small output init for smooth initial motion
        with torch.no_grad():
            last = self.net[-1]
            assert isinstance(last, nn.Linear)
            last.weight.mul_(0.1)
            last.bias.zero_()

    def forward(self, x1: Tensor, tracker_pos: Tensor, pred_pos: Tensor | None = None) -> Tensor:
        if self.include_pred_delta:
            if pred_pos is None:
                raise ValueError("pred_pos is required when include_pred_delta=True.")
            inp = torch.cat([x1, tracker_pos, pred_pos - tracker_pos], dim=-1)
        else:
            inp = torch.cat([x1, tracker_pos], dim=-1)
        return self.max_speed * torch.tanh(self.net(inp))


@dataclass
class OnlineTrackingConfig:
    """Hyperparameters for online PCN + differentiable policy-head ball tracking."""

    truncation_k: int = 5
    lr_pcn1: float = 3e-3
    lr_pcn2: float = 3e-3
    lr_policy: float = 3e-3
    grad_clip: float = 1.0
    max_speed: float = 1.6
    box_limit: float = 1.0
    action_reg: float = 1e-4
    smooth_reg: float = 1e-3
    use_imagined_occluded_loss: bool = False
    imagine_warmup_steps: int = 2000


@dataclass
class OnlineTrackingRecord:
    """Diagnostics returned at each online control step."""

    action: Tensor
    tracker_next: Tensor
    u_pred: Tensor
    x1: Tensor
    x2: Tensor
    e1: float
    e2: float
    policy_loss: float
    pcn_updated: bool
    policy_updated: bool


class OnlineTrackingAgent:
    """Couples a HierarchicalPCNet world model with an online velocity policy head.

    Gradient boundaries:
    - PCN layers 1 and 2 learn strictly via local predictive coding (`LocalTBPTTLearner`).
    - Policy head `pi(x1.detach(), p)` never backpropagates into `x1`, preserving local
      predictive coding while rolling through `K`-step differentiable tracker kinematics
      `p_{t+1} = clamp(p_t + dt * a_t, -1, 1)` on visible frames.
    """

    def __init__(
        self,
        model: HierarchicalPCNet,
        policy: TrackingPolicyHead,
        config: OnlineTrackingConfig | None = None,
    ) -> None:
        self.model = model
        self.policy = policy
        self.config = config or OnlineTrackingConfig()

        self.pcn_learner = LocalTBPTTLearner(
            model,
            LocalTBPTTConfig(
                truncation_k=self.config.truncation_k,
                lr1=self.config.lr_pcn1,
                lr2=self.config.lr_pcn2,
                grad_clip=self.config.grad_clip,
            ),
        )
        self.opt_policy = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr_policy)

        self._p_diff: Tensor | None = None
        self._prev_action: Tensor | None = None
        self._policy_losses: list[Tensor] = []
        self._chunk_steps = 0
        self.total_steps = 0
        self.policy_updates = 0

    def reset(self, init_pos: Tensor | None = None, batch_size: int = 1) -> None:
        self.pcn_learner.reset(batch_size=batch_size)
        device = next(self.policy.parameters()).device
        dtype = next(self.policy.parameters()).dtype
        if init_pos is None:
            self._p_diff = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        else:
            p = init_pos.detach().to(device=device, dtype=dtype)
            if p.ndim == 1:
                p = p.unsqueeze(0)
            self._p_diff = p.clone()
        self._prev_action = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        self._policy_losses.clear()
        self._chunk_steps = 0

    def _apply_policy_update(self) -> float:
        if not self._policy_losses:
            if self._p_diff is not None:
                self._p_diff = self._p_diff.detach()
            if self._prev_action is not None:
                self._prev_action = self._prev_action.detach()
            self._chunk_steps = 0
            return 0.0

        loss = torch.stack(self._policy_losses).mean()
        self.opt_policy.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.grad_clip)
        self.opt_policy.step()
        val = float(loss.detach().item())

        self._policy_losses.clear()
        self._chunk_steps = 0
        if self._p_diff is not None:
            self._p_diff = self._p_diff.detach()
        if self._prev_action is not None:
            self._prev_action = self._prev_action.detach()
        self.policy_updates += 1
        return val

    def step(
        self,
        ball_obs: Tensor,
        ball_next_obs: Tensor,
        dt: float,
        observed: bool = True,
        next_observed: bool = True,
        train: bool = True,
    ) -> OnlineTrackingRecord:
        """Advance PCN world model + policy by one step and optionally update online."""
        if self._p_diff is None:
            self.reset(batch_size=1 if ball_obs.ndim == 1 else ball_obs.shape[0])
        assert self._p_diff is not None and self._prev_action is not None

        if train:
            pcn_rec = self.pcn_learner.step(
                ball_obs,
                ball_next_obs,
                dt=dt,
                observed=observed,
                target_observed=next_observed,
                train_layer2=next_observed,
            )
            x1_det = pcn_rec.x1.detach()
            x2_det = pcn_rec.x2.detach()
            u_pred_det = pcn_rec.u_pred.detach()
            e1_val, e2_val, pcn_updated = pcn_rec.e1, pcn_rec.e2, pcn_rec.updated
        else:
            with torch.no_grad():
                u_in = ball_obs.unsqueeze(0) if ball_obs.ndim == 1 else ball_obs
                assert self.pcn_learner.state is not None
                next_st, out = self.model.step(self.pcn_learner.state, u_in, dt=dt, observed=observed)
                self.pcn_learner.state = next_st.detach()
                x1_det = next_st.x1.detach()
                x2_det = next_st.x2.detach()
                u_pred_det = out.u_pred.detach()
                u_tgt = ball_next_obs.unsqueeze(0) if ball_next_obs.ndim == 1 else ball_next_obs
                e1_val = float(F.mse_loss(u_pred_det, u_tgt).item())
                e2_val = float(F.mse_loss(out.x1_pred, out.x1_target).item())
                pcn_updated = False

        if not train:
            with torch.no_grad():
                action = self.policy(x1_det, self._p_diff, u_pred_det)
                p_next = step_tracker(
                    self._p_diff,
                    action,
                    dt=dt,
                    box_limit=self.config.box_limit,
                    max_speed=self.config.max_speed,
                )
                self._p_diff = p_next.detach()
                self._prev_action = action.detach()
            return OnlineTrackingRecord(
                action=action.detach(),
                tracker_next=p_next.detach(),
                u_pred=u_pred_det,
                x1=x1_det,
                x2=x2_det,
                e1=e1_val,
                e2=e2_val,
                policy_loss=0.0,
                pcn_updated=False,
                policy_updated=False,
            )

        # Differentiable tracking step through policy head
        action = self.policy(x1_det, self._p_diff, u_pred_det)
        p_next = step_tracker(
            self._p_diff,
            action,
            dt=dt,
            box_limit=self.config.box_limit,
            max_speed=self.config.max_speed,
        )

        u_tgt = ball_next_obs.unsqueeze(0) if ball_next_obs.ndim == 1 else ball_next_obs
        u_tgt = u_tgt.to(device=p_next.device, dtype=p_next.dtype)
        step_loss: Tensor | None = None
        if next_observed:
            step_loss = (
                F.mse_loss(p_next, u_tgt)
                + self.config.action_reg * (action**2).mean()
                + self.config.smooth_reg * ((action - self._prev_action) ** 2).mean()
            )
        elif (
            self.config.use_imagined_occluded_loss
            and self.total_steps >= self.config.imagine_warmup_steps
        ):
            step_loss = (
                F.mse_loss(p_next, u_pred_det)
                + self.config.action_reg * (action**2).mean()
                + self.config.smooth_reg * ((action - self._prev_action) ** 2).mean()
            )

        if step_loss is not None:
            self._policy_losses.append(step_loss)
            loss_val = float(step_loss.detach().item())
        else:
            loss_val = 0.0

        self._p_diff = p_next
        self._prev_action = action
        self._chunk_steps += 1
        self.total_steps += 1

        policy_updated = False
        if self._chunk_steps >= self.config.truncation_k:
            self._apply_policy_update()
            policy_updated = True

        return OnlineTrackingRecord(
            action=action.detach(),
            tracker_next=p_next.detach(),
            u_pred=u_pred_det,
            x1=x1_det,
            x2=x2_det,
            e1=e1_val,
            e2=e2_val,
            policy_loss=loss_val,
            pcn_updated=pcn_updated,
            policy_updated=policy_updated,
        )

    def flush(self) -> None:
        self.pcn_learner.flush()
        self._apply_policy_update()


class ReactiveTrackerBaseline:
    """Memoryless / constant-velocity reactive baseline for Benchmark 5 control comparisons.

    Modes:
    - `stop`: Proportional velocity toward `ball_obs` when visible; `a = (0, 0)` when occluded.
    - `coast`: Estimates ball velocity via finite differences when visible, coasts linearly
      through the occluder (cannot anticipate wall bounces inside the blind spot).
    """

    def __init__(self, mode: str = "stop", max_speed: float = 1.6, gain: float = 12.0) -> None:
        if mode not in ("stop", "coast"):
            raise ValueError(f"Unknown reactive baseline mode '{mode}'.")
        self.mode = mode
        self.max_speed = float(max_speed)
        self.gain = float(gain)
        self._est_pos: Tensor | None = None
        self._est_vel: Tensor = torch.zeros(1, 2)
        self._prev_obs_pos: Tensor | None = None

    def reset(self) -> None:
        self._est_pos = None
        self._est_vel = torch.zeros(1, 2)
        self._prev_obs_pos = None

    def act(self, ball_obs: Tensor, tracker_pos: Tensor, dt: float, observed: bool) -> Tensor:
        obs = ball_obs.unsqueeze(0) if ball_obs.ndim == 1 else ball_obs
        p = tracker_pos.unsqueeze(0) if tracker_pos.ndim == 1 else tracker_pos
        if observed:
            if self._prev_obs_pos is not None:
                self._est_vel = (obs - self._prev_obs_pos) / float(dt)
            self._prev_obs_pos = obs.clone()
            self._est_pos = obs.clone()
            target = self._est_pos + (float(dt) * self._est_vel if self.mode == "coast" else 0.0)
            vel = self.gain * (target - p) + (self._est_vel if self.mode == "coast" else 0.0)
            return torch.clamp(vel, -self.max_speed, self.max_speed)

        self._prev_obs_pos = None
        if self.mode == "stop" or self._est_pos is None:
            return torch.zeros_like(p)
        # Linear coast without wall-reflection knowledge
        self._est_pos = self._est_pos + float(dt) * self._est_vel
        vel = self.gain * (self._est_pos - p) + self._est_vel
        return torch.clamp(vel, -self.max_speed, self.max_speed)


class LinearActionX3(nn.Module):
    """Pure linear action readout directly on x3: a_t = (vx, vy) = W @ x3(t) + b.

    Exposes the same `.init_state()` / `.step()` interface as `MotorLayerX4` so
    `HierarchicalMotorTrackingAgent` learns ONLY the linear weights `(W, b)`.
    """

    def __init__(self, x3_dim: int = 24, action_dim: int = 2, init_scale: float = 0.1) -> None:
        super().__init__()
        self.x3_dim = int(x3_dim)
        self.x4_dim = int(x3_dim)
        self.action_dim = int(action_dim)
        self.action_head = nn.Linear(x3_dim, action_dim)
        with torch.no_grad():
            self.action_head.weight.mul_(init_scale)
            self.action_head.bias.zero_()

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        if device is None:
            device = self.action_head.weight.device
        if dtype is None:
            dtype = self.action_head.weight.dtype
        return torch.zeros(batch_size, self.x3_dim, device=device, dtype=dtype)

    def step(self, x4: Tensor, x3: Tensor, dt: float | Tensor) -> tuple[Tensor, Tensor]:
        return x3, self.action_head(x3)


class MotorLayerX4(nn.Module):
    """Continuous-time Layer 4 (`x4`) driven by `x3` with a pure linear action readout.

    When `observe_then_evolve=True` (matching Layers 1..3), `x4` first assimilates `x3`
    instantaneously (`x4+ = x4 + MLP([x4, x3])`) and then evolves under RK4 (`dx4/dt = f4(x4, 0)`).
    When `observe_then_evolve=False`, `x4` evolves directly under `dx4/dt = f4(x4, x3)`.
    Action: a_t = (vx, vy) = W_act @ x4(t) + b_act  (strictly linear combination of x4).
    """

    def __init__(
        self,
        x3_dim: int = 24,
        x4_dim: int = 24,
        hidden_dim: int = 64,
        action_dim: int = 2,
        dt_scale: float = 1.0,
        leak: float = 0.0,
        integrator: str = "rk4",
        output_init_scale: float = 0.1,
        observe_then_evolve: bool = False,
    ) -> None:
        super().__init__()
        self.x3_dim = int(x3_dim)
        self.x4_dim = int(x4_dim)
        self.action_dim = int(action_dim)
        self.observe_then_evolve = bool(observe_then_evolve)
        self.vector_field = MLPVectorField(
            state_dim=x4_dim,
            input_dim=x3_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            activation="tanh",
            dt_scale=dt_scale,
            leak=leak,
            output_init_scale=output_init_scale,
        )
        if self.observe_then_evolve:
            out_obs = nn.Linear(hidden_dim, x4_dim)
            nn.init.xavier_uniform_(out_obs.weight, gain=output_init_scale)
            nn.init.zeros_(out_obs.bias)
            self.obs_updater: nn.Module | None = nn.Sequential(
                nn.Linear(x4_dim + x3_dim, hidden_dim),
                nn.Tanh(),
                out_obs,
            )
        else:
            self.obs_updater = None
        self.action_head = nn.Linear(x4_dim, action_dim)
        with torch.no_grad():
            self.action_head.weight.mul_(0.1)
            self.action_head.bias.zero_()
        self._integrator = get_integrator(integrator)

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        return torch.zeros(batch_size, self.x4_dim, device=device, dtype=dtype)

    def step(self, x4: Tensor, x3: Tensor, dt: float | Tensor) -> tuple[Tensor, Tensor]:
        if self.obs_updater is not None:
            x4_post = x4 + self.obs_updater(torch.cat([x4, x3], dim=-1))
            x4_next = integrate_step(self._integrator, self.vector_field, x4_post, torch.zeros_like(x3), dt)
        else:
            x4_next = integrate_step(self._integrator, self.vector_field, x4, x3, dt)
        action = self.action_head(x4_next)
        return x4_next, action


@dataclass
class HierarchicalMotorConfig:
    """Hyperparameters for 4-layer sensorimotor PCN (x1 <-> x2 <-> x3 -> x4 -> Linear)."""

    pcn_truncation_k: int = 5
    motor_truncation_k: int = 10
    pcn_lrs: tuple[float, ...] = (3e-3, 3e-3, 3e-3)
    lr_motor: float = 3e-3
    grad_clip: float = 1.0
    max_speed: float = 1.6
    box_limit: float = 1.0
    action_reg: float = 1e-4
    smooth_reg: float = 1e-3
    speed_overflow_reg: float = 0.1
    attach_p_bptt: bool = True
    closed_loop_jacobian: bool = True
    use_efference_copy: bool = False
    motor_warmup_steps: int = 0
    train_upper_on_occlude: bool = False


@dataclass
class HierarchicalMotorRecord:
    """Diagnostics emitted at each step of the 4-layer x4 motor-hierarchy agent."""

    action: Tensor
    tracker_next: Tensor
    ball_pred: Tensor
    prop_pred: Tensor
    states: tuple[Tensor, ...]  # (x1, x2, x3, x4)
    pcn_errors: tuple[float, ...]
    motor_loss: float
    pcn_updated: bool
    motor_updated: bool


class HierarchicalMotorTrackingAgent:
    """4-layer sensorimotor hierarchy: x1 <-> x2 <-> x3 (local PCN) -> x4 -> Linear(x4) = (vx, vy).

    - Sensory input `u_t = [ball_obs (2), tracker_pos (2)]` enters `x1` with channel masking
      so vision coasts through the blind spot while proprioception stays live.
    - Layers 1..3 train strictly via local detached predictive coding (TBPTT, K=pcn_truncation_k).
    - Layer 4 (`x4`) takes ONLY `x3.detach()` as input, evolves in continuous time, and
      emits `(vx, vy)` via a pure linear combination `W @ x4 + b`.
    - `x4` and `W` are trained online by BPTT through the visible-only ball tracking loss.
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_x4: MotorLayerX4 | LinearActionX3,
        config: HierarchicalMotorConfig | None = None,
    ) -> None:
        self.config = config or HierarchicalMotorConfig()
        expected_in = 6 if self.config.use_efference_copy else 4
        if sensory_pcn.config.input_dim != expected_in:
            raise ValueError(
                f"sensory_pcn.config.input_dim must be {expected_in}, got {sensory_pcn.config.input_dim}"
            )
        if motor_x4.x3_dim != sensory_pcn.config.layer_dims[-1]:
            raise ValueError(
                f"motor_x4.x3_dim ({motor_x4.x3_dim}) must match top sensory layer dim ({sensory_pcn.config.layer_dims[-1]})"
            )
        self.sensory_pcn = sensory_pcn
        self.motor_x4 = motor_x4

        L = sensory_pcn.num_levels
        if len(self.config.pcn_lrs) != L:
            raise ValueError(f"pcn_lrs length ({len(self.config.pcn_lrs)}) must match num_levels ({L})")
        self.pcn_opts = [
            torch.optim.Adam(sensory_pcn.layer_parameters(l_idx), lr=self.config.pcn_lrs[l_idx])
            for l_idx in range(L)
        ]
        self.motor_opt = torch.optim.Adam(motor_x4.parameters(), lr=self.config.lr_motor)

        self._pcn_state: DeepNetworkState | None = None
        self._x4: Tensor | None = None
        self._p_diff: Tensor | None = None
        self._prev_action: Tensor | None = None
        self._pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        self._motor_buf: list[Tensor] = []
        self._pcn_window = 0
        self._motor_window = 0
        self.total_steps = 0
        self.pcn_updates = 0
        self.motor_updates = 0

    def reset(self, init_pos: Tensor | None = None, batch_size: int = 1) -> None:
        device = next(self.sensory_pcn.parameters()).device
        dtype = next(self.sensory_pcn.parameters()).dtype
        self._pcn_state = self.sensory_pcn.init_state(batch_size=batch_size, device=device, dtype=dtype)
        self._x4 = self.motor_x4.init_state(batch_size=batch_size, device=device, dtype=dtype)
        if init_pos is None:
            self._p_diff = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        else:
            p = init_pos.detach().to(device=device, dtype=dtype)
            if p.ndim == 1:
                p = p.unsqueeze(0)
            self._p_diff = p.clone()
        self._prev_action = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        for buf in self._pcn_bufs:
            buf.clear()
        self._motor_buf.clear()
        self._pcn_window = 0
        self._motor_window = 0

    def _flush_pcn(self) -> bool:
        did = False
        for l_idx, (opt, buf) in enumerate(zip(self.pcn_opts, self._pcn_bufs)):
            if not buf:
                continue
            loss = torch.stack(buf).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.sensory_pcn.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            buf.clear()
            did = True
        self._pcn_window = 0
        if self._pcn_state is not None:
            self._pcn_state = self._pcn_state.detach()
        if did:
            self.pcn_updates += 1
        return did

    def _flush_motor(self) -> bool:
        did = False
        if self._motor_buf:
            loss = torch.stack(self._motor_buf).mean()
            self.motor_opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.motor_x4.parameters(), self.config.grad_clip)
            self.motor_opt.step()
            self._motor_buf.clear()
            self.motor_updates += 1
            did = True
        self._motor_window = 0
        if self._x4 is not None:
            self._x4 = self._x4.detach()
        if self._p_diff is not None:
            self._p_diff = self._p_diff.detach()
        if self._prev_action is not None:
            self._prev_action = self._prev_action.detach()
        return did

    def _flush_coupled(self) -> tuple[bool, bool]:
        """Compute exact local PCN grads and closed-loop motor BPTT grads before stepping."""
        pcn_grads: list[tuple[Tensor, ...] | None] = []
        for l_idx, buf in enumerate(self._pcn_bufs):
            if not buf:
                pcn_grads.append(None)
                continue
            loss_l = torch.stack(buf).mean()
            params_l = list(self.sensory_pcn.layer_parameters(l_idx))
            has_more = bool(self._motor_buf) or any(self._pcn_bufs[j] for j in range(l_idx + 1, len(self._pcn_bufs)))
            g_l = torch.autograd.grad(loss_l, params_l, retain_graph=has_more, allow_unused=True)
            pcn_grads.append(g_l)

        motor_grads: tuple[Tensor | None, ...] | None = None
        if self._motor_buf:
            loss_m = torch.stack(self._motor_buf).mean()
            params_m = list(self.motor_x4.parameters())
            motor_grads = torch.autograd.grad(loss_m, params_m, retain_graph=False, allow_unused=True)

        pcn_did = False
        for l_idx, (opt, g_l) in enumerate(zip(self.pcn_opts, pcn_grads)):
            if g_l is None:
                continue
            opt.zero_grad(set_to_none=True)
            for p, g in zip(self.sensory_pcn.layer_parameters(l_idx), g_l):
                if g is not None:
                    p.grad = g
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.sensory_pcn.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            self._pcn_bufs[l_idx].clear()
            pcn_did = True

        motor_did = False
        if motor_grads is not None:
            self.motor_opt.zero_grad(set_to_none=True)
            for p, g in zip(self.motor_x4.parameters(), motor_grads):
                if g is not None:
                    p.grad = g
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.motor_x4.parameters(), self.config.grad_clip)
            self.motor_opt.step()
            self._motor_buf.clear()
            self.motor_updates += 1
            motor_did = True

        if pcn_did:
            self.pcn_updates += 1
        self._pcn_window = 0
        self._motor_window = 0
        if self._pcn_state is not None:
            self._pcn_state = self._pcn_state.detach()
        if self._x4 is not None:
            self._x4 = self._x4.detach()
        if self._p_diff is not None:
            self._p_diff = self._p_diff.detach()
        if self._prev_action is not None:
            self._prev_action = self._prev_action.detach()
        return pcn_did, motor_did

    def flush(self) -> None:
        if self.config.closed_loop_jacobian:
            self._flush_coupled()
        else:
            self._flush_pcn()
            self._flush_motor()

    def step(
        self,
        ball_obs: Tensor,
        ball_next_obs: Tensor,
        dt: float,
        observed: bool = True,
        next_observed: bool = True,
        train: bool = True,
        train_pcn: bool = True,
    ) -> HierarchicalMotorRecord:
        if self._pcn_state is None or self._x4 is None or self._p_diff is None:
            bsz = 1 if ball_obs.ndim == 1 else ball_obs.shape[0]
            self.reset(batch_size=bsz)
        assert self._pcn_state is not None and self._x4 is not None
        assert self._p_diff is not None and self._prev_action is not None

        device = self._p_diff.device
        dtype = self._p_diff.dtype
        b_now = (ball_obs.unsqueeze(0) if ball_obs.ndim == 1 else ball_obs).to(device=device, dtype=dtype)
        b_nxt = (ball_next_obs.unsqueeze(0) if ball_next_obs.ndim == 1 else ball_next_obs).to(device=device, dtype=dtype)

        # Sensory input u_t = [ball_obs, tracker_pos (, efference_copy)] with channel mask
        vis_val = 1.0 if observed else 0.0
        nxt_vis_val = 1.0 if next_observed else 0.0
        p_in_u = self._p_diff if (train and self.config.closed_loop_jacobian) else self._p_diff.detach()
        if self.config.use_efference_copy:
            eff = torch.clamp(self._prev_action.detach(), -self.config.max_speed, self.config.max_speed)
            u_t = torch.cat([b_now, p_in_u, eff], dim=-1)
            obs_mask = torch.tensor([[vis_val, vis_val, 1.0, 1.0, 1.0, 1.0]], device=device, dtype=dtype)
            target_mask = torch.tensor([[nxt_vis_val, nxt_vis_val, 1.0, 1.0, 0.0, 0.0]], device=device, dtype=dtype)
        else:
            u_t = torch.cat([b_now, p_in_u], dim=-1)
            obs_mask = torch.tensor([[vis_val, vis_val, 1.0, 1.0]], device=device, dtype=dtype)
            target_mask = torch.tensor([[nxt_vis_val, nxt_vis_val, 1.0, 1.0]], device=device, dtype=dtype)

        if not train:
            with torch.no_grad():
                self._pcn_state, pcn_out = self.sensory_pcn.step(
                    self._pcn_state, u_t, dt=dt, observed=observed, obs_mask=obs_mask
                )
                self._pcn_state = self._pcn_state.detach()
                x3_det = self._pcn_state.states[-1].detach()
                self._x4, raw_action = self.motor_x4.step(self._x4, x3_det, dt=dt)
                self._x4 = self._x4.detach()
                action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
                p_next = step_tracker(
                    self._p_diff,
                    action_clamped,
                    dt=dt,
                    box_limit=self.config.box_limit,
                    max_speed=self.config.max_speed,
                )
                self._p_diff = p_next.detach()
                self._prev_action = action_clamped.detach()

                if self.config.use_efference_copy:
                    u_next = torch.cat([b_nxt, p_next.detach(), action_clamped.detach()], dim=-1)
                else:
                    u_next = torch.cat([b_nxt, p_next.detach()], dim=-1)
                errs = [
                    float((((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum().item() / target_mask.sum().item())
                ]
                for l_idx in range(1, self.sensory_pcn.num_levels):
                    tgt = pcn_out.targets[l_idx]
                    assert tgt is not None
                    errs.append(float(F.mse_loss(pcn_out.preds[l_idx], tgt).item()))

            return HierarchicalMotorRecord(
                action=action_clamped.detach(),
                tracker_next=p_next.detach(),
                ball_pred=pcn_out.preds[0][:, :2].detach(),
                prop_pred=pcn_out.preds[0][:, 2:].detach(),
                states=tuple(x.detach() for x in self._pcn_state.states) + (self._x4.detach(),),
                pcn_errors=tuple(errs),
                motor_loss=0.0,
                pcn_updated=False,
                motor_updated=False,
            )

        # 1. Advance sensory PCN (x1 <-> x2 <-> x3)
        detach_il = not self.config.closed_loop_jacobian
        self._pcn_state, pcn_out = self.sensory_pcn.step(
            self._pcn_state,
            u_t,
            dt=dt,
            observed=observed,
            obs_mask=obs_mask,
            detach_interlayer=detach_il,
        )
        x3_in = self._pcn_state.states[-1].detach() if detach_il else self._pcn_state.states[-1]

        # 2. Advance Layer 4 (x4) taking ONLY x3 as input; pure linear readout -> (vx, vy)
        x4_next, raw_action = self.motor_x4.step(self._x4, x3_in, dt=dt)
        action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
        p_base = self._p_diff if self.config.attach_p_bptt else self._p_diff.detach()
        p_next_diff = step_tracker(
            p_base,
            action_clamped,
            dt=dt,
            box_limit=self.config.box_limit,
            max_speed=self.config.max_speed,
        )
        p_next = p_next_diff.detach()

        # 3. Record local predictive coding losses for layers 1..3
        if self.config.use_efference_copy:
            u_next = torch.cat([b_nxt, p_next.detach(), action_clamped.detach()], dim=-1)
        else:
            u_next = torch.cat([b_nxt, p_next.detach()], dim=-1)
        errs = []
        e0 = (((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum() / torch.clamp(target_mask.sum(), min=1.0)
        if train_pcn:
            self._pcn_bufs[0].append(e0)
        errs.append(float(e0.detach().item()))

        train_upper = train_pcn and (next_observed or self.config.train_upper_on_occlude)
        for l_idx in range(1, self.sensory_pcn.num_levels):
            tgt = pcn_out.targets[l_idx]
            assert tgt is not None
            e_l = F.mse_loss(pcn_out.preds[l_idx], tgt)
            if train_upper:
                self._pcn_bufs[l_idx].append(e_l)
            errs.append(float(e_l.detach().item()))

        # 4. Record BPTT motor loss for (x4, linear action_head) ONLY when ball is visible
        motor_loss_val = 0.0
        if next_observed and self.total_steps >= self.config.motor_warmup_steps:
            overflow = F.relu(raw_action.abs() - self.config.max_speed).pow(2).mean()
            m_loss = (
                F.mse_loss(p_next_diff, b_nxt)
                + self.config.action_reg * (raw_action**2).mean()
                + self.config.smooth_reg * ((raw_action - self._prev_action) ** 2).mean()
                + self.config.speed_overflow_reg * overflow
            )
            self._motor_buf.append(m_loss)
            motor_loss_val = float(m_loss.detach().item())

        self._x4 = x4_next
        # Keep true clamped env position synced in value while carrying exact BPTT grad graph
        if self.config.attach_p_bptt:
            self._p_diff = p_next_diff + (p_next - p_next_diff.detach())
        else:
            self._p_diff = p_next
        self._prev_action = raw_action

        self._pcn_window += 1
        self._motor_window += 1
        self.total_steps += 1
        if self.config.closed_loop_jacobian:
            if self._motor_window >= self.config.motor_truncation_k:
                pcn_updated, motor_updated = self._flush_coupled()
            else:
                pcn_updated, motor_updated = False, False
        else:
            pcn_updated = self._flush_pcn() if self._pcn_window >= self.config.pcn_truncation_k else False
            motor_updated = self._flush_motor() if self._motor_window >= self.config.motor_truncation_k else False

        return HierarchicalMotorRecord(
            action=action_clamped.detach(),
            tracker_next=p_next.detach(),
            ball_pred=pcn_out.preds[0][:, :2].detach(),
            prop_pred=pcn_out.preds[0][:, 2:].detach(),
            states=tuple(x.detach() for x in self._pcn_state.states) + (self._x4.detach(),),
            pcn_errors=tuple(errs),
            motor_loss=motor_loss_val,
            pcn_updated=pcn_updated,
            motor_updated=motor_updated,
        )



@dataclass
class IPCMotorConfig:
    """Hyperparameters for BPTT-free iPC sensorimotor tracking (1-step PC + 1-step delta rule)."""

    pcn_lrs: tuple[float, ...] = (1.5e-3, 1.5e-3, 1.5e-3)
    lr_motor: float = 1.5e-3
    grad_clip: float = 1.0
    max_speed: float = 1.6
    box_limit: float = 1.0
    action_reg: float = 1e-4
    smooth_reg: float = 1e-4
    speed_overflow_reg: float = 1e-2
    infer_steps: int = 0
    infer_lr: float = 0.05
    update_every: int = 1
    motor_warmup_steps: int = 0
    train_upper_on_occlude: bool = False


class IPCMotorTrackingAgent:
    """3-layer iPC sensory hierarchy + 1-step local delta-rule motor readout (ZERO BPTT).

    - Sensory layers `x1 <-> x2 <-> x3` train strictly via 1-step local `DeepIPCLearner`.
    - Motor head (`LinearActionX3` or `MotorLayerX4`) trains strictly via a 1-step local
      tracking delta rule from detached `(x3, p_t, prev_action)` — zero temporal unrolling.
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_x4: MotorLayerX4 | LinearActionX3,
        config: IPCMotorConfig | None = None,
    ) -> None:
        self.config = config or IPCMotorConfig()
        if sensory_pcn.config.input_dim != 4:
            raise ValueError(f"sensory_pcn.config.input_dim must be 4, got {sensory_pcn.config.input_dim}")
        if motor_x4.x3_dim != sensory_pcn.config.layer_dims[-1]:
            raise ValueError("motor_x4.x3_dim must match top sensory layer dim")
        self.sensory_pcn = sensory_pcn
        self.motor_x4 = motor_x4

        self.pcn_learner = DeepIPCLearner(
            sensory_pcn,
            DeepIPCConfig(
                lrs=self.config.pcn_lrs,
                grad_clip=self.config.grad_clip,
                infer_steps=self.config.infer_steps,
                infer_lr=self.config.infer_lr,
                update_every=self.config.update_every,
            ),
        )
        self.pcn_opts = self.pcn_learner.opts
        self.motor_opt = torch.optim.Adam(motor_x4.parameters(), lr=self.config.lr_motor)

        self._x4: Tensor | None = None
        self._p: Tensor | None = None
        self._prev_action: Tensor | None = None
        self._motor_accum_grads: list[Tensor] | None = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.total_steps = 0
        self.pcn_updates = 0
        self.motor_updates = 0

    def reset(self, init_pos: Tensor | None = None, batch_size: int = 1) -> None:
        device = next(self.sensory_pcn.parameters()).device
        dtype = next(self.sensory_pcn.parameters()).dtype
        self.pcn_learner.reset(batch_size=batch_size, device=device)
        self._x4 = self.motor_x4.init_state(batch_size=batch_size, device=device, dtype=dtype)
        if init_pos is None:
            self._p = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        else:
            p = init_pos.detach().to(device=device, dtype=dtype)
            self._p = p.unsqueeze(0).clone() if p.ndim == 1 else p.clone()
        self._prev_action = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        self._motor_accum_grads = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.motor_opt.zero_grad(set_to_none=True)

    def _flush_motor(self) -> bool:
        if self._motor_accum_count == 0 or self._motor_accum_grads is None:
            self._motor_step_in_window = 0
            return False
        self.motor_opt.zero_grad(set_to_none=True)
        inv_cnt = 1.0 / float(self._motor_accum_count)
        for p, g in zip(self.motor_x4.parameters(), self._motor_accum_grads):
            p.grad = g * inv_cnt
        if self.config.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.motor_x4.parameters(), self.config.grad_clip)
        self.motor_opt.step()
        self._motor_accum_grads = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.motor_updates += 1
        return True

    def flush(self) -> None:
        if self.pcn_learner.flush():
            self.pcn_updates += 1
        self._flush_motor()

    def step(
        self,
        ball_obs: Tensor,
        ball_next_obs: Tensor,
        dt: float,
        observed: bool = True,
        next_observed: bool = True,
        train: bool = True,
        train_pcn: bool = True,
    ) -> HierarchicalMotorRecord:
        if self.pcn_learner.state is None or self._x4 is None or self._p is None:
            bsz = 1 if ball_obs.ndim == 1 else ball_obs.shape[0]
            self.reset(batch_size=bsz)
        assert self.pcn_learner.state is not None and self._x4 is not None
        assert self._p is not None and self._prev_action is not None

        device = self._p.device
        dtype = self._p.dtype
        b_now = (ball_obs.unsqueeze(0) if ball_obs.ndim == 1 else ball_obs).to(device=device, dtype=dtype)
        b_nxt = (ball_next_obs.unsqueeze(0) if ball_next_obs.ndim == 1 else ball_next_obs).to(device=device, dtype=dtype)

        vis_val = 1.0 if observed else 0.0
        nxt_vis_val = 1.0 if next_observed else 0.0
        u_t = torch.cat([b_now, self._p.detach()], dim=-1)
        obs_mask = torch.tensor([[vis_val, vis_val, 1.0, 1.0]], device=device, dtype=dtype)
        target_mask = torch.tensor([[nxt_vis_val, nxt_vis_val, 1.0, 1.0]], device=device, dtype=dtype)

        if not train:
            with torch.no_grad():
                next_st, pcn_out = self.sensory_pcn.step(
                    self.pcn_learner.state.detach(), u_t, dt=dt, observed=observed, obs_mask=obs_mask
                )
                self.pcn_learner.state = next_st.detach()
                x3_det = next_st.states[-1].detach()
                self._x4, raw_action = self.motor_x4.step(self._x4.detach(), x3_det, dt=dt)
                self._x4 = self._x4.detach()
                action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
                p_next = step_tracker(
                    self._p.detach(),
                    action_clamped,
                    dt=dt,
                    box_limit=self.config.box_limit,
                    max_speed=self.config.max_speed,
                )
                self._p = p_next.detach()
                self._prev_action = action_clamped.detach()

                u_next = torch.cat([b_nxt, p_next.detach()], dim=-1)
                errs = [
                    float((((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum().item() / target_mask.sum().item())
                ]
                for l_idx in range(1, self.sensory_pcn.num_levels):
                    tgt = pcn_out.targets[l_idx]
                    assert tgt is not None
                    errs.append(float(F.mse_loss(pcn_out.preds[l_idx], tgt).item()))

            return HierarchicalMotorRecord(
                action=action_clamped.detach(),
                tracker_next=p_next.detach(),
                ball_pred=pcn_out.preds[0][:, :2].detach(),
                prop_pred=pcn_out.preds[0][:, 2:].detach(),
                states=tuple(x.detach() for x in self.pcn_learner.state.states) + (self._x4.detach(),),
                pcn_errors=tuple(errs),
                motor_loss=0.0,
                pcn_updated=False,
                motor_updated=False,
            )

        # 1. Advance sensory PCN (1-step from strictly detached state)
        prev_pcn_state = self.pcn_learner.state.detach()
        if train_pcn:
            next_st, pcn_out = self.sensory_pcn.step(
                prev_pcn_state, u_t, dt=dt, observed=observed, obs_mask=obs_mask, detach_interlayer=True
            )
            x3_det = next_st.states[-1].detach()
        else:
            with torch.no_grad():
                next_st, pcn_out = self.sensory_pcn.step(
                    prev_pcn_state, u_t, dt=dt, observed=observed, obs_mask=obs_mask, detach_interlayer=True
                )
                x3_det = next_st.states[-1].detach()

        # 2. Motor step from strictly detached (x4, x3, p_t, prev_action) — zero BPTT!
        # Use straight-through clamps so hitting a wall/speed limit never deadlocks the escape gradient.
        x4_next, raw_action = self.motor_x4.step(self._x4.detach(), x3_det, dt=dt)
        action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
        action_st = raw_action + (action_clamped - raw_action).detach()
        p_unclamped = self._p.detach() + float(dt) * action_st
        p_next = torch.clamp(p_unclamped, -self.config.box_limit, self.config.box_limit).detach()
        p_next_diff = p_unclamped + (p_next - p_unclamped).detach()

        # 3. 1-step local sensory PCN update
        u_next = torch.cat([b_nxt, p_next], dim=-1)
        if train_pcn and self.config.infer_steps > 0:
            relaxed = self.pcn_learner._relax_states(next_st.states, u_next, next_observed, target_mask)
            final_states = tuple(
                x_raw + (x_rel - x_raw.detach()) for x_raw, x_rel in zip(next_st.states, relaxed)
            )
            preds = tuple(
                self.sensory_pcn.layers[l_idx].predict(final_states[l_idx])  # type: ignore[operator]
                for l_idx in range(self.sensory_pcn.num_levels)
            )
            targets = tuple(
                None if l_idx == 0 else final_states[l_idx - 1].detach()
                for l_idx in range(self.sensory_pcn.num_levels)
            )
            next_histories = tuple(
                prev_pcn_state.histories[l_idx][1:] + (final_states[l_idx].detach(),)
                for l_idx in range(self.sensory_pcn.num_levels - 1)
            )
            self.pcn_learner.state = DeepNetworkState(
                states=tuple(x.detach() for x in final_states),
                histories=next_histories,
            )
        else:
            preds = pcn_out.preds
            targets = pcn_out.targets
            self.pcn_learner.state = next_st.detach()

        errs: list[float] = []
        e0 = (((preds[0] - u_next) ** 2) * target_mask).sum() / torch.clamp(target_mask.sum(), min=1.0)
        if train_pcn:
            self.pcn_learner._accumulate_layer_grads(0, e0)
        errs.append(float(e0.detach().item()))

        train_upper = train_pcn and (next_observed or self.config.train_upper_on_occlude)
        for l_idx in range(1, self.sensory_pcn.num_levels):
            tgt = targets[l_idx]
            assert tgt is not None
            e_l = F.mse_loss(preds[l_idx], tgt)
            if train_upper:
                self.pcn_learner._accumulate_layer_grads(l_idx, e_l)
            errs.append(float(e_l.detach().item()))

        pcn_updated = False
        if train_pcn:
            self.pcn_learner._step_in_window += 1
            self.pcn_learner.step_count += 1
            if self.pcn_learner._step_in_window >= self.config.update_every:
                pcn_updated = self.pcn_learner.flush()
                if pcn_updated:
                    self.pcn_updates += 1

        # 4. 1-step local motor delta rule (only when ball is visible)
        motor_loss_val = 0.0
        if next_observed and self.total_steps >= self.config.motor_warmup_steps:
            overflow = F.relu(raw_action.abs() - self.config.max_speed).pow(2).mean()
            m_loss = (
                F.mse_loss(p_next_diff, b_nxt)
                + self.config.action_reg * (raw_action**2).mean()
                + self.config.smooth_reg * ((raw_action - self._prev_action.detach()) ** 2).mean()
                + self.config.speed_overflow_reg * overflow
            )
            params_m = list(self.motor_x4.parameters())
            grads_m = torch.autograd.grad(m_loss, params_m, retain_graph=False, allow_unused=True)
            if self._motor_accum_grads is None:
                self._motor_accum_grads = [
                    torch.zeros_like(p) if g is None else g.detach().clone()
                    for p, g in zip(params_m, grads_m)
                ]
            else:
                for i, g in enumerate(grads_m):
                    if g is not None:
                        self._motor_accum_grads[i].add_(g.detach())
            self._motor_accum_count += 1
            motor_loss_val = float(m_loss.detach().item())

        # Strictly detach every state before next timestep (zero BPTT)
        self._x4 = x4_next.detach()
        self._p = p_next.detach()
        self._prev_action = raw_action.detach()

        self._motor_step_in_window += 1
        self.total_steps += 1
        motor_updated = False
        if self._motor_step_in_window >= self.config.update_every:
            motor_updated = self._flush_motor()

        return HierarchicalMotorRecord(
            action=action_clamped.detach(),
            tracker_next=p_next.detach(),
            ball_pred=preds[0][:, :2].detach(),
            prop_pred=preds[0][:, 2:].detach(),
            states=tuple(x.detach() for x in self.pcn_learner.state.states) + (self._x4.detach(),),
            pcn_errors=tuple(errs),
            motor_loss=motor_loss_val,
            pcn_updated=pcn_updated,
            motor_updated=motor_updated,
        )


@dataclass
class EPropMotorConfig:
    """Hyperparameters for BPTT-free forward-mode e-prop sensorimotor tracking."""

    pcn_lrs: tuple[float, ...] = (1.5e-3, 1.5e-3, 1.5e-3)
    lr_motor: float = 1.5e-3
    pcn_gammas: tuple[float, ...] = (0.7, 0.7, 0.7)
    gamma_motor: float = 0.6
    grad_clip: float = 1.0
    max_speed: float = 1.6
    box_limit: float = 1.0
    action_reg: float = 1e-4
    smooth_reg: float = 5e-4
    speed_overflow_reg: float = 1e-2
    update_every: int = 1
    motor_warmup_steps: int = 0
    train_upper_on_occlude: bool = False


class EPropMotorTrackingAgent:
    """3-layer e-prop PCN + forward-mode eligibility-trace Linear(x3) tracker (ZERO BPTT).

    Runs 100% under `torch.no_grad()`:
    - Sensory layers `x1 <-> x2 <-> x3` learn via forward-mode `DeepEPropLearner`.
    - Motor readout `a_t = W @ x3(t) + b` learns via exact per-axis forward-mode kinematics
      eligibility traces:
        `e_x3[i](t) = gamma_m * m_wall[i](t) * e_x3[i](t - dt) + dt * m_act[i](t) * x3(t)`
        `e_b[i](t)  = gamma_m * m_wall[i](t) * e_b[i](t - dt)  + dt * m_act[i](t)`
      multiplied by the instantaneous visible tracking error `delta_p(t) = (p_{t+1} - b_{t+1})`.
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_x3: LinearActionX3,
        config: EPropMotorConfig | None = None,
    ) -> None:
        self.config = config or EPropMotorConfig()
        if not isinstance(motor_x3, LinearActionX3):
            raise TypeError(f"EPropMotorTrackingAgent requires LinearActionX3, got {type(motor_x3).__name__}")
        if sensory_pcn.config.input_dim != 4:
            raise ValueError(f"sensory_pcn.config.input_dim must be 4, got {sensory_pcn.config.input_dim}")
        if motor_x3.x3_dim != sensory_pcn.config.layer_dims[-1]:
            raise ValueError("motor_x3.x3_dim must match top sensory layer dim")
        self.sensory_pcn = sensory_pcn
        self.motor_x4 = motor_x3

        self.pcn_learner = DeepEPropLearner(
            sensory_pcn,
            DeepEPropConfig(
                lrs=self.config.pcn_lrs,
                gammas=self.config.pcn_gammas,
                grad_clip=self.config.grad_clip,
                update_every=self.config.update_every,
            ),
        )
        self.pcn_opts = self.pcn_learner.opts
        self.motor_opt = torch.optim.Adam(motor_x3.parameters(), lr=self.config.lr_motor)

        self._p: Tensor | None = None
        self._prev_action: Tensor | None = None
        self._e_x3: Tensor | None = None
        self._e_b: Tensor | None = None
        self._motor_accum_w: Tensor | None = None
        self._motor_accum_b: Tensor | None = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.total_steps = 0
        self.pcn_updates = 0
        self.motor_updates = 0

    def reset(self, init_pos: Tensor | None = None, batch_size: int = 1) -> None:
        device = next(self.sensory_pcn.parameters()).device
        dtype = next(self.sensory_pcn.parameters()).dtype
        self.pcn_learner.reset(batch_size=batch_size, device=device)
        if init_pos is None:
            self._p = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        else:
            p = init_pos.detach().to(device=device, dtype=dtype)
            self._p = p.unsqueeze(0).clone() if p.ndim == 1 else p.clone()
        self._prev_action = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        self._e_x3 = torch.zeros(batch_size, 2, self.motor_x4.x3_dim, device=device, dtype=dtype)
        self._e_b = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        self._motor_accum_w = None
        self._motor_accum_b = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.motor_opt.zero_grad(set_to_none=True)

    def _flush_motor(self) -> bool:
        if self._motor_accum_count == 0 or self._motor_accum_w is None or self._motor_accum_b is None:
            self._motor_step_in_window = 0
            return False
        self.motor_opt.zero_grad(set_to_none=True)
        inv_cnt = 1.0 / float(self._motor_accum_count)
        self.motor_x4.action_head.weight.grad = self._motor_accum_w * inv_cnt
        self.motor_x4.action_head.bias.grad = self._motor_accum_b * inv_cnt
        if self.config.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.motor_x4.parameters(), self.config.grad_clip)
        self.motor_opt.step()
        self._motor_accum_w = None
        self._motor_accum_b = None
        self._motor_accum_count = 0
        self._motor_step_in_window = 0
        self.motor_updates += 1
        return True

    def flush(self) -> None:
        if self.pcn_learner.flush():
            self.pcn_updates += 1
        self._flush_motor()

    def step(
        self,
        ball_obs: Tensor,
        ball_next_obs: Tensor,
        dt: float,
        observed: bool = True,
        next_observed: bool = True,
        train: bool = True,
        train_pcn: bool = True,
    ) -> HierarchicalMotorRecord:
        if self.pcn_learner.state is None or self._p is None or self._e_x3 is None:
            bsz = 1 if ball_obs.ndim == 1 else ball_obs.shape[0]
            self.reset(batch_size=bsz)
        assert self.pcn_learner.state is not None and self._p is not None
        assert self._prev_action is not None and self._e_x3 is not None and self._e_b is not None

        device = self._p.device
        dtype = self._p.dtype
        b_now = (ball_obs.unsqueeze(0) if ball_obs.ndim == 1 else ball_obs).to(device=device, dtype=dtype)
        b_nxt = (ball_next_obs.unsqueeze(0) if ball_next_obs.ndim == 1 else ball_next_obs).to(device=device, dtype=dtype)

        vis_val = 1.0 if observed else 0.0
        nxt_vis_val = 1.0 if next_observed else 0.0
        u_t = torch.cat([b_now, self._p], dim=-1)
        obs_mask = torch.tensor([[vis_val, vis_val, 1.0, 1.0]], device=device, dtype=dtype)
        target_mask = torch.tensor([[nxt_vis_val, nxt_vis_val, 1.0, 1.0]], device=device, dtype=dtype)

        with torch.no_grad():
            if not train:
                next_st, pcn_out = self.sensory_pcn.step(
                    self.pcn_learner.state, u_t, dt=dt, observed=observed, obs_mask=obs_mask
                )
                self.pcn_learner.state = next_st
                x3 = next_st.states[-1]
                _, raw_action = self.motor_x4.step(x3, x3, dt=dt)
                action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
                p_next = step_tracker(
                    self._p,
                    action_clamped,
                    dt=dt,
                    box_limit=self.config.box_limit,
                    max_speed=self.config.max_speed,
                )
                self._p = p_next
                self._prev_action = action_clamped

                u_next = torch.cat([b_nxt, p_next], dim=-1)
                errs = [
                    float((((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum().item() / target_mask.sum().item())
                ]
                for l_idx in range(1, self.sensory_pcn.num_levels):
                    tgt = pcn_out.targets[l_idx]
                    assert tgt is not None
                    errs.append(float(F.mse_loss(pcn_out.preds[l_idx], tgt).item()))

                return HierarchicalMotorRecord(
                    action=action_clamped,
                    tracker_next=p_next,
                    ball_pred=pcn_out.preds[0][:, :2],
                    prop_pred=pcn_out.preds[0][:, 2:],
                    states=tuple(x for x in next_st.states) + (x3,),
                    pcn_errors=tuple(errs),
                    motor_loss=0.0,
                    pcn_updated=False,
                    motor_updated=False,
                )

            # 1. Forward sensory PCN + forward-mode eligibility traces (100% no_grad)
            state, preds, targets, _ = self.pcn_learner.forward_with_traces(
                u_t, dt=float(dt), observed=observed, obs_mask=obs_mask
            )
            x3 = state.states[-1]

            # 2. Motor action & tracker kinematics
            _, raw_action = self.motor_x4.step(x3, x3, dt=dt)
            action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
            p_unclamped = self._p + float(dt) * action_clamped
            p_next = torch.clamp(p_unclamped, -self.config.box_limit, self.config.box_limit)

            # Exact per-axis clamp masks for kinematics eligibility trace (prevents gain windup)
            m_wall = (p_unclamped.abs() <= self.config.box_limit).to(dtype)
            m_act = (raw_action.abs() <= self.config.max_speed).to(dtype)
            gm = float(self.config.gamma_motor)
            self._e_x3 = m_wall.unsqueeze(-1) * (
                gm * self._e_x3 + (float(dt) * m_act).unsqueeze(-1) * x3.unsqueeze(1)
            )
            self._e_b = m_wall * (gm * self._e_b + float(dt) * m_act)

            # 3. Local e-prop updates for sensory layers 1..3
            u_next = torch.cat([b_nxt, p_next], dim=-1)
            errs, pcn_updated = self.pcn_learner.apply_local_targets(
                u_next,
                preds,
                targets,
                state.states,
                target_observed=next_observed,
                train_upper=next_observed or self.config.train_upper_on_occlude,
                target_mask=target_mask,
                train_pcn=train_pcn,
            )
            if pcn_updated:
                self.pcn_updates += 1

            # 4. 3-factor e-prop motor gradient (only when ball is visible)
            motor_loss_val = 0.0
            if next_observed and self.total_steps >= self.config.motor_warmup_steps:
                overflow_vec = F.relu(raw_action.abs() - self.config.max_speed)
                motor_loss_val = float(
                    (
                        ((p_next - b_nxt) ** 2).mean()
                        + self.config.action_reg * (raw_action**2).mean()
                        + self.config.smooth_reg * ((raw_action - self._prev_action) ** 2).mean()
                        + self.config.speed_overflow_reg * (overflow_vec**2).mean()
                    ).item()
                )

                inv_numel = 2.0 / float(p_next.numel())
                delta_p = inv_numel * (p_next - b_nxt)
                delta_reg = inv_numel * (
                    self.config.action_reg * raw_action
                    + self.config.smooth_reg * (raw_action - self._prev_action)
                    + self.config.speed_overflow_reg * torch.sign(raw_action) * overflow_vec
                )

                grad_w = (
                    torch.einsum("ba,bad->ad", delta_p, self._e_x3)
                    + torch.einsum("ba,bd->ad", delta_reg, x3)
                )
                grad_b = (delta_p * self._e_b + delta_reg).sum(dim=0)

                if self._motor_accum_w is None or self._motor_accum_b is None:
                    self._motor_accum_w = grad_w.clone()
                    self._motor_accum_b = grad_b.clone()
                else:
                    self._motor_accum_w.add_(grad_w)
                    self._motor_accum_b.add_(grad_b)
                self._motor_accum_count += 1

            self._p = p_next
            self._prev_action = raw_action

        self._motor_step_in_window += 1
        self.total_steps += 1
        motor_updated = False
        if self._motor_step_in_window >= self.config.update_every:
            motor_updated = self._flush_motor()

        return HierarchicalMotorRecord(
            action=action_clamped,
            tracker_next=p_next,
            ball_pred=preds[0][:, :2],
            prop_pred=preds[0][:, 2:],
            states=tuple(x for x in state.states) + (x3,),
            pcn_errors=errs,
            motor_loss=motor_loss_val,
            pcn_updated=pcn_updated,
            motor_updated=motor_updated,
        )


@dataclass
class PongPCNConfig:
    """Hyperparameters for 3-layer PCN + 25-param Linear(x3) Occluded Pong player."""

    motor_truncation_k: int = 8
    pcn_lrs: tuple[float, ...] = (1.5e-3, 1.5e-3, 1.5e-3)
    lr_motor: float = 1.5e-3
    grad_clip: float = 1.0
    max_speed: float = 1.6
    y_limit: float = 0.82
    action_reg: float = 1e-4
    smooth_reg: float = 1e-3
    speed_overflow_reg: float = 0.1
    train_upper_on_occlude: bool = False
    motor_layer: int = -1  # -1 = x3 (top), 0 = x1 (zero interlayer lag, top-down informed)
    serve_grace_steps: int = 2


@dataclass
class PongPCNRecord:
    """Per-step diagnostics returned by PongPCNAgent.observe()."""

    action: Tensor
    ball_pred: Tensor
    states: tuple[Tensor, ...]
    pcn_errors: tuple[float, ...]
    motor_loss: float
    pcn_updated: bool
    motor_updated: bool


class PongPCNAgent:
    """Causal interactive 3-layer PCN (`x1 <-> x2 <-> x3`) + Linear(x3) Pong player.

    Uses a strict causal `act(sample) -> env.step(action) -> observe(info)` loop:
    - Sensory input `u_t = [ball_x, ball_y, pcn_y, opp_y]` masks out `(ball_x, ball_y)`
      when behind the mid-court curtain while keeping paddle proprioception & opponent live.
    - Layers 1..3 train strictly via local predictive coding (`e1, e2, e3`).
    - Motor readout `vy = W @ x3 + b` (25 parameters) trains via closed-loop BPTT on
      visible-only vertical alignment `MSE(pcn_y_next, ball_y_next)` — zero blind-spot supervision.
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_head: LinearActionX3,
        config: PongPCNConfig | None = None,
    ) -> None:
        self.config = config or PongPCNConfig()
        if sensory_pcn.config.input_dim != 3:
            raise ValueError(f"sensory_pcn.config.input_dim must be 3 ([bx, by, pcn_y]), got {sensory_pcn.config.input_dim}")
        if motor_head.action_dim != 1:
            raise ValueError(f"motor_head.action_dim must be 1 for Pong, got {motor_head.action_dim}")
        self.sensory_pcn = sensory_pcn
        self.motor_head = motor_head

        L = sensory_pcn.num_levels
        self.pcn_opts = [
            torch.optim.Adam(sensory_pcn.layer_parameters(l_idx), lr=self.config.pcn_lrs[l_idx])
            for l_idx in range(L)
        ]
        self.motor_opt = torch.optim.Adam(motor_head.parameters(), lr=self.config.lr_motor)

        self._pcn_state: DeepNetworkState | None = None
        self._y_diff: Tensor | None = None
        self._prev_action: Tensor | None = None
        self._pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        self._motor_buf: list[Tensor] = []
        self._window = 0
        self._grace = 0
        self._pending: dict | None = None
        self.total_steps = 0
        self.pcn_updates = 0
        self.motor_updates = 0

    def reset(self, init_y: float = 0.0) -> None:
        device = next(self.sensory_pcn.parameters()).device
        dtype = next(self.sensory_pcn.parameters()).dtype
        self._pcn_state = self.sensory_pcn.init_state(batch_size=1, device=device, dtype=dtype)
        self._y_diff = torch.tensor([[float(init_y)]], device=device, dtype=dtype)
        self._prev_action = torch.zeros(1, 1, device=device, dtype=dtype)
        for buf in self._pcn_bufs:
            buf.clear()
        self._motor_buf.clear()
        self._window = 0
        self._grace = self.config.serve_grace_steps
        self._pending = None

    def _flush_coupled(self) -> tuple[bool, bool]:
        pcn_grads: list[tuple[Tensor | None, ...] | None] = []
        for l_idx, buf in enumerate(self._pcn_bufs):
            if not buf:
                pcn_grads.append(None)
                continue
            loss_l = torch.stack(buf).mean()
            params_l = list(self.sensory_pcn.layer_parameters(l_idx))
            has_more = bool(self._motor_buf) or any(
                self._pcn_bufs[j] for j in range(l_idx + 1, len(self._pcn_bufs))
            )
            g_l = torch.autograd.grad(loss_l, params_l, retain_graph=has_more, allow_unused=True)
            pcn_grads.append(g_l)

        motor_grads: tuple[Tensor | None, ...] | None = None
        if self._motor_buf:
            loss_m = torch.stack(self._motor_buf).mean()
            params_m = list(self.motor_head.parameters())
            motor_grads = torch.autograd.grad(loss_m, params_m, retain_graph=False, allow_unused=True)

        pcn_did = False
        for l_idx, (opt, g_l) in enumerate(zip(self.pcn_opts, pcn_grads)):
            if g_l is None:
                continue
            opt.zero_grad(set_to_none=True)
            for p, g in zip(self.sensory_pcn.layer_parameters(l_idx), g_l):
                if g is not None:
                    p.grad = g
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.sensory_pcn.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            self._pcn_bufs[l_idx].clear()
            pcn_did = True

        motor_did = False
        if motor_grads is not None:
            self.motor_opt.zero_grad(set_to_none=True)
            for p, g in zip(self.motor_head.parameters(), motor_grads):
                if g is not None:
                    p.grad = g
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.motor_head.parameters(), self.config.grad_clip)
            self.motor_opt.step()
            self._motor_buf.clear()
            self.motor_updates += 1
            motor_did = True

        if pcn_did:
            self.pcn_updates += 1
        self._window = 0
        if self._pcn_state is not None:
            self._pcn_state = self._pcn_state.detach()
        if self._y_diff is not None:
            self._y_diff = self._y_diff.detach()
        if self._prev_action is not None:
            self._prev_action = self._prev_action.detach()
        return pcn_did, motor_did

    def flush(self) -> None:
        self._flush_coupled()

    def act(self, sample: PongSample, train: bool = True) -> Tensor:
        if self._pcn_state is None or self._y_diff is None or self._prev_action is None:
            self.reset(init_y=float(sample.pcn_y.item()))
        assert self._pcn_state is not None and self._y_diff is not None and self._prev_action is not None

        device = self._y_diff.device
        dtype = self._y_diff.dtype
        b_obs = sample.ball_obs.to(device=device, dtype=dtype)
        # Keep true paddle y synced in value while carrying exact BPTT gradient graph
        y_env = sample.pcn_y.to(device=device, dtype=dtype)
        y_in = (self._y_diff + (y_env - self._y_diff.detach())) if train else y_env

        vis_val = 1.0 if sample.observed else 0.0
        u_t = torch.cat([b_obs, y_in], dim=-1)
        obs_mask = torch.tensor([[vis_val, vis_val, 1.0]], device=device, dtype=dtype)

        if not train:
            with torch.no_grad():
                self._pcn_state, pcn_out = self.sensory_pcn.step(
                    self._pcn_state, u_t, dt=sample.dt, observed=sample.observed, obs_mask=obs_mask
                )
                self._pcn_state = self._pcn_state.detach()
                x_m = self._pcn_state.states[self.config.motor_layer]
                _, raw_action = self.motor_head.step(x_m, x_m, dt=sample.dt)
                action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
                self._y_diff = step_paddle(
                    y_env, action_clamped, dt=sample.dt, y_limit=self.config.y_limit, max_speed=self.config.max_speed
                ).detach()
                self._prev_action = action_clamped.detach()
            self._pending = {
                "pcn_out": pcn_out,
                "action_clamped": action_clamped.detach(),
                "raw_action": raw_action.detach(),
                "y_next_diff": self._y_diff,
            }
            return action_clamped.detach()

        self._pcn_state, pcn_out = self.sensory_pcn.step(
            self._pcn_state,
            u_t,
            dt=sample.dt,
            observed=sample.observed,
            obs_mask=obs_mask,
            detach_interlayer=False,
        )
        x_m = self._pcn_state.states[self.config.motor_layer]
        _, raw_action = self.motor_head.step(x_m, x_m, dt=sample.dt)
        action_clamped = torch.clamp(raw_action, -self.config.max_speed, self.config.max_speed)
        y_next_diff = step_paddle(
            y_in,
            action_clamped,
            dt=sample.dt,
            y_limit=self.config.y_limit,
            max_speed=self.config.max_speed,
        )
        self._pending = {
            "pcn_out": pcn_out,
            "action_clamped": action_clamped.detach(),
            "raw_action": raw_action,
            "y_next_diff": y_next_diff,
        }
        return action_clamped.detach()

    def observe(
        self,
        info: PongStepInfo,
        train: bool = True,
        train_pcn: bool = True,
    ) -> PongPCNRecord:
        assert self._pending is not None and self._pcn_state is not None and self._prev_action is not None
        pend = self._pending
        self._pending = None
        pcn_out = pend["pcn_out"]
        action_clamped = pend["action_clamped"]
        raw_action = pend["raw_action"]
        y_next_diff = pend["y_next_diff"]

        device = action_clamped.device
        dtype = action_clamped.dtype
        b_nxt = info.ball_next_obs.to(device=device, dtype=dtype)
        y_nxt = info.pcn_y_next.to(device=device, dtype=dtype)
        nxt_vis = 1.0 if (info.next_observed and info.scored_by is None) else 0.0
        target_mask = torch.tensor([[nxt_vis, nxt_vis, 1.0]], device=device, dtype=dtype)
        u_next = torch.cat([b_nxt, y_nxt], dim=-1)

        if not train:
            with torch.no_grad():
                errs = [
                    float((((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum().item() / target_mask.sum().item())
                ]
                for l_idx in range(1, self.sensory_pcn.num_levels):
                    tgt = pcn_out.targets[l_idx]
                    assert tgt is not None
                    errs.append(float(F.mse_loss(pcn_out.preds[l_idx], tgt).item()))
                states_det = tuple(x.detach() for x in self._pcn_state.states)
                ball_pred = pcn_out.preds[0][:, :2].detach()
            if info.scored_by is not None:
                # Reset latent belief cleanly on serve reset
                self._pcn_state = self.sensory_pcn.init_state(batch_size=1, device=device, dtype=dtype)
                self._prev_action = torch.zeros(1, 1, device=device, dtype=dtype)
            return PongPCNRecord(
                action=action_clamped,
                ball_pred=ball_pred,
                states=states_det,
                pcn_errors=tuple(errs),
                motor_loss=0.0,
                pcn_updated=False,
                motor_updated=False,
            )

        # 1. Local PCN prediction losses (skip serve-grace steps right after teleport reset)
        in_grace = self._grace > 0
        if in_grace:
            self._grace -= 1
        errs: list[float] = []
        e0 = (((pcn_out.preds[0] - u_next) ** 2) * target_mask).sum() / torch.clamp(target_mask.sum(), min=1.0)
        if train_pcn and info.scored_by is None and not in_grace:
            self._pcn_bufs[0].append(e0)
        errs.append(float(e0.detach().item()))

        train_upper = train_pcn and info.scored_by is None and not in_grace and (
            info.next_observed or self.config.train_upper_on_occlude
        )
        for l_idx in range(1, self.sensory_pcn.num_levels):
            tgt = pcn_out.targets[l_idx]
            assert tgt is not None
            e_l = F.mse_loss(pcn_out.preds[l_idx], tgt)
            if train_upper:
                self._pcn_bufs[l_idx].append(e_l)
            errs.append(float(e_l.detach().item()))

        # 2. Visible-only closed-loop motor loss (zero supervision inside the blind spot!)
        motor_loss_val = 0.0
        if info.next_observed and info.scored_by is None and not in_grace:
            overflow = F.relu(raw_action.abs() - self.config.max_speed).pow(2).mean()
            target_y = torch.clamp(b_nxt[:, 1:2], -self.config.y_limit, self.config.y_limit)
            m_loss = (
                F.mse_loss(y_next_diff, target_y)
                + self.config.action_reg * (raw_action**2).mean()
                + self.config.smooth_reg * ((raw_action - self._prev_action) ** 2).mean()
                + self.config.speed_overflow_reg * overflow
            )
            self._motor_buf.append(m_loss)
            motor_loss_val = float(m_loss.detach().item())

        self._y_diff = y_next_diff + (y_nxt - y_next_diff.detach())
        self._prev_action = raw_action
        self._window += 1
        self.total_steps += 1

        states_det = tuple(x.detach() for x in self._pcn_state.states)
        ball_pred = pcn_out.preds[0][:, :2].detach()

        pcn_updated = False
        motor_updated = False
        if info.scored_by is not None:
            pcn_updated, motor_updated = self._flush_coupled()
            self._pcn_state = self.sensory_pcn.init_state(batch_size=1, device=device, dtype=dtype)
            self._prev_action = torch.zeros(1, 1, device=device, dtype=dtype)
            self._grace = self.config.serve_grace_steps
        elif self._window >= self.config.motor_truncation_k:
            pcn_updated, motor_updated = self._flush_coupled()

        return PongPCNRecord(
            action=action_clamped,
            ball_pred=ball_pred,
            states=states_det,
            pcn_errors=tuple(errs),
            motor_loss=motor_loss_val,
            pcn_updated=pcn_updated,
            motor_updated=motor_updated,
        )


class CartPoleControlHead(nn.Module):
    """Differentiable force readout `u = max_force * tanh(head(z))` from PCN latent state.

    - `hidden_dim=None`: pure 25-param linear readout `W z + b`.
    - `hidden_dim>0`: residual linear + 2-layer MLP readout `W_lin z + MLP(z)` without
      amplitude-warping normalization, preserving exact linear LQR gain near upright while
      enabling nonlinear energy pumping from dead bottom.
    """

    def __init__(
        self,
        in_dim: int = 24,
        max_force: float = 15.0,
        hidden_dim: int | None = None,
        init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.max_force = float(max_force)
        self.hidden_dim = hidden_dim
        self.lin = nn.Linear(in_dim, 1)
        with torch.no_grad():
            self.lin.weight.mul_(init_scale)
            self.lin.bias.zero_()
        if hidden_dim is None:
            self.mlp: nn.Module | None = None
        else:
            out_lin = nn.Linear(hidden_dim, 1)
            with torch.no_grad():
                out_lin.weight.mul_(0.5 * init_scale)
                out_lin.bias.zero_()
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                out_lin,
            )

    def forward(self, z: Tensor) -> Tensor:
        out = self.lin(z)
        if self.mlp is not None:
            out = out + self.mlp(z)
        return self.max_force * torch.tanh(out)


@dataclass
class CartPolePCNConfig:
    """Hyperparameters for 3-layer PCN + closed-loop BPTT Cart-Pole Swing-Up & Balance."""

    horizon_k: int = 30
    pcn_lrs: tuple[float, ...] = (2.5e-3, 2.5e-3, 2.5e-3)
    lr_motor: float = 5e-3
    grad_clip: float = 1.0
    x_cost: float = 0.60
    rail_margin: float = 0.65
    rail_cost: float = 6.0
    theta_dot_cost: float = 0.005
    upright_theta_dot_cost: float = 0.03
    theta_dot_cap: float = 7.5
    theta_dot_cap_cost: float = 0.04
    x_dot_cost: float = 0.03
    force_reg: float = 0.003
    smooth_reg: float = 0.003
    horizon_ramp: bool = True
    motor_layer: int = -1  # -1 = x3, 0 = x1
    warmup_windows: int = 80  # excite world model with smooth forces before motor updates
    warmup_excite_amp: float = 11.0


def _cartpole_step_cost(
    st_next: Tensor,
    force: Tensor,
    u_prev: Tensor,
    physics: CartPolePhysicsConfig,
    x_cost: float,
    theta_dot_cost: float,
    upright_theta_dot_cost: float,
    theta_dot_cap: float,
    theta_dot_cap_cost: float,
    x_dot_cost: float,
    force_reg: float,
    smooth_reg: float,
    rail_margin: float = 0.65,
    rail_cost: float = 6.0,
) -> tuple[Tensor, Tensor]:
    """Differentiable swing-up & upright-damped control loss (observations remain position-only!)."""
    cos_next = torch.cos(st_next[:, 2])
    x_norm = st_next[:, 0] / physics.track_limit
    x_dot = st_next[:, 1]
    theta_dot = st_next[:, 3]
    f_norm = force[:, 0] / physics.max_force
    df_norm = (force[:, 0] - u_prev[:, 0]) / physics.max_force
    upright_w = 0.5 * (1.0 + cos_next)
    rail_pen = rail_cost * (F.relu(x_norm.abs() - rail_margin) ** 2)
    td_pen = (
        theta_dot_cost * (theta_dot**2)
        + upright_theta_dot_cost * upright_w * (theta_dot**2)
        + theta_dot_cap_cost * (F.relu(theta_dot.abs() - theta_dot_cap) ** 2)
    )
    loss = (
        (1.0 - cos_next)
        + x_cost * (x_norm**2)
        + rail_pen
        + td_pen
        + x_dot_cost * (x_dot**2)
        + force_reg * (f_norm**2)
        + smooth_reg * (df_norm**2)
    ).mean()
    return loss, cos_next


class CartPolePCNAgent:
    """3-layer local PCN (`x1 <-> x2 <-> x3`) + closed-loop BPTT Cart-Pole controller.

    Supports two sensory interfaces (both strictly position-only — ZERO velocities given!):
    - `input_dim == 3` (Causal Efference Copy, recommended):
      1. Assimilate current position observation `y_t = [x/2.4, sin θ, cos θ]` bottom-up
         through `L1 -> L2 -> L3` to obtain zero-lag posterior states `x1_post, x2_post, x3_post`.
      2. Compute motor force `u_t = motor_head(x_post[motor_layer])`.
      3. Evolve continuous-time dynamics forward by `dt` with causal efference copy `u_t / F_max`
         at L1 (and top-down priors `g2(x2_post), g3(x3_post)`) to predict `y_{t+1}`.
    - `input_dim == 4` (Legacy): `u_in = [x/2.4, sin θ, cos θ, u_{t-1}/F_max]`.

    In both modes, layers 1..3 train strictly via local predictive coding (`e1, e2, e3`) while
    motor head trains via closed-loop BPTT without ever passing control gradients into PCN weights.
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_head: CartPoleControlHead,
        physics_cfg: CartPolePhysicsConfig | None = None,
        config: CartPolePCNConfig | None = None,
    ) -> None:
        self.physics = physics_cfg or CartPolePhysicsConfig()
        self.config = config or CartPolePCNConfig()
        if sensory_pcn.config.input_dim not in (3, 4):
            raise ValueError(
                f"Expected input_dim=3 ([x, sin, cos] + efference) or 4, got {sensory_pcn.config.input_dim}"
            )
        self.causal_efference = sensory_pcn.config.input_dim == 3
        self.sensory_pcn = sensory_pcn
        self.motor_head = motor_head

        L = sensory_pcn.num_levels
        self.pcn_opts = [
            torch.optim.Adam(sensory_pcn.layer_parameters(l_idx), lr=self.config.pcn_lrs[l_idx])
            for l_idx in range(L)
        ]
        self.motor_opt = torch.optim.Adam(motor_head.parameters(), lr=self.config.lr_motor)
        self.windows_done = 0

    def _causal_assimilate(
        self, st_pcn: DeepNetworkState, obs_pos: Tensor, detach_interlayer: bool
    ) -> list[Tensor]:
        posts: list[Tensor] = []
        for l_idx in range(self.sensory_pcn.num_levels):
            layer = self.sensory_pcn.layers[l_idx]
            if l_idx == 0:
                bottom_inp = obs_pos
            else:
                bottom_inp = posts[l_idx - 1].detach() if detach_interlayer else posts[l_idx - 1]
            posts.append(layer.assimilate(st_pcn.states[l_idx], bottom_inp))
        return posts

    def _causal_evolve(
        self, st_pcn: DeepNetworkState, posts: list[Tensor], u_norm: Tensor
    ) -> tuple[DeepNetworkState, list[Tensor], list[Tensor | None]]:
        L = self.sensory_pcn.num_levels
        top_priors: list[Tensor | None] = []
        with torch.no_grad():
            for l_idx in range(L - 1):
                top_priors.append(self.sensory_pcn.layers[l_idx + 1].predict(posts[l_idx + 1].detach()).detach())
            top_priors.append(None)
        eff_inp = torch.cat([u_norm, torch.zeros_like(u_norm), torch.zeros_like(u_norm)], dim=-1)
        nexts: list[Tensor] = []
        preds: list[Tensor] = []
        tgts: list[Tensor | None] = []
        for l_idx in range(L):
            layer = self.sensory_pcn.layers[l_idx]
            vf = self.sensory_pcn._build_vf(l_idx, top_priors[l_idx])
            evolve_inp = eff_inp if l_idx == 0 else torch.zeros_like(posts[l_idx - 1])
            x_next = integrate_step(
                layer._integrator, vf, posts[l_idx], evolve_inp, self.physics.dt, self.sensory_pcn.config.max_sub_dt
            )
            nexts.append(x_next)
            preds.append(layer.predict(x_next))
            tgts.append(None if l_idx == 0 else nexts[l_idx - 1].detach())
        return DeepNetworkState(states=tuple(nexts), histories=st_pcn.histories), preds, tgts

    def train_window(
        self,
        pcn_state: DeepNetworkState,
        env_state: Tensor,
        prev_force: Tensor,
        train_motor: bool = True,
        train_pcn: bool = True,
    ) -> tuple[DeepNetworkState, Tensor, Tensor, dict[str, float]]:
        """Run one K-step batched closed-loop BPTT window, updating PCN locally & motor head."""
        K = self.config.horizon_k
        device = env_state.device
        dtype = env_state.dtype
        target_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=device, dtype=dtype)

        st_pcn = pcn_state.detach()
        st_env = env_state.detach()
        u_prev = prev_force.detach()

        L = self.sensory_pcn.num_levels
        pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        ctrl_buf: list[Tensor] = []
        cos_vals: list[float] = []

        do_motor = train_motor and (self.windows_done >= self.config.warmup_windows)

        # During warmup, excite cart with smooth random sinusoidal forces so the PCN learns
        # velocity & angle dynamics across the full state space before motor training begins.
        excite_amp: Tensor | None = None
        excite_omega: Tensor | None = None
        excite_phi: Tensor | None = None
        if not do_motor and self.config.warmup_excite_amp > 0.0:
            bsz = st_env.shape[0]
            excite_amp = (0.35 + 0.65 * torch.rand(bsz, 1, device=device, dtype=dtype)) * self.config.warmup_excite_amp
            excite_omega = 1.5 + 3.0 * torch.rand(bsz, 1, device=device, dtype=dtype)
            excite_phi = 2.0 * math.pi * torch.rand(bsz, 1, device=device, dtype=dtype)

        for k_idx in range(K):
            obs_pos = cartpole_position_obs(st_env, self.physics)
            if self.causal_efference:
                posts = self._causal_assimilate(st_pcn, obs_pos, detach_interlayer=False)
                x_m = posts[self.config.motor_layer]
                if excite_amp is not None and excite_omega is not None and excite_phi is not None:
                    t_val = float(k_idx) * self.physics.dt
                    force = torch.clamp(
                        excite_amp * torch.sin(excite_omega * t_val + excite_phi),
                        -self.physics.max_force,
                        self.physics.max_force,
                    )
                else:
                    force = self.motor_head(x_m)
                st_pcn, preds, tgts = self._causal_evolve(st_pcn, posts, force / self.physics.max_force)
                st_env_next = step_cartpole_rk4(st_env, force, self.physics)
                obs_next = cartpole_position_obs(st_env_next, self.physics).detach()
                pcn_bufs[0].append(F.mse_loss(preds[0], obs_next))
                for l_idx in range(1, L):
                    tgt = tgts[l_idx]
                    assert tgt is not None
                    pcn_bufs[l_idx].append(F.mse_loss(preds[l_idx], tgt))
            else:
                u_in = torch.cat([obs_pos, u_prev / self.physics.max_force], dim=-1)
                st_pcn, pcn_out = self.sensory_pcn.step(
                    st_pcn,
                    u_in,
                    dt=self.physics.dt,
                    observed=True,
                    detach_interlayer=False,
                )
                x_m = st_pcn.states[self.config.motor_layer]
                if excite_amp is not None and excite_omega is not None and excite_phi is not None:
                    t_val = float(k_idx) * self.physics.dt
                    force = torch.clamp(
                        excite_amp * torch.sin(excite_omega * t_val + excite_phi),
                        -self.physics.max_force,
                        self.physics.max_force,
                    )
                else:
                    force = self.motor_head(x_m)
                st_env_next = step_cartpole_rk4(st_env, force, self.physics)

                obs_next = cartpole_position_obs(st_env_next, self.physics)
                u_next_target = torch.cat([obs_next.detach(), (force / self.physics.max_force).detach()], dim=-1)

                # Local PCN losses (e1 predicts ONLY the 3 position channels)
                m = target_mask.expand_as(u_next_target)
                e0 = (((pcn_out.preds[0] - u_next_target) ** 2) * m).sum() / m.sum()
                pcn_bufs[0].append(e0)
                for l_idx in range(1, L):
                    tgt = pcn_out.targets[l_idx]
                    assert tgt is not None
                    pcn_bufs[l_idx].append(F.mse_loss(pcn_out.preds[l_idx], tgt))

            # Upright-damped swing-up control loss (observations remain strictly position-only!)
            step_ctrl, cos_next = _cartpole_step_cost(
                st_env_next,
                force,
                u_prev,
                self.physics,
                x_cost=self.config.x_cost,
                theta_dot_cost=self.config.theta_dot_cost,
                upright_theta_dot_cost=self.config.upright_theta_dot_cost,
                theta_dot_cap=self.config.theta_dot_cap,
                theta_dot_cap_cost=self.config.theta_dot_cap_cost,
                x_dot_cost=self.config.x_dot_cost,
                force_reg=self.config.force_reg,
                smooth_reg=self.config.smooth_reg,
                rail_margin=self.config.rail_margin,
                rail_cost=self.config.rail_cost,
            )
            wt = (0.5 + 1.0 * (k_idx / max(1, K - 1))) if self.config.horizon_ramp else 1.0
            ctrl_buf.append(wt * step_ctrl)
            cos_vals.append(float(cos_next.detach().mean().item()))

            st_env = st_env_next
            u_prev = force

        # Compute strict local PCN gradients (when enabled) and closed-loop motor gradient
        pcn_grads: list[tuple[Tensor | None, ...]] = []
        pcn_loss_vals: list[float] = []
        for l_idx, buf in enumerate(pcn_bufs):
            loss_l = torch.stack(buf).mean()
            pcn_loss_vals.append(float(loss_l.detach().item()))
            if train_pcn:
                has_more = do_motor or (l_idx < L - 1)
                g_l = torch.autograd.grad(
                    loss_l,
                    list(self.sensory_pcn.layer_parameters(l_idx)),
                    retain_graph=has_more,
                    allow_unused=True,
                )
                pcn_grads.append(g_l)

        ctrl_loss = torch.stack(ctrl_buf).mean()
        ctrl_loss_val = float(ctrl_loss.detach().item())
        motor_grads: tuple[Tensor | None, ...] | None = None
        if do_motor:
            motor_grads = torch.autograd.grad(
                ctrl_loss,
                list(self.motor_head.parameters()),
                retain_graph=False,
                allow_unused=True,
            )

        if train_pcn:
            for l_idx, (opt, g_l) in enumerate(zip(self.pcn_opts, pcn_grads)):
                opt.zero_grad(set_to_none=True)
                for p, g in zip(self.sensory_pcn.layer_parameters(l_idx), g_l):
                    if g is not None:
                        p.grad = g
                if self.config.grad_clip is not None:
                    nn.utils.clip_grad_norm_(self.sensory_pcn.layer_parameters(l_idx), self.config.grad_clip)
                opt.step()

        if motor_grads is not None:
            self.motor_opt.zero_grad(set_to_none=True)
            for p, g in zip(self.motor_head.parameters(), motor_grads):
                if g is not None:
                    p.grad = g
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.motor_head.parameters(), self.config.grad_clip)
            self.motor_opt.step()

        self.windows_done += 1
        return (
            st_pcn.detach(),
            st_env.detach(),
            u_prev.detach(),
            {
                "e1": pcn_loss_vals[0],
                "e2": pcn_loss_vals[1],
                "e3": pcn_loss_vals[2],
                "ctrl_loss": ctrl_loss_val,
                "mean_cos": float(sum(cos_vals) / len(cos_vals)),
            },
        )

    @torch.no_grad()
    def rollout_eval(
        self,
        init_state: Tensor,
        num_steps: int,
        kicks: dict[int, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Frozen evaluation rollout recording states, forces, L1 predictions, and x1..x3."""
        bsz = init_state.shape[0]
        device = init_state.device
        dtype = init_state.dtype
        st_pcn = self.sensory_pcn.init_state(batch_size=bsz, device=device, dtype=dtype)
        st_env = init_state.clone()
        u_prev = torch.zeros(bsz, 1, device=device, dtype=dtype)

        L_dims = self.sensory_pcn.config.layer_dims
        out = {
            "t": np.arange(num_steps, dtype=np.float64) * self.physics.dt,
            "states": np.empty((num_steps, bsz, 4), dtype=np.float32),
            "forces": np.empty((num_steps, bsz), dtype=np.float32),
            "obs_pred": np.empty((num_steps, bsz, 3), dtype=np.float32),
            "x1": np.empty((num_steps, bsz, L_dims[0]), dtype=np.float32),
            "x2": np.empty((num_steps, bsz, L_dims[1]), dtype=np.float32),
            "x3": np.empty((num_steps, bsz, L_dims[2]), dtype=np.float32),
        }

        for t_idx in range(num_steps):
            if kicks and t_idx in kicks:
                st_env = st_env.clone()
                st_env[:, 3] = st_env[:, 3] + float(kicks[t_idx])
            obs_pos = cartpole_position_obs(st_env, self.physics)
            if self.causal_efference:
                posts = self._causal_assimilate(st_pcn, obs_pos, detach_interlayer=True)
                force = self.motor_head(posts[self.config.motor_layer])
                st_pcn, preds, _ = self._causal_evolve(st_pcn, posts, force / self.physics.max_force)
                st_env = step_cartpole_rk4(st_env, force, self.physics)
                u_prev = force
                out["states"][t_idx] = st_env.cpu().numpy()
                out["forces"][t_idx] = force[:, 0].cpu().numpy()
                out["obs_pred"][t_idx] = preds[0][:, :3].cpu().numpy()
                out["x1"][t_idx] = posts[0].cpu().numpy()
                out["x2"][t_idx] = posts[1].cpu().numpy()
                out["x3"][t_idx] = posts[2].cpu().numpy()
            else:
                u_in = torch.cat([obs_pos, u_prev / self.physics.max_force], dim=-1)
                st_pcn, pcn_out = self.sensory_pcn.step(st_pcn, u_in, dt=self.physics.dt, observed=True)
                x_m = st_pcn.states[self.config.motor_layer]
                force = self.motor_head(x_m)
                st_env = step_cartpole_rk4(st_env, force, self.physics)
                u_prev = force

                out["states"][t_idx] = st_env.cpu().numpy()
                out["forces"][t_idx] = force[:, 0].cpu().numpy()
                out["obs_pred"][t_idx] = pcn_out.preds[0][:, :3].cpu().numpy()
                out["x1"][t_idx] = st_pcn.states[0].cpu().numpy()
                out["x2"][t_idx] = st_pcn.states[1].cpu().numpy()
                out["x3"][t_idx] = st_pcn.states[2].cpu().numpy()
        return out


class MemorylessCartPoleAgent:
    """Position-only memoryless MLP baseline `u = max_force * tanh(MLP([x/2.4, sin, cos]))`.

    Trained with the exact same K-step differentiable Cart-Pole objective as CartPolePCNAgent
    to quantify the value of recurrent hidden-velocity inference in the 3-layer PCN.
    """

    def __init__(
        self,
        physics_cfg: CartPolePhysicsConfig | None = None,
        horizon_k: int = 30,
        hidden_dim: int = 64,
        lr: float = 5e-3,
        x_cost: float = 0.60,
        rail_margin: float = 0.65,
        rail_cost: float = 6.0,
        theta_dot_cost: float = 0.005,
        upright_theta_dot_cost: float = 0.03,
        theta_dot_cap: float = 7.5,
        theta_dot_cap_cost: float = 0.04,
        x_dot_cost: float = 0.03,
        force_reg: float = 0.003,
        smooth_reg: float = 0.003,
        horizon_ramp: bool = True,
        grad_clip: float = 1.0,
    ) -> None:
        self.physics = physics_cfg or CartPolePhysicsConfig()
        self.horizon_k = int(horizon_k)
        self.x_cost = float(x_cost)
        self.rail_margin = float(rail_margin)
        self.rail_cost = float(rail_cost)
        self.theta_dot_cost = float(theta_dot_cost)
        self.upright_theta_dot_cost = float(upright_theta_dot_cost)
        self.theta_dot_cap = float(theta_dot_cap)
        self.theta_dot_cap_cost = float(theta_dot_cap_cost)
        self.x_dot_cost = float(x_dot_cost)
        self.force_reg = float(force_reg)
        self.smooth_reg = float(smooth_reg)
        self.horizon_ramp = bool(horizon_ramp)
        self.grad_clip = float(grad_clip)
        self.policy = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        with torch.no_grad():
            last = self.policy[-1]
            assert isinstance(last, nn.Linear)
            last.weight.mul_(0.1)
            last.bias.zero_()
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=lr)

    def act(self, env_state: Tensor) -> Tensor:
        obs = cartpole_position_obs(env_state, self.physics)
        return self.physics.max_force * torch.tanh(self.policy(obs))

    def train_window(self, env_state: Tensor, prev_force: Tensor) -> tuple[Tensor, Tensor, dict[str, float]]:
        st_env = env_state.detach()
        u_prev = prev_force.detach()
        ctrl_buf: list[Tensor] = []
        cos_vals: list[float] = []
        for k_idx in range(self.horizon_k):
            force = self.act(st_env)
            st_env = step_cartpole_rk4(st_env, force, self.physics)
            step_ctrl, cos_next = _cartpole_step_cost(
                st_env,
                force,
                u_prev,
                self.physics,
                x_cost=self.x_cost,
                theta_dot_cost=self.theta_dot_cost,
                upright_theta_dot_cost=self.upright_theta_dot_cost,
                theta_dot_cap=self.theta_dot_cap,
                theta_dot_cap_cost=self.theta_dot_cap_cost,
                x_dot_cost=self.x_dot_cost,
                force_reg=self.force_reg,
                smooth_reg=self.smooth_reg,
                rail_margin=self.rail_margin,
                rail_cost=self.rail_cost,
            )
            wt = (0.5 + 1.0 * (k_idx / max(1, self.horizon_k - 1))) if self.horizon_ramp else 1.0
            ctrl_buf.append(wt * step_ctrl)
            cos_vals.append(float(cos_next.detach().mean().item()))
            u_prev = force
        loss = torch.stack(ctrl_buf).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
        self.opt.step()
        return st_env.detach(), u_prev.detach(), {
            "ctrl_loss": float(loss.detach().item()),
            "mean_cos": float(sum(cos_vals) / len(cos_vals)),
        }

    @torch.no_grad()
    def rollout_eval(
        self,
        init_state: Tensor,
        num_steps: int,
        kicks: dict[int, float] | None = None,
    ) -> dict[str, np.ndarray]:
        bsz = init_state.shape[0]
        st_env = init_state.clone()
        out = {
            "t": np.arange(num_steps, dtype=np.float64) * self.physics.dt,
            "states": np.empty((num_steps, bsz, 4), dtype=np.float32),
            "forces": np.empty((num_steps, bsz), dtype=np.float32),
        }
        for t_idx in range(num_steps):
            if kicks and t_idx in kicks:
                st_env = st_env.clone()
                st_env[:, 3] = st_env[:, 3] + float(kicks[t_idx])
            force = self.act(st_env)
            st_env = step_cartpole_rk4(st_env, force, self.physics)
            out["states"][t_idx] = st_env.cpu().numpy()
            out["forces"][t_idx] = force[:, 0].cpu().numpy()
        return out
