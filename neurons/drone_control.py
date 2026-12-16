"""2D Quadrotor Drone controllers: 3-Layer Causal PCN, 1-Layer Predictive Neural ODE, and Memoryless MLP."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.benchmarks.drone import (
    DronePhysicsConfig,
    drone_position_obs,
    step_drone_rk4,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkState
from neurons.dynamics import ContinuousLayer, MLPVectorField, ObservationUpdater, PredictorHead
from neurons.integrators import integrate_step


class DroneControlHead(nn.Module):
    """Hover-centered residual control head `(z, rel_target) -> [T_left, T_right] in [0, max_thrust]^2`."""

    def __init__(
        self,
        in_dim: int,
        physics: DronePhysicsConfig,
        hidden_dim: int | None = 64,
        init_scale: float = 0.08,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.max_thrust = float(physics.max_thrust)
        self.hidden_dim = hidden_dim
        hover_frac = max(0.05, min(0.95, physics.hover_thrust / physics.max_thrust))
        hover_logit = math.log(hover_frac / (1.0 - hover_frac))
        self.register_buffer("hover_logit", torch.tensor([hover_logit, hover_logit], dtype=torch.float32))

        self.lin = nn.Linear(in_dim, 2)
        with torch.no_grad():
            self.lin.weight.mul_(init_scale)
            self.lin.bias.zero_()
        if hidden_dim is None:
            self.mlp: nn.Module | None = None
        else:
            out_lin = nn.Linear(hidden_dim, 2)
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
        raw = self.lin(z)
        if self.mlp is not None:
            raw = raw + self.mlp(z)
        return self.max_thrust * torch.sigmoid(raw + self.hover_logit)


def drone_step_cost(
    st_next: Tensor,
    target_xy: Tensor,
    thrusts: Tensor,
    prev_thrusts: Tensor,
    cfg: DronePhysicsConfig,
) -> tuple[Tensor, Tensor]:
    """Differentiable waypoint tracking + attitude + smoothness control loss.

    Observations given to the agents remain strictly position + attitude ONLY (no velocities, no wind).
    """
    dx = (st_next[:, 0] - target_xy[:, 0]) / cfg.x_limit
    dy = (st_next[:, 1] - target_xy[:, 1]) / cfg.y_limit
    dist2 = dx**2 + dy**2
    dist_smooth = torch.sqrt(dist2 + 1e-2) - 0.1

    vx, vy = st_next[:, 2], st_next[:, 3]
    cos_t = torch.cos(st_next[:, 4])
    omega = st_next[:, 5]

    th_hov = cfg.hover_thrust
    t_norm = (thrusts - th_hov) / th_hov
    dt_norm = (thrusts - prev_thrusts) / th_hov

    ex_x = F.relu(st_next[:, 0].abs() / cfg.x_limit - 0.85) ** 2
    ex_y = F.relu(st_next[:, 1].abs() / cfg.y_limit - 0.85) ** 2

    # Free to lean aggressively into 4.5 N crosswinds (up to ~45 deg), strongly penalized past ~60 deg
    flip_pen = 4.0 * (F.relu(0.50 - cos_t) ** 2)

    loss = (
        12.0 * dist2
        + 2.5 * dist_smooth
        + 0.18 * (1.0 - cos_t)
        + flip_pen
        + 0.015 * (vx**2 + vy**2)
        + 0.02 * (omega**2)
        + 0.005 * (t_norm**2).sum(dim=-1)
        + 0.015 * (dt_norm**2).sum(dim=-1)
        + 8.0 * (ex_x + ex_y)
    ).mean()
    real_dist = torch.sqrt((st_next[:, 0] - target_xy[:, 0]) ** 2 + (st_next[:, 1] - target_xy[:, 1]) ** 2).mean()
    return loss, real_dist


def _thrust_efference(thrusts: Tensor, cfg: DronePhysicsConfig) -> Tensor:
    """Normalize 2-rotor thrusts around hover and pad to input_dim=4 for L1 vector field."""
    t_rel = (thrusts - cfg.hover_thrust) / cfg.hover_thrust
    return torch.cat([t_rel, torch.zeros_like(t_rel)], dim=-1)


def _sample_hover_excite(
    st_env: Tensor,
    k_idx: int,
    amp_tot: Tensor,
    amp_diff: Tensor,
    omega_f: Tensor,
    phi_f: Tensor,
    cfg: DronePhysicsConfig,
) -> Tensor:
    """Stabilized sinusoidal excitation during world-model warmup so drone explores tilt/wind without flipping."""
    t_val = float(k_idx) * cfg.dt
    # Gentle stabilizing PD on attitude ONLY during random data-collection warmup so the drone
    # stays mostly airborne across diverse angles, velocities, and winds while PCN learns physics.
    th = st_env[:, 4:5]
    om = st_env[:, 5:6]
    y = st_env[:, 1:2]
    vy = st_env[:, 3:4]
    base_tot = 2.0 * cfg.hover_thrust - 1.8 * y - 1.0 * vy + amp_tot * torch.sin(omega_f * t_val + phi_f)
    base_diff = -2.2 * th - 0.65 * om + amp_diff * torch.sin(1.4 * omega_f * t_val + 0.7 * phi_f)
    t_l = 0.5 * (base_tot - base_diff)
    t_r = 0.5 * (base_tot + base_diff)
    return torch.clamp(torch.cat([t_l, t_r], dim=-1), 0.2, cfg.max_thrust)


@dataclass
class DronePCNConfig:
    """Hyperparameters for 3-Layer Causal Efference-Copy PCN Drone controller."""

    horizon_k: int = 28
    pcn_lrs: tuple[float, ...] = (2.5e-3, 2.5e-3, 2.5e-3)
    lr_motor: float = 4e-3
    grad_clip: float = 1.0
    motor_layer: int = 0  # 0 = x1, -1 = x3
    warmup_windows: int = 220


class DronePCNAgent:
    """3-Layer Causal Efference-Copy PCN (`x1 <-> x2 <-> x3`) + 2-rotor Quadrotor controller.

    - Observes ONLY `[x/3, y/2, sin θ, cos θ]` (ZERO velocities, ZERO wind sensor!).
    - Layers 1..3 train strictly via local predictive coding (`e1, e2, e3`); control gradients
      NEVER update PCN weights.
    - During GPS/attitude blackouts (`observed=False`), coasts autonomously on the PCN's
      continuous-time ODE and estimates target error from its own internal `g1(x1)` prediction!
    """

    def __init__(
        self,
        sensory_pcn: DeepHierarchicalPCNet,
        motor_head: DroneControlHead,
        physics_cfg: DronePhysicsConfig | None = None,
        config: DronePCNConfig | None = None,
    ) -> None:
        self.physics = physics_cfg or DronePhysicsConfig()
        self.config = config or DronePCNConfig()
        if sensory_pcn.config.input_dim != 4:
            raise ValueError(f"Expected input_dim=4 ([x, y, sin, cos]), got {sensory_pcn.config.input_dim}")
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
        self, st_pcn: DeepNetworkState, obs_pos: Tensor, detach_interlayer: bool, observed: bool = True
    ) -> list[Tensor]:
        if not observed:
            return list(st_pcn.states)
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
        self, st_pcn: DeepNetworkState, posts: list[Tensor], thrusts: Tensor
    ) -> tuple[DeepNetworkState, list[Tensor], list[Tensor | None]]:
        L = self.sensory_pcn.num_levels
        top_priors: list[Tensor | None] = []
        with torch.no_grad():
            for l_idx in range(L - 1):
                top_priors.append(self.sensory_pcn.layers[l_idx + 1].predict(posts[l_idx + 1].detach()).detach())
            top_priors.append(None)
        eff_inp = _thrust_efference(thrusts, self.physics)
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

    def _rel_target(self, obs_pos: Tensor, target_xy: Tensor) -> Tensor:
        dx = target_xy[:, 0:1] / self.physics.x_limit - obs_pos[:, 0:1]
        dy = target_xy[:, 1:2] / self.physics.y_limit - obs_pos[:, 1:2]
        return torch.cat([dx, dy], dim=-1)

    def train_window(
        self,
        pcn_state: DeepNetworkState,
        env_state: Tensor,
        target_xy: Tensor,
        wind_xy: Tensor,
        prev_thrusts: Tensor,
        train_motor: bool = True,
        train_pcn: bool = True,
    ) -> tuple[DeepNetworkState, Tensor, Tensor, dict[str, float]]:
        K = self.config.horizon_k
        device = env_state.device
        dtype = env_state.dtype
        bsz = env_state.shape[0]
        L = self.sensory_pcn.num_levels

        st_pcn = pcn_state.detach()
        st_env = env_state.detach()
        u_prev = prev_thrusts.detach()

        do_motor = train_motor and (self.windows_done >= self.config.warmup_windows)
        if not do_motor:
            amp_tot = (0.4 + 0.6 * torch.rand(bsz, 1, device=device, dtype=dtype)) * 6.5
            amp_diff = (0.4 + 0.6 * torch.rand(bsz, 1, device=device, dtype=dtype)) * 3.8
            omega_f = 1.2 + 2.5 * torch.rand(bsz, 1, device=device, dtype=dtype)
            phi_f = 2.0 * math.pi * torch.rand(bsz, 1, device=device, dtype=dtype)

        pcn_bufs: list[list[Tensor]] = [[] for _ in range(L)]
        ctrl_buf: list[Tensor] = []
        dists: list[float] = []

        for k_idx in range(K):
            obs_pos = drone_position_obs(st_env, self.physics)
            posts = self._causal_assimilate(st_pcn, obs_pos, detach_interlayer=False, observed=True)
            if not do_motor:
                thrusts = _sample_hover_excite(st_env, k_idx, amp_tot, amp_diff, omega_f, phi_f, self.physics)
            else:
                rel_tgt = self._rel_target(obs_pos, target_xy)
                thrusts = self.motor_head(torch.cat([posts[self.config.motor_layer], rel_tgt], dim=-1))

            st_pcn, preds, tgts = self._causal_evolve(st_pcn, posts, thrusts)
            st_env = step_drone_rk4(st_env, thrusts, wind_xy, self.physics)

            obs_next = drone_position_obs(st_env, self.physics).detach()
            pcn_bufs[0].append(F.mse_loss(preds[0], obs_next))
            for l_idx in range(1, L):
                tgt = tgts[l_idx]
                assert tgt is not None
                pcn_bufs[l_idx].append(F.mse_loss(preds[l_idx], tgt))

            step_l, real_d = drone_step_cost(st_env, target_xy, thrusts, u_prev, self.physics)
            wt = 0.5 + 1.0 * (k_idx / max(1, K - 1))
            ctrl_buf.append(wt * step_l)
            dists.append(float(real_d.detach().item()))
            u_prev = thrusts

        pcn_grads: list[tuple[Tensor | None, ...]] = []
        pcn_loss_vals: list[float] = []
        for l_idx, buf in enumerate(pcn_bufs):
            loss_l = torch.stack(buf).mean()
            pcn_loss_vals.append(float(loss_l.detach().item()))
            if train_pcn:
                has_more = do_motor or (l_idx < L - 1)
                pcn_grads.append(
                    torch.autograd.grad(
                        loss_l,
                        list(self.sensory_pcn.layer_parameters(l_idx)),
                        retain_graph=has_more,
                        allow_unused=True,
                    )
                )

        ctrl_loss = torch.stack(ctrl_buf).mean()
        ctrl_loss_val = float(ctrl_loss.detach().item())
        motor_grads = (
            torch.autograd.grad(ctrl_loss, list(self.motor_head.parameters()), retain_graph=False, allow_unused=True)
            if do_motor
            else None
        )

        if train_pcn:
            for l_idx, (opt, g_l) in enumerate(zip(self.pcn_opts, pcn_grads)):
                opt.zero_grad(set_to_none=True)
                for p, g in zip(self.sensory_pcn.layer_parameters(l_idx), g_l):
                    if g is not None:
                        p.grad = g
                nn.utils.clip_grad_norm_(self.sensory_pcn.layer_parameters(l_idx), self.config.grad_clip)
                opt.step()

        if motor_grads is not None:
            self.motor_opt.zero_grad(set_to_none=True)
            for p, g in zip(self.motor_head.parameters(), motor_grads):
                if g is not None:
                    p.grad = g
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
                "mean_dist": float(sum(dists) / len(dists)),
            },
        )

    @torch.no_grad()
    def rollout_eval(
        self,
        init_state: Tensor,
        targets_seq: Tensor,
        winds_seq: Tensor,
        blind_steps: set[int] | None = None,
        rotor_fault_from: int | None = None,
        rotor_fault_scale: tuple[float, float] = (1.0, 0.80),
    ) -> dict[str, np.ndarray]:
        """Frozen evaluation rollout across waypoints, hidden wind, GPS blackouts, and rotor faults."""
        num_steps = targets_seq.shape[0]
        bsz = init_state.shape[0]
        device = init_state.device
        dtype = init_state.dtype
        st_pcn = self.sensory_pcn.init_state(batch_size=bsz, device=device, dtype=dtype)
        st_env = init_state.clone()
        L_dims = self.sensory_pcn.config.layer_dims

        out = {
            "t": np.arange(num_steps, dtype=np.float64) * self.physics.dt,
            "states": np.empty((num_steps, bsz, 6), dtype=np.float32),
            "thrusts": np.empty((num_steps, bsz, 2), dtype=np.float32),
            "obs_pred": np.empty((num_steps, bsz, 4), dtype=np.float32),
            "x1": np.empty((num_steps, bsz, L_dims[0]), dtype=np.float32),
            "x2": np.empty((num_steps, bsz, L_dims[1]), dtype=np.float32),
            "x3": np.empty((num_steps, bsz, L_dims[2]), dtype=np.float32),
        }

        for t_idx in range(num_steps):
            tgt_t = targets_seq[t_idx]
            wind_t = winds_seq[t_idx]
            if tgt_t.ndim == 1:
                tgt_t = tgt_t.unsqueeze(0).expand(bsz, -1)
            if wind_t.ndim == 1:
                wind_t = wind_t.unsqueeze(0).expand(bsz, -1)

            is_obs = not (blind_steps and t_idx in blind_steps)
            if is_obs:
                obs_pos = drone_position_obs(st_env, self.physics)
            else:
                # Strictly honest GPS/attitude blackout: use internal predicted position g1(x1_prior)!
                obs_pos = self.sensory_pcn.layers[0].predict(st_pcn.states[0])

            posts = self._causal_assimilate(st_pcn, obs_pos, detach_interlayer=True, observed=is_obs)
            rel_tgt = self._rel_target(obs_pos, tgt_t)
            thrusts = self.motor_head(torch.cat([posts[self.config.motor_layer], rel_tgt], dim=-1))
            st_pcn, preds, _ = self._causal_evolve(st_pcn, posts, thrusts)

            r_scale = None
            if rotor_fault_from is not None and t_idx >= rotor_fault_from:
                r_scale = torch.tensor([rotor_fault_scale], device=device, dtype=dtype).expand(bsz, -1)
            st_env = step_drone_rk4(st_env, thrusts, wind_t, self.physics, rotor_scale=r_scale)

            out["states"][t_idx] = st_env.cpu().numpy()
            out["thrusts"][t_idx] = thrusts.cpu().numpy()
            out["obs_pred"][t_idx] = preds[0].cpu().numpy()
            out["x1"][t_idx] = posts[0].cpu().numpy()
            out["x2"][t_idx] = posts[1].cpu().numpy()
            out["x3"][t_idx] = posts[2].cpu().numpy()
        return out


class SingleLayerODEDroneAgent:
    """Parameter-matched 1-Layer Predictive Neural ODE baseline for direct hierarchy comparison."""

    def __init__(
        self,
        physics_cfg: DronePhysicsConfig | None = None,
        state_dim: int = 48,
        hidden_dim: int = 128,
        leak: float = 0.2,
        horizon_k: int = 28,
        lr_ode: float = 2.5e-3,
        lr_motor: float = 4e-3,
        warmup_windows: int = 220,
        head_hidden: int | None = 64,
        grad_clip: float = 1.0,
    ) -> None:
        self.physics = physics_cfg or DronePhysicsConfig()
        self.state_dim = int(state_dim)
        self.horizon_k = int(horizon_k)
        self.warmup_windows = int(warmup_windows)
        self.grad_clip = float(grad_clip)

        vf = MLPVectorField(
            state_dim=state_dim,
            input_dim=4,
            hidden_dim=hidden_dim,
            num_layers=2,
            activation="tanh",
            dt_scale=1.0,
            leak=leak,
            output_init_scale=0.1,
        )
        pred = PredictorHead(state_dim=state_dim, target_dim=4)
        obs = ObservationUpdater(
            state_dim=state_dim,
            input_dim=4,
            hidden_dim=hidden_dim,
            activation="tanh",
            output_init_scale=0.1,
        )
        self.layer = ContinuousLayer(vf, pred, integrator="rk4", max_sub_dt=None, obs_updater=obs)
        self.motor_head = DroneControlHead(in_dim=state_dim + 2, physics=self.physics, hidden_dim=head_hidden)
        self.ode_opt = torch.optim.Adam(self.layer.parameters(), lr=lr_ode)
        self.motor_opt = torch.optim.Adam(self.motor_head.parameters(), lr=lr_motor)
        self.windows_done = 0

    def init_state(self, batch_size: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype)

    def _rel_target(self, obs_pos: Tensor, target_xy: Tensor) -> Tensor:
        dx = target_xy[:, 0:1] / self.physics.x_limit - obs_pos[:, 0:1]
        dy = target_xy[:, 1:2] / self.physics.y_limit - obs_pos[:, 1:2]
        return torch.cat([dx, dy], dim=-1)

    def train_window(
        self,
        ode_state: Tensor,
        env_state: Tensor,
        target_xy: Tensor,
        wind_xy: Tensor,
        prev_thrusts: Tensor,
        train_ode: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, float]]:
        K = self.horizon_k
        device = env_state.device
        dtype = env_state.dtype
        bsz = env_state.shape[0]
        st_x = ode_state.detach()
        st_env = env_state.detach()
        u_prev = prev_thrusts.detach()

        do_motor = self.windows_done >= self.warmup_windows
        if not do_motor:
            amp_tot = (0.4 + 0.6 * torch.rand(bsz, 1, device=device, dtype=dtype)) * 6.5
            amp_diff = (0.4 + 0.6 * torch.rand(bsz, 1, device=device, dtype=dtype)) * 3.8
            omega_f = 1.2 + 2.5 * torch.rand(bsz, 1, device=device, dtype=dtype)
            phi_f = 2.0 * math.pi * torch.rand(bsz, 1, device=device, dtype=dtype)

        pbuf: list[Tensor] = []
        cbuf: list[Tensor] = []
        dists: list[float] = []

        for k_idx in range(K):
            obs_pos = drone_position_obs(st_env, self.physics)
            x_post = self.layer.assimilate(st_x, obs_pos)
            if not do_motor:
                thrusts = _sample_hover_excite(st_env, k_idx, amp_tot, amp_diff, omega_f, phi_f, self.physics)
            else:
                rel_tgt = self._rel_target(obs_pos, target_xy)
                thrusts = self.motor_head(torch.cat([x_post, rel_tgt], dim=-1))

            eff = _thrust_efference(thrusts, self.physics)
            st_x = integrate_step(self.layer._integrator, self.layer.vector_field, x_post, eff, self.physics.dt, None)
            pred = self.layer.predict(st_x)
            st_env = step_drone_rk4(st_env, thrusts, wind_xy, self.physics)

            obs_next = drone_position_obs(st_env, self.physics).detach()
            pbuf.append(F.mse_loss(pred, obs_next))
            step_l, real_d = drone_step_cost(st_env, target_xy, thrusts, u_prev, self.physics)
            cbuf.append((0.5 + 1.0 * (k_idx / max(1, K - 1))) * step_l)
            dists.append(float(real_d.detach().item()))
            u_prev = thrusts

        e1_loss = torch.stack(pbuf).mean()
        ctrl_loss = torch.stack(cbuf).mean()
        if train_ode and not do_motor:
            self.ode_opt.zero_grad(set_to_none=True)
            e1_loss.backward()
            nn.utils.clip_grad_norm_(self.layer.parameters(), self.grad_clip)
            self.ode_opt.step()
        elif do_motor:
            if train_ode:
                g_ode = torch.autograd.grad(e1_loss, list(self.layer.parameters()), retain_graph=True, allow_unused=True)
            else:
                g_ode = None
            g_m = torch.autograd.grad(ctrl_loss, list(self.motor_head.parameters()), retain_graph=False, allow_unused=True)
            if g_ode is not None:
                self.ode_opt.zero_grad(set_to_none=True)
                for p, g in zip(self.layer.parameters(), g_ode):
                    if g is not None:
                        p.grad = g
                nn.utils.clip_grad_norm_(self.layer.parameters(), self.grad_clip)
                self.ode_opt.step()
            self.motor_opt.zero_grad(set_to_none=True)
            for p, g in zip(self.motor_head.parameters(), g_m):
                if g is not None:
                    p.grad = g
            nn.utils.clip_grad_norm_(self.motor_head.parameters(), self.grad_clip)
            self.motor_opt.step()

        self.windows_done += 1
        return (
            st_x.detach(),
            st_env.detach(),
            u_prev.detach(),
            {
                "e1": float(e1_loss.detach().item()),
                "ctrl_loss": float(ctrl_loss.detach().item()),
                "mean_dist": float(sum(dists) / len(dists)),
            },
        )

    @torch.no_grad()
    def rollout_eval(
        self,
        init_state: Tensor,
        targets_seq: Tensor,
        winds_seq: Tensor,
        blind_steps: set[int] | None = None,
        rotor_fault_from: int | None = None,
        rotor_fault_scale: tuple[float, float] = (1.0, 0.80),
    ) -> dict[str, np.ndarray]:
        num_steps = targets_seq.shape[0]
        bsz = init_state.shape[0]
        device = init_state.device
        dtype = init_state.dtype
        st_x = self.init_state(bsz, device=device, dtype=dtype)
        st_env = init_state.clone()
        out = {
            "t": np.arange(num_steps, dtype=np.float64) * self.physics.dt,
            "states": np.empty((num_steps, bsz, 6), dtype=np.float32),
            "thrusts": np.empty((num_steps, bsz, 2), dtype=np.float32),
            "obs_pred": np.empty((num_steps, bsz, 4), dtype=np.float32),
            "z": np.empty((num_steps, bsz, self.state_dim), dtype=np.float32),
        }
        for t_idx in range(num_steps):
            tgt_t = targets_seq[t_idx]
            wind_t = winds_seq[t_idx]
            if tgt_t.ndim == 1:
                tgt_t = tgt_t.unsqueeze(0).expand(bsz, -1)
            if wind_t.ndim == 1:
                wind_t = wind_t.unsqueeze(0).expand(bsz, -1)
            is_obs = not (blind_steps and t_idx in blind_steps)
            if is_obs:
                obs_pos = drone_position_obs(st_env, self.physics)
                x_post = self.layer.assimilate(st_x, obs_pos)
            else:
                obs_pos = self.layer.predict(st_x)
                x_post = st_x
            rel_tgt = self._rel_target(obs_pos, tgt_t)
            thrusts = self.motor_head(torch.cat([x_post, rel_tgt], dim=-1))
            eff = _thrust_efference(thrusts, self.physics)
            st_x = integrate_step(self.layer._integrator, self.layer.vector_field, x_post, eff, self.physics.dt, None)
            pred = self.layer.predict(st_x)
            r_scale = None
            if rotor_fault_from is not None and t_idx >= rotor_fault_from:
                r_scale = torch.tensor([rotor_fault_scale], device=device, dtype=dtype).expand(bsz, -1)
            st_env = step_drone_rk4(st_env, thrusts, wind_t, self.physics, rotor_scale=r_scale)
            out["states"][t_idx] = st_env.cpu().numpy()
            out["thrusts"][t_idx] = thrusts.cpu().numpy()
            out["obs_pred"][t_idx] = pred.cpu().numpy()
            out["z"][t_idx] = x_post.cpu().numpy()
        return out


class MemorylessDroneAgent:
    """Position + attitude memoryless MLP baseline (ZERO velocity, ZERO wind memory)."""

    def __init__(
        self,
        physics_cfg: DronePhysicsConfig | None = None,
        horizon_k: int = 28,
        hidden_dim: int = 64,
        lr: float = 4e-3,
        grad_clip: float = 1.0,
    ) -> None:
        self.physics = physics_cfg or DronePhysicsConfig()
        self.horizon_k = int(horizon_k)
        self.grad_clip = float(grad_clip)
        self.head = DroneControlHead(in_dim=6, physics=self.physics, hidden_dim=hidden_dim)
        self.opt = torch.optim.Adam(self.head.parameters(), lr=lr)

    def act(self, obs_pos: Tensor, target_xy: Tensor) -> Tensor:
        dx = target_xy[:, 0:1] / self.physics.x_limit - obs_pos[:, 0:1]
        dy = target_xy[:, 1:2] / self.physics.y_limit - obs_pos[:, 1:2]
        return self.head(torch.cat([obs_pos, dx, dy], dim=-1))

    def train_window(
        self, env_state: Tensor, target_xy: Tensor, wind_xy: Tensor, prev_thrusts: Tensor
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        st_env = env_state.detach()
        u_prev = prev_thrusts.detach()
        cbuf: list[Tensor] = []
        dists: list[float] = []
        for k_idx in range(self.horizon_k):
            obs_pos = drone_position_obs(st_env, self.physics)
            thrusts = self.act(obs_pos, target_xy)
            st_env = step_drone_rk4(st_env, thrusts, wind_xy, self.physics)
            step_l, real_d = drone_step_cost(st_env, target_xy, thrusts, u_prev, self.physics)
            cbuf.append((0.5 + 1.0 * (k_idx / max(1, self.horizon_k - 1))) * step_l)
            dists.append(float(real_d.detach().item()))
            u_prev = thrusts
        loss = torch.stack(cbuf).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.head.parameters(), self.grad_clip)
        self.opt.step()
        return st_env.detach(), u_prev.detach(), {
            "ctrl_loss": float(loss.detach().item()),
            "mean_dist": float(sum(dists) / len(dists)),
        }

    @torch.no_grad()
    def rollout_eval(
        self,
        init_state: Tensor,
        targets_seq: Tensor,
        winds_seq: Tensor,
        blind_steps: set[int] | None = None,
        rotor_fault_from: int | None = None,
        rotor_fault_scale: tuple[float, float] = (1.0, 0.80),
    ) -> dict[str, np.ndarray]:
        num_steps = targets_seq.shape[0]
        bsz = init_state.shape[0]
        device = init_state.device
        dtype = init_state.dtype
        st_env = init_state.clone()
        last_obs = drone_position_obs(st_env, self.physics)
        out = {
            "t": np.arange(num_steps, dtype=np.float64) * self.physics.dt,
            "states": np.empty((num_steps, bsz, 6), dtype=np.float32),
            "thrusts": np.empty((num_steps, bsz, 2), dtype=np.float32),
        }
        for t_idx in range(num_steps):
            tgt_t = targets_seq[t_idx]
            wind_t = winds_seq[t_idx]
            if tgt_t.ndim == 1:
                tgt_t = tgt_t.unsqueeze(0).expand(bsz, -1)
            if wind_t.ndim == 1:
                wind_t = wind_t.unsqueeze(0).expand(bsz, -1)
            is_obs = not (blind_steps and t_idx in blind_steps)
            if is_obs:
                last_obs = drone_position_obs(st_env, self.physics)
            thrusts = self.act(last_obs, tgt_t)
            r_scale = None
            if rotor_fault_from is not None and t_idx >= rotor_fault_from:
                r_scale = torch.tensor([rotor_fault_scale], device=device, dtype=dtype).expand(bsz, -1)
            st_env = step_drone_rk4(st_env, thrusts, wind_t, self.physics, rotor_scale=r_scale)
            out["states"][t_idx] = st_env.cpu().numpy()
            out["thrusts"][t_idx] = thrusts.cpu().numpy()
        return out
