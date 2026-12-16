"""Two-level Hierarchical Continuous-Time Predictive Coding Network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor, nn

from neurons.dynamics import ContinuousLayer, MLPVectorField, ObservationUpdater, PredictorHead
from neurons.integrators import integrate_step


VALID_TOP_DOWN_MODES = ("none", "pred", "error", "pc_relax")


@dataclass
class NetworkConfig:
    """Configuration for the two-level continuous-time predictive coding network."""

    input_dim: int = 1
    x1_dim: int = 16
    x2_dim: int = 8
    f1_hidden_dim: int = 64
    f2_hidden_dim: int = 64
    num_layers: int = 2
    activation: str = "tanh"
    g1_hidden_dim: int | None = None
    g2_hidden_dim: int | None = None
    integrator: str = "rk4"
    max_sub_dt: float | None = None
    dt_scale1: float = 1.0
    dt_scale2: float = 1.0
    leak1: float = 0.0
    leak2: float = 0.0
    output_init_scale: float = 0.1
    layer2_causal: bool = True
    layer2_horizon: int = 1
    top_down_mode: str = "pred"
    top_down_strength: float = 1.0
    observe_then_evolve: bool = False
    layer2_coast_on_occlude: bool = False


@dataclass
class NetworkState:
    """Continuous-time latent state carried across online steps."""

    x1: Tensor
    x2: Tensor
    x1_history: tuple[Tensor, ...]

    @property
    def prev_x1(self) -> Tensor:
        return self.x1_history[-1]

    @prev_x1.setter
    def prev_x1(self, value: Tensor) -> None:
        self.x1_history = self.x1_history[:-1] + (value,)

    def detach(self) -> NetworkState:
        return NetworkState(
            x1=self.x1.detach(),
            x2=self.x2.detach(),
            x1_history=tuple(h.detach() for h in self.x1_history),
        )


@dataclass
class StepOutput:
    """Predictions, detached local targets, and diagnostic derivatives for one step."""

    u_pred: Tensor
    x1_pred: Tensor
    x1_target: Tensor
    dx1_dt: Tensor
    dx2_dt: Tensor


class HierarchicalPCNet(nn.Module):
    """Two-level continuous-time dynamical system with detached local interlayer coupling.

    Layer 1: dx1/dt = f1(x1, u(t)),         g1(x1(t)) -> u(t + dt)
    Layer 2: dx2/dt = f2(x2, x1_drive),     g2(x2(t)) -> x1(t).detach()

    When `layer2_causal=True` (default), `x1_drive = x1(t - dt).detach()`, so Layer 2
    must predict `x1(t)` from past Layer 1 states without seeing `x1(t)` directly.
    When `layer2_causal=False`, `x1_drive = x1(t).detach()` (simultaneous reconstruction).
    """

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        if config.top_down_mode not in VALID_TOP_DOWN_MODES:
            valid = ", ".join(VALID_TOP_DOWN_MODES)
            raise ValueError(
                f"Unknown top_down_mode '{config.top_down_mode}'. Valid options: {valid}"
            )
        if config.layer2_horizon < 1:
            raise ValueError(f"layer2_horizon must be >= 1, got {config.layer2_horizon}")
        self.config = config

        f1_input_dim = (
            config.input_dim + config.x1_dim
            if config.top_down_mode in ("pred", "error")
            else config.input_dim
        )
        f1 = MLPVectorField(
            state_dim=config.x1_dim,
            input_dim=f1_input_dim,
            hidden_dim=config.f1_hidden_dim,
            num_layers=config.num_layers,
            activation=config.activation,
            dt_scale=config.dt_scale1,
            leak=config.leak1,
            output_init_scale=config.output_init_scale,
        )
        g1 = PredictorHead(
            state_dim=config.x1_dim,
            target_dim=config.input_dim,
            hidden_dim=config.g1_hidden_dim,
            activation=config.activation,
        )
        obs1 = (
            ObservationUpdater(
                state_dim=config.x1_dim,
                input_dim=config.input_dim,
                hidden_dim=config.f1_hidden_dim,
                activation=config.activation,
                output_init_scale=config.output_init_scale,
            )
            if config.observe_then_evolve
            else None
        )
        self.layer1 = ContinuousLayer(
            f1, g1, integrator=config.integrator, max_sub_dt=config.max_sub_dt, obs_updater=obs1
        )

        f2 = MLPVectorField(
            state_dim=config.x2_dim,
            input_dim=config.x1_dim,
            hidden_dim=config.f2_hidden_dim,
            num_layers=config.num_layers,
            activation=config.activation,
            dt_scale=config.dt_scale2,
            leak=config.leak2,
            output_init_scale=config.output_init_scale,
        )
        g2 = PredictorHead(
            state_dim=config.x2_dim,
            target_dim=config.x1_dim,
            hidden_dim=config.g2_hidden_dim,
            activation=config.activation,
        )
        obs2 = (
            ObservationUpdater(
                state_dim=config.x2_dim,
                input_dim=config.x1_dim,
                hidden_dim=config.f2_hidden_dim,
                activation=config.activation,
                output_init_scale=config.output_init_scale,
            )
            if config.observe_then_evolve
            else None
        )
        self.layer2 = ContinuousLayer(
            f2, g2, integrator=config.integrator, max_sub_dt=config.max_sub_dt, obs_updater=obs2
        )

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> NetworkState:
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        x1 = torch.zeros(batch_size, self.config.x1_dim, device=device, dtype=dtype)
        x2 = torch.zeros(batch_size, self.config.x2_dim, device=device, dtype=dtype)
        x1_history = tuple(torch.zeros_like(x1) for _ in range(self.config.layer2_horizon))
        return NetworkState(x1=x1, x2=x2, x1_history=x1_history)

    def layer1_parameters(self) -> Iterator[nn.Parameter]:
        return self.layer1.parameters()

    def layer2_parameters(self) -> Iterator[nn.Parameter]:
        return self.layer2.parameters()

    def _top_down_prior(self, state: NetworkState) -> Tensor:
        """Compute detached top-down prediction g2(x2(t - dt)) for Layer 1 feedback."""
        with torch.no_grad():
            return self.layer2.predict(state.x2.detach()).detach()

    def _layer1_vector_field(self, p2_detached: Tensor):
        """Build the Layer 1 ODE vector field incorporating any closed-loop top-down signal."""
        mode = self.config.top_down_mode
        alpha = float(self.config.top_down_strength)

        if mode == "none":
            return self.layer1.vector_field
        if mode == "pred":
            td = alpha * p2_detached

            def _vf_pred(x: Tensor, u: Tensor) -> Tensor:
                return self.layer1.vector_field(x, torch.cat([u, td], dim=-1))

            return _vf_pred
        if mode == "error":

            def _vf_error(x: Tensor, u: Tensor) -> Tensor:
                err2 = alpha * (x - p2_detached)
                return self.layer1.vector_field(x, torch.cat([u, err2], dim=-1))

            return _vf_error
        # mode == "pc_relax": dx1/dt = f1(x1, u) - alpha * (x1 - g2(x2).detach())
        def _vf_relax(x: Tensor, u: Tensor) -> Tensor:
            return self.layer1.vector_field(x, u) - alpha * (x - p2_detached)

        return _vf_relax

    def layer1_derivative(self, state: NetworkState, u_t: Tensor) -> Tensor:
        """Evaluate the exact (possibly closed-loop) dx1/dt at (state, u_t)."""
        p2 = self._top_down_prior(state)
        vf1 = self._layer1_vector_field(p2)
        return vf1(state.x1, u_t)

    def layer2_drive(self, state: NetworkState) -> Tensor:
        """Return the detached Layer 1 state driving Layer 2 at the current step."""
        return state.x1_history[0].detach()

    def step(
        self,
        state: NetworkState,
        u_t: Tensor,
        dt: float | Tensor,
        observed: bool = True,
    ) -> tuple[NetworkState, StepOutput]:
        """Advance both continuous-time layers by dt with strict detachment between layers.

        In `observe_then_evolve=True` mode, `u_t` is assimilated instantaneously when
        `observed=True`, and the ODEs then evolve autonomously across `dt` (zero input).
        """
        p2_detached = self._top_down_prior(state)
        vf1 = self._layer1_vector_field(p2_detached)

        if self.config.observe_then_evolve:
            x1_post = self.layer1.assimilate(state.x1, u_t) if observed else state.x1
            u_evolve = torch.zeros_like(u_t)
            x1_next = integrate_step(
                self.layer1._integrator, vf1, x1_post, u_evolve, dt, self.config.max_sub_dt
            )
            u_pred = self.layer1.predict(x1_next)

            x1_detached = x1_next.detach()
            x1_drive = state.x1_history[0].detach() if self.config.layer2_causal else x1_detached
            do_l2_obs = observed if self.config.layer2_coast_on_occlude else True
            x2_post = self.layer2.assimilate(state.x2, x1_drive) if do_l2_obs else state.x2
            x1_zero = torch.zeros_like(x1_drive)
            x2_next = self.layer2.step(x2_post, x1_zero, dt)
            x1_pred = self.layer2.predict(x2_next)

            with torch.no_grad():
                dx1_dt = vf1(x1_post.detach(), u_evolve)
                dx2_dt = self.layer2.derivative(x2_post.detach(), x1_zero)
        else:
            x1_next = integrate_step(
                self.layer1._integrator, vf1, state.x1, u_t, dt, self.config.max_sub_dt
            )
            u_pred = self.layer1.predict(x1_next)

            x1_detached = x1_next.detach()
            x1_drive = state.x1_history[0].detach() if self.config.layer2_causal else x1_detached

            x2_next = self.layer2.step(state.x2, x1_drive, dt)
            x1_pred = self.layer2.predict(x2_next)

            with torch.no_grad():
                dx1_dt = vf1(state.x1.detach(), u_t.detach())
                dx2_dt = self.layer2.derivative(state.x2.detach(), x1_drive)

        next_history = state.x1_history[1:] + (x1_detached,)
        next_state = NetworkState(
            x1=x1_next,
            x2=x2_next,
            x1_history=next_history,
        )
        output = StepOutput(
            u_pred=u_pred,
            x1_pred=x1_pred,
            x1_target=x1_detached,
            dx1_dt=dx1_dt,
            dx2_dt=dx2_dt,
        )
        return next_state, output
