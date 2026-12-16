"""Arbitrary-depth L-layer Hierarchical Continuous-Time Predictive Coding Network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor, nn

from neurons.dynamics import (
    CTGRUDynamics,
    ContinuousLayer,
    GRUKalmanAssimilator,
    GatedVectorField,
    MLPVectorField,
    ObservationUpdater,
    PredictorHead,
)
from neurons.integrators import integrate_step
from neurons.model import VALID_TOP_DOWN_MODES

DEEP_TOP_DOWN_MODES = (*VALID_TOP_DOWN_MODES, "state")


@dataclass
class DeepNetworkConfig:
    """Configuration for an L-layer continuous-time predictive coding hierarchy."""

    input_dim: int = 6
    layer_dims: tuple[int, ...] = (24, 12, 6)
    hidden_dims: tuple[int, ...] = (64, 64, 48)
    num_layers: int | tuple[int, ...] = 2
    activation: str = "tanh"
    integrator: str = "rk4"
    max_sub_dt: float | None = 0.04
    dt_scales: tuple[float, ...] = (1.0, 1.0, 1.0)
    leaks: tuple[float, ...] = (0.0, 0.0, 0.0)
    horizons: tuple[int, ...] = (1, 3, 10)  # horizons[0] unused (Layer 1 predicts u_next)
    output_init_scale: float = 0.1
    top_down_mode: str = "pred"
    top_down_strengths: tuple[float, ...] = (1.0, 1.0)  # length L - 1 (top-down into layers 0..L-2)
    observe_then_evolve: bool = True
    upper_coast_on_occlude: bool = False
    vf_type: str | tuple[str, ...] = "mlp"  # "mlp", "gated", "ct_gru", or per-layer tuple
    obs_type: str | tuple[str, ...] = "mlp"  # "mlp" (ungated residual) or "gru_kalman" (gated Kalman assimilator)


@dataclass
class DeepNetworkState:
    """Latent states and causal delay queues for all L layers."""

    states: tuple[Tensor, ...]
    # histories[l] stores delayed detached states of layer l (length horizons[l + 1]) for l = 0..L-2
    histories: tuple[tuple[Tensor, ...], ...]

    def detach(self) -> DeepNetworkState:
        return DeepNetworkState(
            states=tuple(x.detach() for x in self.states),
            histories=tuple(tuple(h.detach() for h in hist) for hist in self.histories),
        )


@dataclass
class DeepStepOutput:
    """Per-layer predictions, detached targets, and diagnostic derivatives."""

    preds: tuple[Tensor, ...]  # preds[0] predicts u_next; preds[l] predicts x_{l-1}.detach()
    targets: tuple[Tensor | None, ...]  # targets[0]=None (external u_next); targets[l]=x_{l-1}.detach()
    derivatives: tuple[Tensor, ...]


class DeepHierarchicalPCNet(nn.Module):
    """L-layer continuous-time predictive coding network with strict interlayer detachment.

    For each layer l in 0..L-1:
      - Bottom-up input: u(t) for l=0, else delayed detached x_{l-1}(t - H_l * dt)
      - Top-down prior (for l < L-1): g_{l+1}(x_{l+1}(t - dt)).detach()
      - Local prediction: g_l(x_l(t)) -> u(t + dt) for l=0, else x_{l-1}(t).detach()
    """

    def __init__(self, config: DeepNetworkConfig) -> None:
        super().__init__()
        L = len(config.layer_dims)
        if L < 2:
            raise ValueError(f"Need at least 2 layers, got {L}")
        if config.top_down_mode not in DEEP_TOP_DOWN_MODES:
            valid = ", ".join(DEEP_TOP_DOWN_MODES)
            raise ValueError(f"Unknown top_down_mode '{config.top_down_mode}'. Valid: {valid}")
        if not (len(config.hidden_dims) == len(config.dt_scales) == len(config.leaks) == len(config.horizons) == L):
            raise ValueError("hidden_dims, dt_scales, leaks, and horizons must all match len(layer_dims)")
        if len(config.top_down_strengths) != L - 1:
            raise ValueError(f"top_down_strengths must have length {L - 1}")
        if any(h < 1 for h in config.horizons):
            raise ValueError("All horizons must be >= 1")

        self.config = config
        self.num_levels = L

        vf_types = (config.vf_type,) * L if isinstance(config.vf_type, str) else tuple(config.vf_type)
        if len(vf_types) != L:
            raise ValueError(f"vf_type tuple must have length {L}, got {len(vf_types)}")
        obs_types = (config.obs_type,) * L if isinstance(config.obs_type, str) else tuple(config.obs_type)
        if len(obs_types) != L:
            raise ValueError(f"obs_type tuple must have length {L}, got {len(obs_types)}")
        num_layers_seq = (config.num_layers,) * L if isinstance(config.num_layers, int) else tuple(config.num_layers)
        if len(num_layers_seq) != L:
            raise ValueError(f"num_layers tuple must have length {L}, got {len(num_layers_seq)}")

        vf_registry = {"mlp": MLPVectorField, "gated": GatedVectorField, "ct_gru": CTGRUDynamics}
        obs_registry = {"mlp": ObservationUpdater, "gru_kalman": GRUKalmanAssimilator}

        layers: list[ContinuousLayer] = []
        for l_idx in range(L):
            state_dim = config.layer_dims[l_idx]
            bottom_dim = config.input_dim if l_idx == 0 else config.layer_dims[l_idx - 1]
            if (l_idx < L - 1) and (config.top_down_mode in ("pred", "error")):
                vf_in_dim = bottom_dim + state_dim
            elif (l_idx < L - 1) and (config.top_down_mode == "state"):
                vf_in_dim = bottom_dim + config.layer_dims[l_idx + 1]
            else:
                vf_in_dim = bottom_dim

            layer_vf_type = vf_types[l_idx]
            if layer_vf_type not in vf_registry:
                raise ValueError(f"Unknown vf_type '{layer_vf_type}'. Valid: {', '.join(vf_registry)}")
            layer_obs_type = obs_types[l_idx]
            if layer_obs_type not in obs_registry:
                raise ValueError(f"Unknown obs_type '{layer_obs_type}'. Valid: {', '.join(obs_registry)}")
            vf_cls = vf_registry[layer_vf_type]
            vf = vf_cls(
                state_dim=state_dim,
                input_dim=vf_in_dim,
                hidden_dim=config.hidden_dims[l_idx],
                num_layers=num_layers_seq[l_idx],
                activation=config.activation,
                dt_scale=config.dt_scales[l_idx],
                leak=config.leaks[l_idx],
                output_init_scale=config.output_init_scale,
            )
            pred = PredictorHead(state_dim=state_dim, target_dim=bottom_dim)
            obs_cls = obs_registry[layer_obs_type]
            obs = (
                obs_cls(
                    state_dim=state_dim,
                    input_dim=bottom_dim,
                    hidden_dim=config.hidden_dims[l_idx],
                    activation=config.activation,
                    output_init_scale=config.output_init_scale,
                )
                if config.observe_then_evolve
                else None
            )
            layers.append(
                ContinuousLayer(
                    vf,
                    pred,
                    integrator=config.integrator,
                    max_sub_dt=config.max_sub_dt,
                    obs_updater=obs,
                )
            )
        self.layers = nn.ModuleList(layers)

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DeepNetworkState:
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        states = tuple(
            torch.zeros(batch_size, dim, device=device, dtype=dtype)
            for dim in self.config.layer_dims
        )
        histories = tuple(
            tuple(torch.zeros_like(states[l_idx]) for _ in range(self.config.horizons[l_idx + 1]))
            for l_idx in range(self.num_levels - 1)
        )
        return DeepNetworkState(states=states, histories=histories)

    def layer_parameters(self, layer_idx: int) -> Iterator[nn.Parameter]:
        return self.layers[layer_idx].parameters()

    def _step_layer(self, l_idx: int, x: Tensor, inp: Tensor, top_prior: Tensor | None, dt: float | Tensor) -> Tensor:
        layer: ContinuousLayer = self.layers[l_idx]  # type: ignore[assignment]
        mode = self.config.top_down_mode
        if getattr(layer.vector_field, "is_direct_stepper", False):
            if top_prior is None or mode == "none":
                return layer.vector_field.step(x, inp, dt)  # type: ignore[union-attr]
            alpha = float(self.config.top_down_strengths[l_idx])
            if mode in ("pred", "state"):
                return layer.vector_field.step(x, torch.cat([inp, alpha * top_prior], dim=-1), dt)  # type: ignore[union-attr]
            if mode == "error":
                return layer.vector_field.step(x, torch.cat([inp, alpha * (x - top_prior)], dim=-1), dt)  # type: ignore[union-attr]
            x_e = layer.vector_field.step(x, inp, dt)  # type: ignore[union-attr]
            dt_t = dt if isinstance(dt, Tensor) else float(dt)
            w_rel = 1.0 - torch.exp(torch.as_tensor(-dt_t * alpha, device=x.device, dtype=x.dtype).clamp(min=-20.0, max=0.0))
            return (1.0 - w_rel) * x_e + w_rel * top_prior
        vf = self._build_vf(l_idx, top_prior)
        return integrate_step(layer._integrator, vf, x, inp, dt, self.config.max_sub_dt)

    def _build_vf(self, l_idx: int, top_prior: Tensor | None):
        layer: ContinuousLayer = self.layers[l_idx]  # type: ignore[assignment]
        mode = self.config.top_down_mode
        if top_prior is None or mode == "none":
            return layer.vector_field
        alpha = float(self.config.top_down_strengths[l_idx])
        if mode in ("pred", "state"):
            td = alpha * top_prior

            def _vf_pred(x: Tensor, inp: Tensor) -> Tensor:
                return layer.vector_field(x, torch.cat([inp, td], dim=-1))

            return _vf_pred
        if mode == "error":

            def _vf_err(x: Tensor, inp: Tensor) -> Tensor:
                return layer.vector_field(x, torch.cat([inp, alpha * (x - top_prior)], dim=-1))

            return _vf_err
        # pc_relax
        def _vf_relax(x: Tensor, inp: Tensor) -> Tensor:
            return layer.vector_field(x, inp) - alpha * (x - top_prior)

        return _vf_relax

    def step(
        self,
        state: DeepNetworkState,
        u_t: Tensor,
        dt: float | Tensor,
        observed: bool = True,
        obs_mask: Tensor | None = None,
        detach_interlayer: bool = True,
    ) -> tuple[DeepNetworkState, DeepStepOutput]:
        """Advance all L layers by dt.

        By default (`detach_interlayer=True`), interlayer boundaries are strictly detached.
        Setting `detach_interlayer=False` keeps bottom-up `u_t -> x1 -> ... -> xL` differentiable
        (while keeping top-down priors detached under `no_grad`), allowing closed-loop motor BPTT
        to compute exact sensory-to-motor Jacobians without updating sensory weights.
        """
        # Compute all top-down signals before stepping: raw upper state x_{l+1} for "state", else g_{l+1}(x_{l+1})
        top_priors: list[Tensor | None] = []
        with torch.no_grad():
            for l_idx in range(self.num_levels - 1):
                if self.config.top_down_mode == "state":
                    top_priors.append(state.states[l_idx + 1].detach())
                else:
                    upper: ContinuousLayer = self.layers[l_idx + 1]  # type: ignore[assignment]
                    top_priors.append(upper.predict(state.states[l_idx + 1].detach()).detach())
            top_priors.append(None)

        next_states: list[Tensor] = []
        preds: list[Tensor] = []
        targets: list[Tensor | None] = []
        derivs: list[Tensor] = []

        for l_idx in range(self.num_levels):
            layer: ContinuousLayer = self.layers[l_idx]  # type: ignore[assignment]
            vf = self._build_vf(l_idx, top_priors[l_idx])
            if l_idx == 0:
                bottom_inp = u_t
            else:
                h_prev = state.histories[l_idx - 1][0]
                bottom_inp = h_prev.detach() if detach_interlayer else h_prev

            if self.config.observe_then_evolve:
                if l_idx == 0 and obs_mask is not None:
                    x_post = layer.assimilate(state.states[l_idx], bottom_inp, obs_mask=obs_mask)
                else:
                    do_obs = observed if (l_idx == 0 or self.config.upper_coast_on_occlude) else True
                    x_post = layer.assimilate(state.states[l_idx], bottom_inp) if do_obs else state.states[l_idx]
                zero_inp = torch.zeros_like(bottom_inp)
                x_next = self._step_layer(l_idx, x_post, zero_inp, top_priors[l_idx], dt)
                with torch.no_grad():
                    dx_dt = vf(x_post.detach(), zero_inp)
            else:
                x_next = self._step_layer(l_idx, state.states[l_idx], bottom_inp, top_priors[l_idx], dt)
                with torch.no_grad():
                    dx_dt = vf(state.states[l_idx].detach(), bottom_inp.detach())

            y_pred = layer.predict(x_next)
            next_states.append(x_next)
            preds.append(y_pred)
            targets.append(None if l_idx == 0 else next_states[l_idx - 1].detach())
            derivs.append(dx_dt)

        next_histories = tuple(
            state.histories[l_idx][1:]
            + (next_states[l_idx].detach() if detach_interlayer else next_states[l_idx],)
            for l_idx in range(self.num_levels - 1)
        )
        return (
            DeepNetworkState(states=tuple(next_states), histories=next_histories),
            DeepStepOutput(
                preds=tuple(preds),
                targets=tuple(targets),
                derivatives=tuple(derivs),
            ),
        )
