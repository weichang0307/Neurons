"""Continuous-time MLP vector fields, predictors, and layer wrappers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.integrators import get_integrator, integrate_step

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "elu": nn.ELU,
}


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key not in _ACTIVATIONS:
        valid = ", ".join(sorted(_ACTIVATIONS))
        raise ValueError(f"Unknown activation '{name}'. Valid options: {valid}")
    return _ACTIVATIONS[key]()


class MLPVectorField(nn.Module):
    """Continuous-time MLP vector field: dx/dt = dt_scale * MLP([x, inp]) - leak * x."""

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        activation: str = "tanh",
        dt_scale: float = 1.0,
        leak: float = 0.0,
        output_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dt_scale = float(dt_scale)
        self.leak = float(leak)

        layers: list[nn.Module] = []
        in_features = state_dim + input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(_make_activation(activation))
            in_features = hidden_dim

        out_layer = nn.Linear(in_features, state_dim)
        nn.init.xavier_uniform_(out_layer.weight, gain=output_init_scale)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor, inp: Tensor) -> Tensor:
        z = torch.cat([x, inp], dim=-1)
        dx_dt = self.net(z)
        if self.dt_scale != 1.0:
            dx_dt = dx_dt * self.dt_scale
        if self.leak != 0.0:
            dx_dt = dx_dt - self.leak * x
        return dx_dt


class GatedVectorField(nn.Module):
    """Continuous-time gated (liquid) vector field with learned per-neuron update & leak gates.

    Computes a single fused projection `[g_in, g_leak, v_raw]` from the hidden trunk:
        dx/dt = dt_scale * (sigmoid(g_in) * v_raw - max_leak * sigmoid(g_leak) * x)

    - When `sigmoid(g_leak) -> 0` and `sigmoid(g_in) -> 1`, neuron `i` acts as a lossless integrator.
    - When `sigmoid(g_in) -> 0` and `sigmoid(g_leak) -> 0`, neuron `i` locks memory with zero drift.
    - When `sigmoid(g_leak) -> 1`, neuron `i` rapidly damps fast transients up to `max_leak`.
    - Explicitly continuous-time (`dx/dt`), preserving zero-shot variable-`dt` invariance.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        activation: str = "tanh",
        dt_scale: float = 1.0,
        leak: float = 2.0,
        output_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dt_scale = float(dt_scale)
        self.leak = float(leak)  # maximum adaptive leak rate per neuron

        layers: list[nn.Module] = []
        in_features = state_dim + input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(_make_activation(activation))
            in_features = hidden_dim
        self.trunk = nn.Sequential(*layers)

        self.head = nn.Linear(in_features, 3 * state_dim)
        with torch.no_grad():
            # Gate weights moderate, velocity weights small for smooth initial ODE trajectories
            nn.init.xavier_uniform_(self.head.weight[: 2 * state_dim], gain=0.5)
            nn.init.xavier_uniform_(self.head.weight[2 * state_dim :], gain=output_init_scale)
            self.head.bias[:state_dim].fill_(0.5)               # g_in -> sigmoid(0.5) ~= 0.62
            self.head.bias[state_dim : 2 * state_dim].fill_(-2.2)  # g_leak -> sigmoid(-2.2) ~= 0.10
            self.head.bias[2 * state_dim :].zero_()

    def forward(self, x: Tensor, inp: Tensor) -> Tensor:
        h = self.trunk(torch.cat([x, inp], dim=-1))
        g_in_raw, g_leak_raw, v_raw = self.head(h).chunk(3, dim=-1)
        g_in = torch.sigmoid(g_in_raw)
        dx_dt = g_in * v_raw
        if self.leak != 0.0:
            g_leak = torch.sigmoid(g_leak_raw)
            dx_dt = dx_dt - (self.leak * g_leak) * x
        if self.dt_scale != 1.0:
            dx_dt = dx_dt * self.dt_scale
        return dx_dt


class CTGRUDynamics(nn.Module):
    """Continuous-Time GRU (CT-GRU / CfC) evolution block with exact dt-modulated convex highway.

    Given state `x`, input `inp`, and continuous interval `dt >= 0`:
        rate = dt_scale * softplus(W_z(LN([x, inp])))
        alpha(dt) = 1 - exp(-dt * rate)          in [0, 1)
        r = sigmoid(W_r(LN([x, inp])))
        h_tilde = tanh(MLP_h(LN([r * x, inp])))  in (-1, 1)
        x(t + dt) = (1 - alpha(dt)) * x + alpha(dt) * h_tilde

    Properties:
    - Exact continuous-time boundary: dt = 0 => x(t + 0) == x(t); larger dt smoothly scales alpha(dt).
    - Unconditionally norm-bounded & stable over long open-loop horizons (convex blend with tanh target).
    - Single forward pass per step (~2x faster than RK2 midpoint) with reset gate `r` for sharp contacts.
    """

    is_direct_stepper: bool = True

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        activation: str = "silu",
        dt_scale: float = 1.0,
        leak: float = 0.0,
        output_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dt_scale = float(dt_scale)
        self.leak = float(leak)

        in_dim = state_dim + input_dim
        self.norm_g = nn.LayerNorm(in_dim)
        self.gate_proj = nn.Linear(in_dim, 2 * state_dim)

        self.norm_h = nn.LayerNorm(in_dim)
        cand_layers: list[nn.Module] = []
        c_in = in_dim
        for _ in range(max(1, num_layers)):
            cand_layers.append(nn.Linear(c_in, hidden_dim))
            cand_layers.append(nn.LayerNorm(hidden_dim))
            cand_layers.append(_make_activation(activation))
            c_in = hidden_dim
        cand_out = nn.Linear(c_in, state_dim)
        cand_layers.append(cand_out)
        self.cand_net = nn.Sequential(*cand_layers)

        with torch.no_grad():
            nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
            self.gate_proj.bias[:state_dim].fill_(1.0)    # reset gate r ~ 0.73 initially
            self.gate_proj.bias[state_dim:].zero_()       # softplus(0) ~= 0.693 -> clean dt_scale rate
            nn.init.xavier_uniform_(cand_out.weight, gain=max(0.5, output_init_scale))
            cand_out.bias.zero_()

    def step(self, x: Tensor, inp: Tensor, dt: float | Tensor) -> Tensor:
        xu = torch.cat([x, inp], dim=-1)
        r_raw, rate_raw = self.gate_proj(self.norm_g(xu)).chunk(2, dim=-1)
        r = torch.sigmoid(r_raw)
        rate = self.dt_scale * F.softplus(rate_raw)
        if isinstance(dt, Tensor):
            dt_t = dt.to(device=x.device, dtype=x.dtype)
            while dt_t.ndim < x.ndim:
                dt_t = dt_t.unsqueeze(-1)
        else:
            dt_t = float(dt)
        alpha = 1.0 - torch.exp((-dt_t * rate).clamp(min=-20.0, max=0.0))
        rxu = torch.cat([r * x, inp], dim=-1)
        h_tilde = torch.tanh(self.cand_net(self.norm_h(rxu)))
        return (1.0 - alpha) * x + alpha * h_tilde

    def forward(self, x: Tensor, inp: Tensor) -> Tensor:
        """Instantaneous effective derivative lim_{dt->0} (x(t+dt)-x(t))/dt = rate * (h_tilde - x)."""
        xu = torch.cat([x, inp], dim=-1)
        r_raw, rate_raw = self.gate_proj(self.norm_g(xu)).chunk(2, dim=-1)
        r = torch.sigmoid(r_raw)
        rate = self.dt_scale * F.softplus(rate_raw)
        rxu = torch.cat([r * x, inp], dim=-1)
        h_tilde = torch.tanh(self.cand_net(self.norm_h(rxu)))
        return rate * (h_tilde - x)


class PredictorHead(nn.Module):
    """Top-down predictor mapping a layer state x to a lower-level prediction."""

    def __init__(
        self,
        state_dim: int,
        target_dim: int,
        hidden_dim: int | None = None,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.target_dim = target_dim
        if hidden_dim is None:
            self.net: nn.Module = nn.Linear(state_dim, target_dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                _make_activation(activation),
                nn.Linear(hidden_dim, target_dim),
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ObservationUpdater(nn.Module):
    """Instantaneous predictive-coding observation update: x+ = x + MLP([x, u, u - g(x)])."""

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 64,
        activation: str = "tanh",
        output_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        in_features = state_dim + 2 * input_dim
        out_layer = nn.Linear(hidden_dim, state_dim)
        nn.init.xavier_uniform_(out_layer.weight, gain=output_init_scale)
        nn.init.zeros_(out_layer.bias)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            _make_activation(activation),
            out_layer,
        )

    def forward(self, x: Tensor, inp: Tensor, pred_err: Tensor) -> Tensor:
        return x + self.net(torch.cat([x, inp, pred_err], dim=-1))


class GRUKalmanAssimilator(nn.Module):
    """GRU-style Kalman observation assimilator with learned per-neuron reset (r) and Kalman gain (z).

    Given prior state `x`, observation `inp`, and prediction error `pred_err = inp - g(x)`:
        u = [inp, pred_err]
        r = sigmoid(W_r(LN([x, u])))
        z = sigmoid(W_z(LN([x, u])))
        x_tilde = tanh(W_h(LN([r * x, u])))
        x+ = (1 - z) * x + z * x_tilde

    Instantaneous (dt-invariant) and cleanly skipped when obs is None during blackouts.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 64,
        activation: str = "silu",
        output_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        in_features = state_dim + 2 * input_dim
        self.norm_g = nn.LayerNorm(in_features)
        self.gate_proj = nn.Linear(in_features, 2 * state_dim)
        self.norm_h = nn.LayerNorm(in_features)
        self.cand_proj = nn.Linear(in_features, state_dim)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
            self.gate_proj.bias[:state_dim].fill_(1.0)    # r ~ 0.73 (keep prior memory open)
            self.gate_proj.bias[state_dim:].fill_(-1.0)   # z ~ 0.27 (gentle initial Kalman gain)
            nn.init.xavier_uniform_(self.cand_proj.weight, gain=0.5)
            self.cand_proj.bias.zero_()

    def forward(self, x: Tensor, inp: Tensor, pred_err: Tensor) -> Tensor:
        u = torch.cat([inp, pred_err], dim=-1)
        xu = torch.cat([x, u], dim=-1)
        r_raw, z_raw = self.gate_proj(self.norm_g(xu)).chunk(2, dim=-1)
        r = torch.sigmoid(r_raw)
        z = torch.sigmoid(z_raw)
        rxu = torch.cat([r * x, u], dim=-1)
        x_tilde = torch.tanh(self.cand_proj(self.norm_h(rxu)))
        return (1.0 - z) * x + z * x_tilde


class ContinuousLayer(nn.Module):
    """Single continuous-time predictive-coding layer owning dynamics f and predictor g."""

    def __init__(
        self,
        vector_field: MLPVectorField | GatedVectorField | CTGRUDynamics,
        predictor: PredictorHead,
        integrator: str = "rk4",
        max_sub_dt: float | None = None,
        obs_updater: ObservationUpdater | GRUKalmanAssimilator | None = None,
    ) -> None:
        super().__init__()
        self.vector_field = vector_field
        self.predictor = predictor
        self.obs_updater = obs_updater
        self.integrator_name = integrator
        self.max_sub_dt = max_sub_dt
        self._integrator = get_integrator(integrator)

    @property
    def state_dim(self) -> int:
        return self.vector_field.state_dim

    def assimilate(
        self,
        x: Tensor,
        inp: Tensor,
        obs_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply instantaneous observation update using prediction error inp - g(x).

        If `obs_mask` is provided (shape broadcastable to `inp`, values in {0, 1}),
        unobserved channels are filled with `g(x).detach()` so their prediction error
        is identically zero while observed channels update normally.
        """
        if self.obs_updater is None:
            return x
        pred = self.predictor(x)
        if obs_mask is not None:
            mask = obs_mask.to(device=inp.device, dtype=inp.dtype)
            inp_eff = mask * inp + (1.0 - mask) * pred.detach()
            err = mask * (inp - pred)
            return self.obs_updater(x, inp_eff, err)
        err = inp - pred
        return self.obs_updater(x, inp, err)

    def derivative(self, x: Tensor, inp: Tensor) -> Tensor:
        return self.vector_field(x, inp)

    def step(self, x: Tensor, inp: Tensor, dt: float | Tensor) -> Tensor:
        if getattr(self.vector_field, "is_direct_stepper", False):
            return self.vector_field.step(x, inp, dt)  # type: ignore[union-attr]
        return integrate_step(self._integrator, self.vector_field, x, inp, dt, self.max_sub_dt)

    def predict(self, x: Tensor) -> Tensor:
        return self.predictor(x)
