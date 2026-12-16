"""Forward-mode Eligibility Propagation (e-prop) learner — zero BPTT, O(1) memory in time."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkState
from neurons.dynamics import ContinuousLayer
from neurons.learners.deep_tbptt import DeepStepRecord


def _act_forward_and_deriv(act: nn.Module, pre_act: Tensor) -> tuple[Tensor, Tensor]:
    """Compute activation h = sigma(a) and exact elementwise derivative sigma'(a) without autograd."""
    if isinstance(act, nn.Tanh):
        h = torch.tanh(pre_act)
        return h, 1.0 - h * h
    if isinstance(act, nn.ReLU):
        h = F.relu(pre_act)
        return h, (pre_act > 0).to(pre_act.dtype)
    if isinstance(act, nn.SiLU):
        sig = torch.sigmoid(pre_act)
        h = pre_act * sig
        return h, sig * (1.0 + pre_act * (1.0 - sig))
    if isinstance(act, nn.ELU):
        alpha = float(act.alpha)
        h = F.elu(pre_act, alpha=alpha)
        dh = torch.where(pre_act > 0, torch.ones_like(pre_act), h + alpha)
        return h, dh
    if isinstance(act, nn.GELU):
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + torch.erf(pre_act * inv_sqrt2))
        pdf = inv_sqrt2pi * torch.exp(-0.5 * pre_act * pre_act)
        return pre_act * cdf, cdf + pre_act * pdf
    raise ValueError(f"Unsupported activation module for analytical e-prop: {type(act).__name__}")


class _MLPTrace:
    """Forward-mode synaptic eligibility traces for an nn.Sequential([Linear, Act, ..., Linear])."""

    def __init__(self, seq: nn.Sequential) -> None:
        self.linears: list[nn.Linear] = []
        self.acts: list[nn.Module] = []
        for mod in seq:
            if isinstance(mod, nn.Linear):
                self.linears.append(mod)
            else:
                self.acts.append(mod)
        if len(self.linears) != len(self.acts) + 1:
            raise ValueError(
                f"Expected alternating [Linear, Act, ..., Linear], got {len(self.linears)} linears and {len(self.acts)} acts"
            )
        self.num_hidden = len(self.acts)
        # Hidden layer traces: e_W[k] shape (B, H_k, D_in_k), e_b[k] shape (B, H_k)
        self.e_W: list[Tensor] = []
        self.e_b: list[Tensor] = []
        # Output layer traces: e_in_out shape (B, H_last), e_b_out shape (B, 1)
        self.e_in_out: Tensor | None = None
        self.e_b_out: Tensor | None = None
        # Last forward pass activation derivatives for multi-hidden spatial backprojection
        self._last_dh: list[Tensor] = []

    def reset(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        self.e_W = [
            torch.zeros(batch_size, lin.out_features, lin.in_features, device=device, dtype=dtype)
            for lin in self.linears[:-1]
        ]
        self.e_b = [
            torch.zeros(batch_size, lin.out_features, device=device, dtype=dtype)
            for lin in self.linears[:-1]
        ]
        last = self.linears[-1]
        self.e_in_out = torch.zeros(batch_size, last.in_features, device=device, dtype=dtype)
        self.e_b_out = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        self._last_dh = [
            torch.zeros(batch_size, lin.out_features, device=device, dtype=dtype)
            for lin in self.linears[:-1]
        ]

    def decay(self, gamma: float) -> None:
        assert self.e_in_out is not None and self.e_b_out is not None
        if gamma == 0.0:
            for e_w, e_b in zip(self.e_W, self.e_b):
                e_w.zero_()
                e_b.zero_()
            self.e_in_out.zero_()
            self.e_b_out.zero_()
        else:
            for e_w, e_b in zip(self.e_W, self.e_b):
                e_w.mul_(gamma)
                e_b.mul_(gamma)
            self.e_in_out.mul_(gamma)
            self.e_b_out.mul_(gamma)

    def forward_stage(self, z: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor], Tensor]:
        """Run one forward pass through the MLP under no_grad, returning stage intermediates."""
        zs: list[Tensor] = []
        dhs: list[Tensor] = []
        cur = z
        for k in range(self.num_hidden):
            zs.append(cur)
            pre = F.linear(cur, self.linears[k].weight, self.linears[k].bias)
            cur, dh = _act_forward_and_deriv(self.acts[k], pre)
            dhs.append(dh)
        out = F.linear(cur, self.linears[-1].weight, self.linears[-1].bias)
        return out, zs, dhs, cur

    def add_stage_trace(
        self,
        zs: list[Tensor],
        dhs: list[Tensor],
        h_last: Tensor,
        scale: float,
    ) -> None:
        """Accumulate a forward-mode trace increment `scale * psi(t) * z(t)^T`."""
        assert self.e_in_out is not None and self.e_b_out is not None
        for k in range(self.num_hidden):
            dh = dhs[k]
            z = zs[k]
            self.e_W[k].add_(dh.unsqueeze(-1) * z.unsqueeze(-2), alpha=scale)
            self.e_b[k].add_(dh, alpha=scale)
        self.e_in_out.add_(h_last, alpha=scale)
        self.e_b_out.add_(scale)

    def set_last_dh(self, dhs: list[Tensor]) -> None:
        self._last_dh = dhs

    def backproject_input(self, delta_out: Tensor, in_slice: int) -> Tensor:
        """Exact instantaneous spatial Jacobian-vector product `J_MLP^T delta_out` w.r.t. input[:in_slice]."""
        g = delta_out @ self.linears[-1].weight
        for k in range(self.num_hidden - 1, -1, -1):
            g = (g * self._last_dh[k]) @ self.linears[k].weight
        return g[:, :in_slice]

    def compute_grads(self, delta_x: Tensor) -> list[tuple[nn.Parameter, Tensor]]:
        """Compute 3-factor e-prop parameter gradients from local learning signal `delta_x`."""
        assert self.e_in_out is not None and self.e_b_out is not None
        grads: list[tuple[nn.Parameter, Tensor]] = []

        # Output linear layer
        out_lin = self.linears[-1]
        grad_w_out = torch.einsum("bi,bj->ij", delta_x, self.e_in_out)
        grad_b_out = (delta_x * self.e_b_out).sum(dim=0)

        # Backproject spatially (instantaneous at time t) into hidden layers
        g = delta_x @ out_lin.weight  # (B, H_{last})
        hidden_grads: list[tuple[Tensor, Tensor]] = []
        for k in range(self.num_hidden - 1, -1, -1):
            gw = torch.einsum("bh,bhd->hd", g, self.e_W[k])
            gb = (g * self.e_b[k]).sum(dim=0)
            hidden_grads.append((gw, gb))
            if k > 0:
                g = (g * self._last_dh[k]) @ self.linears[k].weight

        hidden_grads.reverse()
        for k, (gw, gb) in enumerate(hidden_grads):
            lin = self.linears[k]
            grads.append((lin.weight, gw))
            if lin.bias is not None:
                grads.append((lin.bias, gb))
        grads.append((out_lin.weight, grad_w_out))
        if out_lin.bias is not None:
            grads.append((out_lin.bias, grad_b_out))
        return grads


@dataclass
class DeepEPropConfig:
    """Hyperparameters for strictly forward-mode e-prop (zero BPTT, O(1) memory in time)."""

    lrs: tuple[float, ...] = (1.5e-3, 1.5e-3, 1.5e-3)
    gammas: tuple[float, ...] = (0.7, 0.7, 0.7)
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    update_every: int = 1
    spatial_obs_backproj: bool = True


class DeepEPropLearner:
    """Strictly forward-mode e-prop learner for L-layer DeepHierarchicalPCNet.

    - Zero backpropagation through time: executes completely inside `torch.no_grad()`.
    - Maintains decaying forward-mode synaptic eligibility traces `(e_W, e_b)` for every
      layer's `vector_field` and `obs_updater`, multiplying by the instantaneous local
      prediction-error signal `delta_l(t) = W_{g_l}^T dL_l/dy_pred`.
    - When `gammas = (0, 0, ...)`, recovers exact 1-step local gradients on Euler dynamics
      and exact instantaneous gradients on predictors.
    """

    def __init__(
        self,
        model: DeepHierarchicalPCNet,
        config: DeepEPropConfig | None = None,
    ) -> None:
        self.model = model
        L = model.num_levels
        if config is None:
            config = DeepEPropConfig(lrs=(1.5e-3,) * L, gammas=(0.7,) * L)
        if len(config.lrs) != L:
            raise ValueError(f"Expected {L} learning rates, got {len(config.lrs)}")
        if len(config.gammas) != L:
            raise ValueError(f"Expected {L} gammas, got {len(config.gammas)}")
        if config.update_every < 1:
            raise ValueError(f"update_every must be >= 1, got {config.update_every}")
        self.config = config
        self.opts = [
            torch.optim.Adam(
                model.layer_parameters(l_idx),
                lr=config.lrs[l_idx],
                weight_decay=config.weight_decay,
            )
            for l_idx in range(L)
        ]

        self._vf_traces: list[_MLPTrace] = []
        self._obs_traces: list[_MLPTrace | None] = []
        for l_idx in range(L):
            layer: ContinuousLayer = model.layers[l_idx]  # type: ignore[assignment]
            if not isinstance(layer.predictor.net, nn.Linear):
                raise ValueError("DeepEPropLearner requires linear PredictorHead (hidden_dim=None)")
            self._vf_traces.append(_MLPTrace(layer.vector_field.net))
            self._obs_traces.append(
                _MLPTrace(layer.obs_updater.net) if layer.obs_updater is not None else None
            )

        self.state: DeepNetworkState | None = None
        self._last_dt: float = 0.0
        self._accum_grads: list[dict[int, Tensor]] = [{} for _ in range(L)]
        self._accum_counts: list[int] = [0 for _ in range(L)]
        self._step_in_window = 0
        self.step_count = 0
        self.update_count = 0

    def reset(self, batch_size: int = 1, device: torch.device | str | None = None) -> None:
        self.state = self.model.init_state(batch_size=batch_size, device=device)
        dev = self.state.states[0].device
        dtp = self.state.states[0].dtype
        for l_idx in range(self.model.num_levels):
            self._vf_traces[l_idx].reset(batch_size, dev, dtp)
            obs_tr = self._obs_traces[l_idx]
            if obs_tr is not None:
                obs_tr.reset(batch_size, dev, dtp)
            self._accum_grads[l_idx].clear()
            self._accum_counts[l_idx] = 0
        self._step_in_window = 0
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _to_batch(self, x: Tensor) -> Tensor:
        p = next(self.model.parameters())
        t = x.to(device=p.device, dtype=p.dtype)
        return t.unsqueeze(0) if t.ndim == 1 else t

    def _build_vf_input(self, l_idx: int, x: Tensor, bottom_inp: Tensor, top_prior: Tensor | None) -> Tensor:
        mode = self.model.config.top_down_mode
        if top_prior is None or mode == "none" or mode == "pc_relax":
            return torch.cat([x, bottom_inp], dim=-1)
        alpha = float(self.model.config.top_down_strengths[l_idx])
        if mode == "pred":
            return torch.cat([x, bottom_inp, alpha * top_prior], dim=-1)
        # error
        return torch.cat([x, bottom_inp, alpha * (x - top_prior)], dim=-1)

    def _pc_relax_term(self, l_idx: int, x: Tensor, top_prior: Tensor | None) -> Tensor | None:
        if top_prior is not None and self.model.config.top_down_mode == "pc_relax":
            alpha = float(self.model.config.top_down_strengths[l_idx])
            return -alpha * (x - top_prior)
        return None

    def _integrate_with_trace(
        self,
        l_idx: int,
        x0: Tensor,
        bottom_inp: Tensor,
        top_prior: Tensor | None,
        dt: float,
        gamma: float,
    ) -> tuple[Tensor, Tensor]:
        """Advance layer ODE under torch.no_grad() and update forward-mode vector_field traces."""
        layer: ContinuousLayer = self.model.layers[l_idx]  # type: ignore[assignment]
        vf = layer.vector_field
        tr = self._vf_traces[l_idx]
        integrator = layer.integrator_name.lower()

        max_sub = self.model.config.max_sub_dt
        if max_sub is not None and dt > max_sub:
            n_sub = int(math.ceil(dt / max_sub))
            sub_dt = dt / float(n_sub)
        else:
            n_sub = 1
            sub_dt = dt

        # Decay eligibility trace once per step (accounting for explicit leak if any)
        gamma_eff = gamma * max(0.0, 1.0 - dt * vf.leak) if vf.leak != 0.0 else gamma
        tr.decay(gamma_eff)

        def _eval_stage(x_cur: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor], Tensor]:
            z = self._build_vf_input(l_idx, x_cur, bottom_inp, top_prior)
            mlp_out, zs, dhs, h_last = tr.forward_stage(z)
            dx = mlp_out * vf.dt_scale if vf.dt_scale != 1.0 else mlp_out
            if vf.leak != 0.0:
                dx = dx - vf.leak * x_cur
            rel = self._pc_relax_term(l_idx, x_cur, top_prior)
            if rel is not None:
                dx = dx + rel
            return dx, zs, dhs, h_last

        x = x0
        dx_diag: Tensor | None = None
        last_dhs: list[Tensor] = tr._last_dh
        scale_base = sub_dt * vf.dt_scale

        for _ in range(n_sub):
            if integrator == "euler":
                k1, zs1, dhs1, h1 = _eval_stage(x)
                if dx_diag is None:
                    dx_diag = k1
                tr.add_stage_trace(zs1, dhs1, h1, scale=scale_base)
                last_dhs = dhs1
                x = x + sub_dt * k1
            elif integrator == "midpoint":
                k1, _, _, _ = _eval_stage(x)
                if dx_diag is None:
                    dx_diag = k1
                k2, zs2, dhs2, h2 = _eval_stage(x + 0.5 * sub_dt * k1)
                tr.add_stage_trace(zs2, dhs2, h2, scale=scale_base)
                last_dhs = dhs2
                x = x + sub_dt * k2
            elif integrator == "rk4":
                k1, zs1, dhs1, h1 = _eval_stage(x)
                if dx_diag is None:
                    dx_diag = k1
                k2, zs2, dhs2, h2 = _eval_stage(x + 0.5 * sub_dt * k1)
                k3, zs3, dhs3, h3 = _eval_stage(x + 0.5 * sub_dt * k2)
                k4, zs4, dhs4, h4 = _eval_stage(x + sub_dt * k3)
                tr.add_stage_trace(zs1, dhs1, h1, scale=scale_base / 6.0)
                tr.add_stage_trace(zs2, dhs2, h2, scale=scale_base / 3.0)
                tr.add_stage_trace(zs3, dhs3, h3, scale=scale_base / 3.0)
                tr.add_stage_trace(zs4, dhs4, h4, scale=scale_base / 6.0)
                # Average hidden derivatives across RK4 stages for multi-hidden spatial backproj
                last_dhs = [
                    (d1 + 2.0 * d2 + 2.0 * d3 + d4) / 6.0
                    for d1, d2, d3, d4 in zip(dhs1, dhs2, dhs3, dhs4)
                ]
                x = x + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                raise ValueError(f"Unsupported integrator '{integrator}' for DeepEPropLearner")

        tr.set_last_dh(last_dhs)
        self._last_dt = float(dt)
        assert dx_diag is not None
        return x, dx_diag

    def forward_with_traces(
        self,
        u_tb: Tensor,
        dt: float,
        observed: bool = True,
        obs_mask: Tensor | None = None,
    ) -> tuple[DeepNetworkState, tuple[Tensor, ...], tuple[Tensor | None, ...], tuple[Tensor, ...]]:
        """Advance all layers by `dt` under `torch.no_grad()`, updating eligibility traces."""
        assert self.state is not None
        L = self.model.num_levels

        with torch.no_grad():
            top_priors: list[Tensor | None] = []
            for l_idx in range(L - 1):
                upper: ContinuousLayer = self.model.layers[l_idx + 1]  # type: ignore[assignment]
                top_priors.append(upper.predict(self.state.states[l_idx + 1]))
            top_priors.append(None)

            next_states: list[Tensor] = []
            preds: list[Tensor] = []
            targets: list[Tensor | None] = []
            derivs: list[Tensor] = []

            for l_idx in range(L):
                layer: ContinuousLayer = self.model.layers[l_idx]  # type: ignore[assignment]
                gamma_l = float(self.config.gammas[l_idx])
                x_prev = self.state.states[l_idx]
                bottom_inp = u_tb if l_idx == 0 else self.state.histories[l_idx - 1][0]

                if self.model.config.observe_then_evolve:
                    obs_tr = self._obs_traces[l_idx]
                    assert obs_tr is not None
                    obs_tr.decay(gamma_l)

                    if l_idx == 0 and obs_mask is not None:
                        do_obs = True
                        pred_pre = layer.predict(x_prev)
                        m = obs_mask.to(device=bottom_inp.device, dtype=bottom_inp.dtype)
                        inp_eff = m * bottom_inp + (1.0 - m) * pred_pre
                        err = m * (bottom_inp - pred_pre)
                    else:
                        do_obs = observed if (l_idx == 0 or self.model.config.upper_coast_on_occlude) else True
                        if do_obs:
                            pred_pre = layer.predict(x_prev)
                            inp_eff = bottom_inp
                            err = bottom_inp - pred_pre
                        else:
                            inp_eff = bottom_inp
                            err = torch.zeros_like(bottom_inp)

                    if do_obs:
                        z_obs = torch.cat([x_prev, inp_eff, err], dim=-1)
                        delta_obs, zs_o, dhs_o, h_last_o = obs_tr.forward_stage(z_obs)
                        obs_tr.add_stage_trace(zs_o, dhs_o, h_last_o, scale=1.0)
                        obs_tr.set_last_dh(dhs_o)
                        x_post = x_prev + delta_obs
                    else:
                        x_post = x_prev

                    zero_inp = torch.zeros_like(bottom_inp)
                    x_next, dx_diag = self._integrate_with_trace(
                        l_idx, x_post, zero_inp, top_priors[l_idx], dt=dt, gamma=gamma_l
                    )
                else:
                    x_next, dx_diag = self._integrate_with_trace(
                        l_idx, x_prev, bottom_inp, top_priors[l_idx], dt=dt, gamma=gamma_l
                    )

                y_pred = layer.predict(x_next)
                next_states.append(x_next)
                preds.append(y_pred)
                targets.append(None if l_idx == 0 else next_states[l_idx - 1])
                derivs.append(dx_diag)

            next_histories = tuple(
                self.state.histories[l_idx][1:] + (next_states[l_idx],)
                for l_idx in range(L - 1)
            )
            self.state = DeepNetworkState(states=tuple(next_states), histories=next_histories)
        return self.state, tuple(preds), tuple(targets), tuple(derivs)

    def assimilate_with_traces(
        self,
        u_tb: Tensor,
        observed: bool = True,
    ) -> tuple[Tensor, ...]:
        """Zero-lag bottom-up observation assimilation under torch.no_grad() with e-prop traces."""
        assert self.state is not None
        L = self.model.num_levels
        posts: list[Tensor] = []
        with torch.no_grad():
            for l_idx in range(L):
                layer: ContinuousLayer = self.model.layers[l_idx]  # type: ignore[assignment]
                gamma_l = float(self.config.gammas[l_idx])
                x_prev = self.state.states[l_idx]
                obs_tr = self._obs_traces[l_idx]
                if obs_tr is None:
                    posts.append(x_prev)
                    continue
                obs_tr.decay(gamma_l)
                if not observed:
                    posts.append(x_prev)
                    continue
                bottom_inp = u_tb if l_idx == 0 else posts[l_idx - 1]
                pred_pre = layer.predict(x_prev)
                err = bottom_inp - pred_pre
                z_obs = torch.cat([x_prev, bottom_inp, err], dim=-1)
                delta_obs, zs_o, dhs_o, h_last_o = obs_tr.forward_stage(z_obs)
                obs_tr.add_stage_trace(zs_o, dhs_o, h_last_o, scale=1.0)
                obs_tr.set_last_dh(dhs_o)
                posts.append(x_prev + delta_obs)
        return tuple(posts)

    def evolve_with_traces(
        self,
        posts: tuple[Tensor, ...],
        efference_l0: Tensor,
        dt: float,
    ) -> tuple[DeepNetworkState, tuple[Tensor, ...], tuple[Tensor | None, ...]]:
        """Efference-conditioned continuous-time evolution under torch.no_grad() with e-prop traces."""
        assert self.state is not None
        L = self.model.num_levels
        next_states: list[Tensor] = []
        preds: list[Tensor] = []
        targets: list[Tensor | None] = []
        with torch.no_grad():
            top_priors: list[Tensor | None] = []
            for l_idx in range(L - 1):
                upper: ContinuousLayer = self.model.layers[l_idx + 1]  # type: ignore[assignment]
                top_priors.append(upper.predict(posts[l_idx + 1]))
            top_priors.append(None)

            for l_idx in range(L):
                layer: ContinuousLayer = self.model.layers[l_idx]  # type: ignore[assignment]
                gamma_l = float(self.config.gammas[l_idx])
                evolve_inp = efference_l0 if l_idx == 0 else torch.zeros_like(posts[l_idx - 1])
                x_next, _ = self._integrate_with_trace(
                    l_idx, posts[l_idx], evolve_inp, top_priors[l_idx], dt=dt, gamma=gamma_l
                )
                y_pred = layer.predict(x_next)
                next_states.append(x_next)
                preds.append(y_pred)
                targets.append(None if l_idx == 0 else next_states[l_idx - 1])

            self.state = DeepNetworkState(states=tuple(next_states), histories=self.state.histories)
        return self.state, tuple(preds), tuple(targets)

    def _accumulate_layer_eprop(self, l_idx: int, dL_dypred: Tensor, x_next: Tensor) -> None:
        layer: ContinuousLayer = self.model.layers[l_idx]  # type: ignore[assignment]
        pred_lin = layer.predictor.net
        assert isinstance(pred_lin, nn.Linear)

        # 1. Exact instantaneous local gradient for predictor head g_l
        grad_wg = dL_dypred.T @ x_next
        grad_bg = dL_dypred.sum(dim=0)

        # 2. Instantaneous local learning signal delta_l(t) = W_g^T dL/dy_pred
        delta_x = dL_dypred @ pred_lin.weight

        # 3. 3-factor e-prop gradients for vector_field & obs_updater
        param_grads: list[tuple[nn.Parameter, Tensor]] = [
            (pred_lin.weight, grad_wg),
        ]
        if pred_lin.bias is not None:
            param_grads.append((pred_lin.bias, grad_bg))
        param_grads.extend(self._vf_traces[l_idx].compute_grads(delta_x))
        obs_tr = self._obs_traces[l_idx]
        if obs_tr is not None:
            if self.config.spatial_obs_backproj and self._last_dt > 0.0:
                vf = layer.vector_field
                # Instantaneous within-step spatial Jacobian d(x_next)/d(x_post)^T delta_x (zero BPTT!)
                # Breaks the low-rank observation readout bottleneck so obs_updater learns hidden velocities.
                delta_obs = (1.0 - self._last_dt * vf.leak) * delta_x + (
                    self._last_dt * vf.dt_scale
                ) * self._vf_traces[l_idx].backproject_input(delta_x, x_next.shape[-1])
            else:
                delta_obs = delta_x
            param_grads.extend(obs_tr.compute_grads(delta_obs))

        acc = self._accum_grads[l_idx]
        for p, g in param_grads:
            pid = id(p)
            if pid not in acc:
                acc[pid] = g.clone()
            else:
                acc[pid].add_(g)
        self._accum_counts[l_idx] += 1

    def apply_local_targets(
        self,
        u_nb: Tensor,
        preds: tuple[Tensor, ...],
        targets: tuple[Tensor | None, ...],
        states: tuple[Tensor, ...],
        target_observed: bool = True,
        train_upper: bool = True,
        target_mask: Tensor | None = None,
        train_pcn: bool = True,
    ) -> tuple[tuple[float, ...], bool]:
        """Compute local errors and 3-factor e-prop updates for all sensory layers under no_grad."""
        err_vals: list[float] = []
        with torch.no_grad():
            for l_idx in range(self.model.num_levels):
                target = u_nb if l_idx == 0 else targets[l_idx]
                assert target is not None
                y_pred = preds[l_idx]
                if l_idx == 0 and target_mask is not None:
                    m = target_mask.to(device=target.device, dtype=target.dtype).expand_as(target)
                    denom = torch.clamp(m.sum(), min=1.0)
                    diff = (y_pred - target) * m
                    e_val = float(((diff**2).sum() / denom).item())
                    if train_pcn and float(m.sum().item()) > 0.0:
                        dL_dypred = (2.0 / denom) * diff
                        self._accumulate_layer_eprop(0, dL_dypred, states[0])
                else:
                    diff = y_pred - target
                    e_val = float((diff**2).mean().item())
                    should_train = train_pcn and (
                        (l_idx == 0 and target_observed) or (l_idx > 0 and train_upper)
                    )
                    if should_train:
                        dL_dypred = (2.0 / float(y_pred.numel())) * diff
                        self._accumulate_layer_eprop(l_idx, dL_dypred, states[l_idx])
                err_vals.append(e_val)

        updated = False
        if train_pcn:
            self._step_in_window += 1
            self.step_count += 1
            if self._step_in_window >= self.config.update_every:
                updated = self.flush()
        return tuple(err_vals), updated

    def flush(self) -> bool:
        did_update = False
        for l_idx, opt in enumerate(self.opts):
            cnt = self._accum_counts[l_idx]
            acc = self._accum_grads[l_idx]
            if cnt == 0 or not acc:
                continue
            opt.zero_grad(set_to_none=True)
            inv_cnt = 1.0 / float(cnt)
            for p in self.model.layer_parameters(l_idx):
                g = acc.get(id(p))
                if g is not None:
                    p.grad = g * inv_cnt
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            acc.clear()
            self._accum_counts[l_idx] = 0
            did_update = True
        self._step_in_window = 0
        if did_update:
            self.update_count += 1
        return did_update

    def step(
        self,
        u_t: Tensor,
        u_next: Tensor,
        dt: float | Tensor,
        observed: bool = True,
        target_observed: bool = True,
        train_upper: bool = True,
        obs_mask: Tensor | None = None,
        target_mask: Tensor | None = None,
    ) -> DeepStepRecord:
        u_tb = self._to_batch(u_t)
        u_nb = self._to_batch(u_next)
        if self.state is None:
            self.reset(batch_size=u_tb.shape[0], device=u_tb.device)
        dt_f = float(dt.item()) if isinstance(dt, Tensor) else float(dt)

        state, preds, targets, derivs = self.forward_with_traces(
            u_tb, dt=dt_f, observed=observed, obs_mask=obs_mask
        )
        errs, updated = self.apply_local_targets(
            u_nb,
            preds,
            targets,
            state.states,
            target_observed=target_observed,
            train_upper=train_upper,
            target_mask=target_mask,
            train_pcn=True,
        )
        with torch.no_grad():
            u_pred_det = preds[0].cpu()
            states_det = tuple(x.cpu() for x in state.states)
            d_norms = tuple(float(d.norm(dim=-1).mean().item()) for d in derivs)
            s_norms = tuple(float(x.norm(dim=-1).mean().item()) for x in states_det)

        return DeepStepRecord(
            errors=errs,
            u_pred=u_pred_det,
            states=states_det,
            deriv_norms=d_norms,
            state_norms=s_norms,
            updated=updated,
        )
