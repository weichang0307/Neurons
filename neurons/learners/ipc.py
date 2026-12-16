"""Incremental Predictive Coding (iPC) learner — strictly 1-step local, zero BPTT."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkState
from neurons.learners.deep_tbptt import DeepStepRecord


@dataclass
class DeepIPCConfig:
    """Hyperparameters for strictly 1-step local Incremental Predictive Coding (zero BPTT)."""

    lrs: tuple[float, ...] = (3e-3, 3e-3, 3e-3)
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    infer_steps: int = 0
    infer_lr: float = 0.05
    update_every: int = 1


class DeepIPCLearner:
    """Strictly 1-step local iPC learner for L-layer DeepHierarchicalPCNet.

    - Zero backpropagation through time: all latent states and delay queues are detached
      at the end of every single timestep (effective temporal horizon K = 1).
    - Zero backpropagation across layers: each layer optimizes only its own local
      prediction error `e_l = MSE(g_l(x_l(t)), y_l(t))`.
    - Optional iterative PC state relaxation (`infer_steps > 0`) refines `x_l(t)` via local
      free-energy gradient descent before computing the local weight update.
    """

    def __init__(
        self,
        model: DeepHierarchicalPCNet,
        config: DeepIPCConfig | None = None,
    ) -> None:
        self.model = model
        L = model.num_levels
        if config is None:
            config = DeepIPCConfig(lrs=(3e-3,) * L)
        if len(config.lrs) != L:
            raise ValueError(f"Expected {L} learning rates, got {len(config.lrs)}")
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
        self.state: DeepNetworkState | None = None
        self._accum_grads: list[list[Tensor] | None] = [None for _ in range(L)]
        self._accum_counts: list[int] = [0 for _ in range(L)]
        self._step_in_window = 0
        self.step_count = 0
        self.update_count = 0

    def reset(self, batch_size: int = 1, device: torch.device | str | None = None) -> None:
        self.state = self.model.init_state(batch_size=batch_size, device=device)
        for l_idx in range(self.model.num_levels):
            self._accum_grads[l_idx] = None
            self._accum_counts[l_idx] = 0
        self._step_in_window = 0
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _to_batch(self, x: Tensor) -> Tensor:
        p = next(self.model.parameters())
        t = x.to(device=p.device, dtype=p.dtype)
        return t.unsqueeze(0) if t.ndim == 1 else t

    def _accumulate_layer_grads(self, l_idx: int, loss: Tensor) -> None:
        params = list(self.model.layer_parameters(l_idx))
        grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
        if self._accum_grads[l_idx] is None:
            self._accum_grads[l_idx] = [
                torch.zeros_like(p) if g is None else g.detach().clone()
                for p, g in zip(params, grads)
            ]
        else:
            acc = self._accum_grads[l_idx]
            assert acc is not None
            for i, g in enumerate(grads):
                if g is not None:
                    acc[i].add_(g.detach())
        self._accum_counts[l_idx] += 1

    def flush(self) -> bool:
        did_update = False
        for l_idx, opt in enumerate(self.opts):
            cnt = self._accum_counts[l_idx]
            acc = self._accum_grads[l_idx]
            if cnt == 0 or acc is None:
                continue
            opt.zero_grad(set_to_none=True)
            inv_cnt = 1.0 / float(cnt)
            for p, g in zip(self.model.layer_parameters(l_idx), acc):
                p.grad = g * inv_cnt
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            self._accum_grads[l_idx] = None
            self._accum_counts[l_idx] = 0
            did_update = True
        self._step_in_window = 0
        if did_update:
            self.update_count += 1
        return did_update

    def _relax_states(
        self,
        states: tuple[Tensor, ...],
        u_next: Tensor,
        target_observed: bool,
        target_mask: Tensor | None,
    ) -> tuple[Tensor, ...]:
        """Optional local PC state relaxation minimizing free energy before weight update."""
        xs = [x.detach().clone() for x in states]
        L = self.model.num_levels
        lr_x = float(self.config.infer_lr)
        for _ in range(self.config.infer_steps):
            new_xs: list[Tensor] = []
            with torch.no_grad():
                top_preds = [
                    self.model.layers[l_idx + 1].predict(xs[l_idx + 1])  # type: ignore[operator]
                    for l_idx in range(L - 1)
                ]
            for l_idx in range(L):
                x_var = xs[l_idx].detach().requires_grad_(True)
                layer = self.model.layers[l_idx]
                pred = layer.predict(x_var)  # type: ignore[operator]
                energy = torch.zeros((), device=x_var.device, dtype=x_var.dtype)
                if l_idx == 0:
                    if target_mask is not None:
                        m = target_mask.to(device=u_next.device, dtype=u_next.dtype).expand_as(u_next)
                        denom = torch.clamp(m.sum(), min=1.0)
                        energy = energy + (((pred - u_next) ** 2) * m).sum() / denom
                    elif target_observed:
                        energy = energy + F.mse_loss(pred, u_next)
                else:
                    energy = energy + F.mse_loss(pred, xs[l_idx - 1].detach())
                if l_idx < L - 1:
                    energy = energy + F.mse_loss(x_var, top_preds[l_idx].detach())
                (gx,) = torch.autograd.grad(energy, (x_var,), retain_graph=False)
                new_xs.append((x_var - lr_x * gx).detach())
            xs = new_xs
        return tuple(xs)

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
        assert self.state is not None

        # Always start from strictly detached state (zero BPTT)
        prev_state = self.state.detach()
        next_state, out = self.model.step(
            prev_state,
            u_tb,
            dt,
            observed=observed,
            obs_mask=obs_mask,
            detach_interlayer=True,
        )

        # Optional local PC state relaxation on x_l(t)
        if self.config.infer_steps > 0:
            relaxed = self._relax_states(next_state.states, u_nb, target_observed, target_mask)
            # Re-evaluate predictors at relaxed states while preserving dynamics grads via STE
            final_states = tuple(
                x_raw + (x_rel - x_raw.detach()) for x_raw, x_rel in zip(next_state.states, relaxed)
            )
            preds = tuple(
                self.model.layers[l_idx].predict(final_states[l_idx])  # type: ignore[operator]
                for l_idx in range(self.model.num_levels)
            )
            targets = tuple(
                None if l_idx == 0 else final_states[l_idx - 1].detach()
                for l_idx in range(self.model.num_levels)
            )
            next_histories = tuple(
                prev_state.histories[l_idx][1:] + (final_states[l_idx].detach(),)
                for l_idx in range(self.model.num_levels - 1)
            )
            self.state = DeepNetworkState(
                states=tuple(x.detach() for x in final_states),
                histories=next_histories,
            )
        else:
            preds = out.preds
            targets = out.targets
            self.state = next_state.detach()

        err_vals: list[float] = []
        for l_idx in range(self.model.num_levels):
            target = u_nb if l_idx == 0 else targets[l_idx]
            assert target is not None
            if l_idx == 0 and target_mask is not None:
                m = target_mask.to(device=target.device, dtype=target.dtype).expand_as(target)
                denom = torch.clamp(m.sum(), min=1.0)
                e_l = (((preds[0] - target) ** 2) * m).sum() / denom
                if float(m.sum().item()) > 0.0:
                    self._accumulate_layer_grads(0, e_l)
            else:
                e_l = F.mse_loss(preds[l_idx], target)
                if (l_idx == 0 and target_observed) or (l_idx > 0 and train_upper):
                    self._accumulate_layer_grads(l_idx, e_l)
            err_vals.append(float(e_l.detach().item()))

        self._step_in_window += 1
        self.step_count += 1

        with torch.no_grad():
            u_pred_det = preds[0].detach().cpu()
            states_det = tuple(x.detach().cpu() for x in self.state.states)
            d_norms = tuple(float(d.norm(dim=-1).mean().item()) for d in out.derivatives)
            s_norms = tuple(float(x.norm(dim=-1).mean().item()) for x in states_det)

        updated = False
        if self._step_in_window >= self.config.update_every:
            updated = self.flush()

        return DeepStepRecord(
            errors=tuple(err_vals),
            u_pred=u_pred_det,
            states=states_det,
            deriv_norms=d_norms,
            state_norms=s_norms,
            updated=updated,
        )
