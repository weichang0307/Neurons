"""Detached local truncated BPTT learner for L-layer DeepHierarchicalPCNet."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkState


@dataclass
class DeepLocalTBPTTConfig:
    """Hyperparameters for L-layer detached local truncated BPTT."""

    truncation_k: int = 5
    lrs: tuple[float, ...] = (3e-3, 3e-3, 3e-3)
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0


@dataclass
class DeepStepRecord:
    """Detached diagnostics returned after one online step of an L-layer PCN."""

    errors: tuple[float, ...]
    u_pred: Tensor
    states: tuple[Tensor, ...]
    deriv_norms: tuple[float, ...]
    state_norms: tuple[float, ...]
    updated: bool


class DeepLocalTBPTTLearner:
    """Independent per-layer K-step truncated BPTT for L-layer DeepHierarchicalPCNet."""

    def __init__(
        self,
        model: DeepHierarchicalPCNet,
        config: DeepLocalTBPTTConfig | None = None,
    ) -> None:
        self.model = model
        L = model.num_levels
        if config is None:
            config = DeepLocalTBPTTConfig(lrs=(3e-3,) * L)
        if len(config.lrs) != L:
            raise ValueError(f"Expected {L} learning rates, got {len(config.lrs)}")
        self.config = config
        self.opts = [
            torch.optim.Adam(model.layer_parameters(l_idx), lr=config.lrs[l_idx], weight_decay=config.weight_decay)
            for l_idx in range(L)
        ]
        self.state: DeepNetworkState | None = None
        self._bufs: list[list[Tensor]] = [[] for _ in range(L)]
        self._window_steps = 0
        self.step_count = 0
        self.update_count = 0

    def reset(self, batch_size: int = 1, device: torch.device | str | None = None) -> None:
        self.state = self.model.init_state(batch_size=batch_size, device=device)
        for buf in self._bufs:
            buf.clear()
        self._window_steps = 0
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _to_batch(self, x: Tensor) -> Tensor:
        p = next(self.model.parameters())
        t = x.to(device=p.device, dtype=p.dtype)
        return t.unsqueeze(0) if t.ndim == 1 else t

    def flush(self) -> bool:
        if self._window_steps == 0 and not any(self._bufs):
            return False
        did_update = False
        for l_idx, (opt, buf) in enumerate(zip(self.opts, self._bufs)):
            if not buf:
                continue
            loss = torch.stack(buf).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.layer_parameters(l_idx), self.config.grad_clip)
            opt.step()
            buf.clear()
            did_update = True
        self._window_steps = 0
        if self.state is not None:
            self.state = self.state.detach()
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
        assert self.state is not None

        self.state, out = self.model.step(
            self.state, u_tb, dt, observed=observed, obs_mask=obs_mask
        )

        err_vals: list[float] = []
        for l_idx in range(self.model.num_levels):
            target = u_nb if l_idx == 0 else out.targets[l_idx]
            assert target is not None
            if l_idx == 0 and target_mask is not None:
                m = target_mask.to(device=target.device, dtype=target.dtype)
                denom = torch.clamp(m.sum(), min=1.0)
                e_l = (((out.preds[0] - target) ** 2) * m).sum() / denom
                if float(m.sum().item()) > 0.0:
                    self._bufs[0].append(e_l)
            else:
                e_l = F.mse_loss(out.preds[l_idx], target)
                if (l_idx == 0 and target_observed) or (l_idx > 0 and train_upper):
                    self._bufs[l_idx].append(e_l)
            err_vals.append(float(e_l.item()))

        self._window_steps += 1
        self.step_count += 1

        with torch.no_grad():
            u_pred_det = out.preds[0].detach().cpu()
            states_det = tuple(x.detach().cpu() for x in self.state.states)
            d_norms = tuple(float(d.norm(dim=-1).mean().item()) for d in out.derivatives)
            s_norms = tuple(float(x.norm(dim=-1).mean().item()) for x in states_det)

        updated = False
        if self._window_steps >= self.config.truncation_k:
            updated = self.flush()

        return DeepStepRecord(
            errors=tuple(err_vals),
            u_pred=u_pred_det,
            states=states_det,
            deriv_norms=d_norms,
            state_norms=s_norms,
            updated=updated,
        )
