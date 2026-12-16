"""Detached local truncated BPTT learner for HierarchicalPCNet."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurons.learners.base import OnlineLearner, StepRecord
from neurons.model import HierarchicalPCNet


@dataclass
class LocalTBPTTConfig:
    """Hyperparameters for per-layer detached truncated BPTT."""

    truncation_k: int = 5
    lr1: float = 1e-3
    lr2: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    optimizer: str = "adam"


def _make_optimizer(
    name: str,
    params,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    key = name.lower()
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{name}'. Valid options: adam, adamw, sgd")


class LocalTBPTTLearner(OnlineLearner):
    """Online learner running independent K-step truncated BPTT per layer.

    Each layer has its own optimizer and strictly disjoint autograd graph because
    `HierarchicalPCNet.step` detaches `x1` before passing it into Layer 2.
    """

    def __init__(
        self,
        model: HierarchicalPCNet,
        config: LocalTBPTTConfig | None = None,
    ) -> None:
        super().__init__(model)
        self.config = config or LocalTBPTTConfig()
        if self.config.truncation_k < 1:
            raise ValueError(f"truncation_k must be >= 1, got {self.config.truncation_k}")

        self.opt1 = _make_optimizer(
            self.config.optimizer,
            self.model.layer1_parameters(),
            lr=self.config.lr1,
            weight_decay=self.config.weight_decay,
        )
        self.opt2 = _make_optimizer(
            self.config.optimizer,
            self.model.layer2_parameters(),
            lr=self.config.lr2,
            weight_decay=self.config.weight_decay,
        )

        self._e1_buf: list[Tensor] = []
        self._e2_buf: list[Tensor] = []
        self._window_steps: int = 0
        self.update_count: int = 0

    def reset(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> None:
        self.state = self.model.init_state(batch_size=batch_size, device=device)
        self._e1_buf.clear()
        self._e2_buf.clear()
        self._window_steps = 0
        self.opt1.zero_grad(set_to_none=True)
        self.opt2.zero_grad(set_to_none=True)

    def _to_batch(self, x: Tensor) -> Tensor:
        param = next(self.model.parameters())
        t = x.to(device=param.device, dtype=param.dtype)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def flush(self) -> bool:
        """Apply accumulated local updates and detach state at the truncation boundary."""
        if self._window_steps == 0 and not self._e1_buf and not self._e2_buf:
            return False

        did_update = False
        # Layer 1 local update (strictly isolated to layer1 parameters)
        if self._e1_buf:
            loss1 = torch.stack(self._e1_buf).mean()
            self.opt1.zero_grad(set_to_none=True)
            loss1.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.layer1_parameters(), self.config.grad_clip)
            self.opt1.step()
            self._e1_buf.clear()
            did_update = True

        # Layer 2 local update (strictly isolated to layer2 parameters)
        if self._e2_buf:
            loss2 = torch.stack(self._e2_buf).mean()
            self.opt2.zero_grad(set_to_none=True)
            loss2.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.layer2_parameters(), self.config.grad_clip)
            self.opt2.step()
            self._e2_buf.clear()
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
        train_layer2: bool = True,
    ) -> StepRecord:
        u_t_b = self._to_batch(u_t)
        u_next_b = self._to_batch(u_next)

        if self.state is None:
            self.reset(batch_size=u_t_b.shape[0], device=u_t_b.device)
        assert self.state is not None

        self.state, out = self.model.step(self.state, u_t_b, dt, observed=observed)

        e1 = F.mse_loss(out.u_pred, u_next_b)
        e2 = F.mse_loss(out.x1_pred, out.x1_target)

        if target_observed:
            self._e1_buf.append(e1)
        if train_layer2:
            self._e2_buf.append(e2)
        self._window_steps += 1
        self.step_count += 1

        with torch.no_grad():
            e1_val = float(e1.item())
            e2_val = float(e2.item())
            u_pred_det = out.u_pred.detach().cpu()
            x1_pred_det = out.x1_pred.detach().cpu()
            x1_det = self.state.x1.detach().cpu()
            x2_det = self.state.x2.detach().cpu()
            dx1_norm = float(out.dx1_dt.norm(dim=-1).mean().item())
            dx2_norm = float(out.dx2_dt.norm(dim=-1).mean().item())
            x1_norm = float(x1_det.norm(dim=-1).mean().item())
            x2_norm = float(x2_det.norm(dim=-1).mean().item())

        updated = False
        if self._window_steps >= self.config.truncation_k:
            updated = self.flush()

        return StepRecord(
            e1=e1_val,
            e2=e2_val,
            u_pred=u_pred_det,
            x1_pred=x1_pred_det,
            x1=x1_det,
            x2=x2_det,
            dx1_norm=dx1_norm,
            dx2_norm=dx2_norm,
            x1_norm=x1_norm,
            x2_norm=x2_norm,
            updated=updated,
        )
