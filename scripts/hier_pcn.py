"""Hierarchical 3-neuron-cluster predictive-coding world model (HierPCN).

Every neuron is a scalar GRU unit (1 recurrent state, its own r/z/n gates). Level sizes default to
81 -> 27 -> 9 -> 3 -> 1: neurons are grouped in clusters of 3 consecutive neurons, each cluster connects to one
hub neuron in the next level, and those hubs form clusters of 3 again, up to a single top hub.

Level 1 (sensory): neuron i reads 3 distinct random inputs out of [obs prediction error (D), action (A)]
(every input is read by at least one neuron), plus the vis flag, its 2 cluster siblings and its hub (top-down).
It predicts the next value of each of its obs inputs from [its cluster's 3 states, its hub]. The model's obs
prediction for input j is the mean of the predictions of all neurons that read j.

Levels 2+ (hubs): a hub predicts the change of its 3 children since the last control step from
[children's previous states, its own state]; that prediction error, its 2 siblings and its own hub drive it.
Hubs step once per control step inside assimilate (so they keep running during blind imagination).

mode:
  "local"  fully local: no gradient crosses between neurons (every input from another neuron is detached).
           Level-1 neurons learn from their own prediction losses on their own inputs, hubs from their own PC
           loss. predict() and feat() are detached, so the trainer's obs / reward losses do not reach the model.
  "l1e2e"  level 1 is trained end-to-end by the obs loss through the mean prediction (level-1 laterals are not
           detached), hubs learn only by local PC (their inputs and their top-down / feat are detached).
  "e2e"    nothing detached; the obs loss trains every neuron, hub PC loss kept as an auxiliary.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ScalarGRULayer(nn.Module):
    """n independent scalar GRU units, each with its own input weights over an m-vector."""

    def __init__(self, n, m, gen):
        super().__init__()
        k = m ** -0.5
        self.wi = nn.Parameter((torch.rand(n, 3, m, generator=gen) * 2 - 1) * k)
        self.wh = nn.Parameter(torch.rand(n, 3, generator=gen) * 2 - 1)
        b = torch.zeros(n, 3)
        b[:, 1] = 1.0                                   # bias the update gate towards keeping state
        self.b = nn.Parameter(b)

    def forward(self, u, h):                            # u (B, n, m), h (B, n)
        gi = torch.einsum("bnm,ngm->bng", u, self.wi) + self.b
        gh = h.unsqueeze(-1) * self.wh
        r = torch.sigmoid(gi[..., 0] + gh[..., 0])
        z = torch.sigmoid(gi[..., 1] + gh[..., 1])
        n = torch.tanh(gi[..., 2] + r * gh[..., 2])
        return (1 - z) * n + z * h


def _siblings(x):
    """x (B, n) with n % 3 == 0 -> (B, n, 2): the other two members of each neuron's cluster."""
    B, n = x.shape
    c = x.view(B, n // 3, 3)
    return torch.stack([c.roll(-1, -1), c.roll(-2, -1)], -1).view(B, n, 2)


class HierPCN(nn.Module):
    def __init__(self, K, D, A, sizes=(81, 27, 9, 3, 1), fan_in=3, mode="local", pc_w=0.5, seed=0):
        super().__init__()
        assert mode in ("local", "l1e2e", "e2e")
        for a, b in zip(sizes, sizes[1:]):
            assert a == 3 * b, "each level must have 3x the neurons of the level above"
        self.K, self.D, self.A, self.sizes, self.mode, self.pc_w = K, D, A, list(sizes), mode, pc_w
        self.KD = K * D
        self.d = sum(sizes)                                       # feat size
        gen = torch.Generator().manual_seed(seed)
        n1, nin = sizes[0], self.KD + A
        # random wiring: 3 distinct inputs per level-1 neuron, every input covered at least once
        while True:
            idx = torch.stack([torch.randperm(nin, generator=gen)[:fan_in] for _ in range(n1)])
            if torch.bincount(idx.flatten(), minlength=nin).min() > 0:
                break
        self.register_buffer("idx", idx)                          # (n1, fan_in)
        is_obs = (idx < self.KD).float()
        self.register_buffer("is_obs", is_obs)
        # averaging matrix: connection (i, k) -> obs dim idx[i, k]
        M = torch.zeros(n1 * fan_in, self.KD)
        for c, j in enumerate(idx.flatten().tolist()):
            if j < self.KD:
                M[c, j] = 1.0
        M = M / M.sum(0, keepdim=True).clamp_min(1.0)
        self.register_buffer("avg", M)
        print(f"HierPCN wiring: obs dims read by {torch.bincount(idx.flatten(), minlength=nin)[:self.KD].tolist()} "
              f"neurons; action dims by {torch.bincount(idx.flatten(), minlength=nin)[self.KD:].tolist()}")
        # level 1: inputs = fan_in values + vis + 2 siblings + hub
        self.l1 = ScalarGRULayer(n1, fan_in + 4, gen)
        k = 4 ** -0.5
        self.l1_pred_w = nn.Parameter((torch.rand(n1, fan_in, 4, generator=gen) * 2 - 1) * k)
        self.l1_pred_b = nn.Parameter(torch.zeros(n1, fan_in))
        # hubs: inputs = 3 child PC errors + 2 siblings + own hub
        self.hubs = nn.ModuleList([ScalarGRULayer(n, 6, gen) for n in sizes[1:]])
        self.hub_pred_w = nn.ParameterList([nn.Parameter((torch.rand(n, 3, 4, generator=gen) * 2 - 1) * k)
                                            for n in sizes[1:]])
        self.hub_pred_b = nn.ParameterList([nn.Parameter(torch.zeros(n, 3)) for n in sizes[1:]])

    # ---- helpers -------------------------------------------------------------------------------------------
    def _cut(self, x, local_ok):
        """Detach a signal that comes from another neuron, if the mode requires it."""
        return x.detach() if local_ok else x

    def _parent(self, lv, xs):
        """Top-down input for level lv: the state of each neuron's hub (zeros for the top level)."""
        if lv + 1 >= len(xs):
            return xs[lv].new_zeros(xs[lv].shape)
        return xs[lv + 1].repeat_interleave(3, -1)

    def _sib(self, x):
        return _siblings(x) if x.shape[-1] % 3 == 0 and x.shape[-1] > 1 else x.new_zeros(*x.shape, 2)

    def _conn_pred(self, xs):
        """Level-1 per-connection predictions (B, n1, fan_in) of each neuron's inputs at the next step."""
        x1 = xs[0]
        loc = self.mode == "local"
        sib = self._cut(_siblings(x1), loc)
        hub = self._cut(self._parent(0, xs), self.mode != "e2e")
        f = torch.cat([x1.unsqueeze(-1), sib, hub.unsqueeze(-1)], -1)      # (B, n1, 4)
        return torch.einsum("bnf,nkf->bnk", f, self.l1_pred_w) + self.l1_pred_b

    # ---- world-model interface (matches ChipFlatGRU / ChipPCN2) ---------------------------------------------
    def init_state(self, B, dev):
        xs = [torch.zeros(B, n, device=dev) for n in self.sizes]
        return {"xs": xs, "xp": [x for x in xs], "err": torch.zeros(B, self.KD, device=dev),
                "vis": torch.zeros(B, 1, device=dev), "has_pred": False}

    def feat(self, st):
        xs = st["xs"]
        if self.mode == "local":
            return torch.cat(xs, -1).detach()
        if self.mode == "l1e2e":
            return torch.cat([xs[0]] + [x.detach() for x in xs[1:]], -1)
        return torch.cat(xs, -1)

    def predict(self, st):
        p = self._conn_pred(st["xs"]).flatten(1) @ self.avg                 # (B, KD)
        p = p.view(-1, self.K, self.D)
        return p.detach() if self.mode == "local" else p

    def assimilate(self, st, obs, vis):
        xs, xp = st["xs"], st["xp"]
        of = obs.flatten(1)
        aux = of.new_zeros(())
        cp = self._conn_pred(xs)                                            # (B, n1, fan_in)
        p = (cp.flatten(1) @ self.avg)
        err = vis * (of - p)
        if self.mode == "local":
            err = err.detach()
            if st["has_pred"]:                                              # each neuron's own input loss
                tgt = torch.cat([of, of.new_zeros(of.shape[0], self.A)], -1)[:, self.idx]   # (B, n1, fan_in)
                aux = aux + (((cp - tgt) ** 2) * self.is_obs).sum() / (self.is_obs.sum() * of.shape[0])
        # hubs: local PC on each cluster's change since the last control step, bottom-up
        new = [xs[0]]
        for lv in range(1, len(self.sizes)):
            child, childp = new[lv - 1].detach(), xp[lv - 1].detach()
            h = xs[lv]
            B, n = h.shape
            f = torch.cat([childp.view(B, n, 3), h.unsqueeze(-1)], -1)     # (B, n, 4)
            pd = torch.einsum("bnf,nkf->bnk", f, self.hub_pred_w[lv - 1]) + self.hub_pred_b[lv - 1]
            e = (child - childp).view(B, n, 3) - pd
            aux = aux + self.pc_w * (e ** 2).mean()
            hub_local = self.mode != "e2e"
            sib = self._cut(self._sib(h), hub_local)
            par = self._cut(self._parent(lv, xs), hub_local)
            u = torch.cat([e.detach() if hub_local else e, sib, par.unsqueeze(-1)], -1)
            new.append(self.hubs[lv - 1](u, h))
        return {"xs": new, "xp": [x for x in new], "err": err, "vis": vis, "has_pred": True}, aux

    def evolve(self, st, act, dt):
        xs = st["xs"]
        x1 = xs[0]
        loc = self.mode == "local"
        z = torch.cat([st["err"], act], -1)[:, self.idx]                  # (B, n1, fan_in)
        vis = st["vis"].expand(-1, x1.shape[1]).unsqueeze(-1)
        sib = self._cut(_siblings(x1), loc)
        hub = self._cut(self._parent(0, xs), self.mode != "e2e")
        u = torch.cat([z, vis, sib, hub.unsqueeze(-1)], -1)
        x1 = self.l1(u, x1)
        return {"xs": [x1] + xs[1:], "xp": st["xp"], "err": st["err"], "vis": st["vis"],
                "has_pred": st["has_pred"]}, x1.new_zeros(())
