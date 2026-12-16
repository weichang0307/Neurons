"""ChipPCN2 with slot-selection gates on the observation heads.

Each L1 slot i has its own decoder dec_i(x_i) -> full obs. Output dim j is read as a gated mixture over slots:
    pred_j = sum_i G[j, i] * dec_i(x_i)_j,     G[j, :] = softmax over slots
gate="static":  G is a learned (K*D, n) logit table (same for every state).
gate="dyn":     G[b, j, i] = softmax_i( q_j . k(x_i) / sqrt(dk) ), learned per-output queries, per-slot keys
                (state-dependent routing, e.g. could follow gait phase).
route=True:     slot i's updater receives only its share of the error, G[:, i] * (obs - pred) (G detached:
                credit assignment), so slots are pushed to specialise. route=False: every slot sees the full error.
gate="qctx":    G = softmax_i( q_j(c) . k_i(x_i) / sqrt(dk) ): context-dependent queries, q_j(c) = q_j + W c,
                c = [L2 state g, body ID] (top-down: L2 asks, L1 slots answer with keys).
gate="direct":  G = softmax over slots of MLP([x_1..x_n, g, body ID]) reshaped (J, n): unconstrained logits.
topk:           if > 0, each output dim keeps only its top-k slot logits (others -inf) -> sparse routing: unselected
                slots get no gradient through that output.
The body ID is whatever the action carries beyond the first base_A dims (wm_ablation --body-id appends 2).
An entropy penalty (ent_w) on G makes the gate commit. Base model is the e2e PCN (top-down not detached).
"""
import math

import torch
import torch.nn as nn

from hw_chip_rl import ChipPCN2, relu_mlp


class GatedPCN2(ChipPCN2):
    def __init__(self, K, D, A, n_grp=3, d1=32, d2=32, h=128, gate="static", route=True, ent_w=0.02, dk=16, base_A=6,
                 topk=0):
        super().__init__(K, D, A, n_grp, d1, d2, h, e2e=True, heads=True)
        self.heads = False                        # harness: train the single gated prediction
        self.gate, self.route, self.ent_w, self.dk = gate, route, ent_w, dk
        J = K * D
        self.J, self.n_id, self.base_A, self.topk = J, max(0, A - base_A), base_A, topk
        c_dim = d2 + self.n_id
        if gate == "static":
            self.g_logit = nn.Parameter(0.01 * torch.randn(J, n_grp))
        elif gate == "direct":
            self.g_mlp = relu_mlp(n_grp * d1 + c_dim, h, J * n_grp, 1)
        else:
            self.q = nn.Parameter(torch.randn(J, dk) / math.sqrt(dk))
            self.keys = nn.ModuleList([nn.Linear(d1, dk) for _ in range(n_grp)])
            if gate == "qctx":
                self.q_ctx = nn.Linear(c_dim, J * dk)
                nn.init.normal_(self.q_ctx.weight, std=0.02), nn.init.zeros_(self.q_ctx.bias)
        self._ent = None

    def gates(self, st):                          # (B, J, n)
        B = st["x"].shape[0]
        if self.gate == "static":
            return self.g_logit.softmax(-1).expand(B, -1, -1)
        c = torch.cat([st["g"], st.get("id", st["g"].new_zeros(B, self.n_id))], -1)
        if self.gate == "direct":
            logit = self.g_mlp(torch.cat([st["x"], c], -1)).view(B, self.J, self.n)
        else:
            xs = st["x"].split(self.d1, -1)
            k = torch.stack([kf(xi) for xi, kf in zip(xs, self.keys)], 1)        # (B, n, dk)
            if self.gate == "qctx":
                q = self.q + self.q_ctx(c).view(B, self.J, self.dk)            # (B, J, dk)
                logit = torch.einsum("bjd,bnd->bjn", q, k) / math.sqrt(self.dk)
            else:
                logit = torch.einsum("jd,bnd->bjn", self.q, k) / math.sqrt(self.dk)
        if self.topk and self.topk < self.n:
            kth = logit.topk(self.topk, -1).values[..., -1:]
            logit = logit.masked_fill(logit < kth, float("-inf"))
        return logit.softmax(-1)

    def _slot_preds(self, st):                    # (B, J, n)
        xs = st["x"].split(self.d1, -1)
        return torch.stack([dec(xi) for xi, dec in zip(xs, self.decs)], -1)

    def _pred_gate(self, st):
        G = self.gates(st)
        p = (G * self._slot_preds(st)).sum(-1)
        ent = -(G * G.clamp_min(1e-8).log()).sum(-1).mean()
        return p.view(-1, self.K, self.D), G, ent

    def predict(self, st):
        return self._pred_gate(st)[0]

    def predict_all(self, st):
        return self.predict(st)[None]

    def assimilate(self, st, obs, vis):
        x, g = st["x"], st["g"]
        v = vis.unsqueeze(-1)
        anyv = (vis.sum(1, keepdim=True) > 1e-3).to(x.dtype)
        p, G, ent = self._pred_gate(st)
        err = (v * (obs - p)).flatten(1)                                    # (B, J)
        if self.route:
            errs = [G[..., i].detach() * err for i in range(self.n)]
        else:
            errs = [err] * self.n
        of = (obs * v).flatten(1)
        td = self._td(g)
        xs = x.split(self.d1, -1)
        x = torch.cat([xi + anyv * up(torch.cat([xi, of, e, vis, td], -1))
                       for xi, e, up in zip(xs, errs, self.upds)], -1)
        aux = self.ent_w * ent
        xp, xd = st["xp"].detach(), x.detach()
        pdx = self.l1_pred(torch.cat([xp, g], -1))
        e1 = (xd - xp) - pdx
        aux = aux + self.pc_w * (e1 ** 2).mean()
        g = self.gru2(self.l2_in(torch.cat([xd, e1.detach()], -1)), g)
        return {"x": x, "g": g, "xp": x, "id": st.get("id", x.new_zeros(x.shape[0], self.n_id))}, aux

    def init_state(self, B, dev):
        st = super().init_state(B, dev)
        st["id"] = torch.zeros(B, self.n_id, device=dev)
        return st

    def evolve(self, st, act, dt):
        out, aux = super().evolve(st, act, dt)
        out["id"] = act[:, self.base_A:self.base_A + self.n_id]
        return out, aux
