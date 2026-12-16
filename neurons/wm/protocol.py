"""Shared training + evaluation protocol for the wide world-model benchmark.

Training (identical for every model and dataset):
    windows of C context + B blind + R re-lock steps; during the blind segment no observations are
    given; 10% of the remaining observations are randomly dropped. Loss = MSE of the next-observation
    prediction on *observable* targets only (no supervision behind occluders), blind segment x2.5,
    plus the model's own auxiliary loss.

Evaluation on held-out episodes (all errors are MSE in train-standardized observation units, NMSE):
    open-loop   C observed steps, then H blind steps: NMSE averaged over the first h blind steps
    copy        same, for the trivial "repeat the last seen observation" predictor (reference)
    one-step    filtering with every observation, one-step-ahead NMSE
    occluded    one-step NMSE on targets that are hidden at that step (object permanence)
    drop50      one-step NMSE when 50% of observations are randomly withheld
    dt2x        open-loop with every other frame and a doubled time step (zero-shot)
    ood         open-loop NMSE on the out-of-distribution split
    probes      ridge-regression R^2 from the latent to hidden variables, while filtering and blind
    twin        counterfactual pairs (same start + actions, different hidden properties): R^2 of the
                predicted a-b difference against the true a-b difference during the blind segment
                (Physion++-style: 0 = the model ignores the hidden property, 1 = fully inferred)
    switch      hidden parameters change at t=48; open-loop NMSE@16 after 12 post-switch observations,
                and the same on identical episodes without the switch (adaptation cost = ratio)

Training keeps the checkpoint with the best validation open-loop NMSE (10% of training episodes held out).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

C_CTX, B_BLIND, R_RELOCK = 16, 32, 8
SWITCH_T = 48


# =====================================================================================
# data helpers
# =====================================================================================

def normalizer(data: dict[str, Any]) -> dict[str, Tensor]:
    tr = data["splits"]["train"]
    obs, w = tr["obs"], (tr["vis"] * tr["valid"]).unsqueeze(-1)
    D = obs.shape[-1]
    o = obs.reshape(-1, D)
    ww = w.reshape(-1, 1)
    mu = (o * ww).sum(0) / ww.sum()
    sd = (((o - mu) ** 2 * ww).sum(0) / ww.sum()).sqrt().clamp_min(1e-3)
    A = tr["act"].shape[-1]
    if A:
        a = tr["act"].reshape(-1, A)
        amu, asd = a.mean(0), a.std(0).clamp_min(1e-3)
    else:
        amu, asd = torch.zeros(0), torch.ones(0)
    return {"mu": mu, "sd": sd, "amu": amu, "asd": asd}


def to_device(split: dict[str, Any], nz: dict[str, Tensor], dev: torch.device) -> dict[str, Tensor]:
    return {
        "obs": ((split["obs"] - nz["mu"]) / nz["sd"]).to(dev),
        "vis": split["vis"].to(dev),
        "valid": split["valid"].to(dev),
        "act": ((split["act"] - nz["amu"]) / nz["asd"]).to(dev),
        "lat": split["lat"],
    }


# =====================================================================================
# training
# =====================================================================================

def train_model(model, data: dict[str, Any], dev: torch.device, steps: int = 2500, bs: int = 128,
                lr: float = 2e-3, seed: int = 0, p_drop: float = 0.1, log_every: int = 0,
                graph: bool = True, val_every: int = 250) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    nz = normalizer(data)
    tr = to_device(data["splits"]["train"], nz, dev)
    dt = float(data["dt"])
    n_all = tr["obs"].shape[0]
    n_val = min(max(64, n_all // 10), max(1, n_all // 5))
    val = {k: (v[n_all - n_val:] if k != "lat" else None) for k, v in tr.items()}
    obs, vis, valid, act = (tr[k][: n_all - n_val] for k in ("obs", "vis", "valid", "act"))
    N, T = obs.shape[:2]
    # full-episode windows; the blind segment (B steps) starts at a random time >= C, so the model is
    # trained on long-running filtering, not only on fresh 16-step contexts
    L = T - 1
    assert L >= C_CTX + B_BLIND + R_RELOCK
    model.to(dev).train()
    params = list(model.parameters())
    use_graph = graph and dev.type == "cuda"
    lr_t = torch.tensor(lr, device=dev)
    opt = torch.optim.AdamW(params, lr=lr_t if use_graph else lr, weight_decay=1e-4, capturable=use_graph)
    ar = torch.arange(L + 1, device=dev)
    arL = torch.arange(L, device=dev)
    K, D, A = obs.shape[2], obs.shape[3], act.shape[2]
    sb = {  # static batch buffers (CUDA-graph inputs)
        "o": torch.zeros(bs, L + 1, K, D, device=dev), "v": torch.zeros(bs, L + 1, K, device=dev),
        "va": torch.zeros(bs, L + 1, K, device=dev), "a": torch.zeros(bs, L + 1, A, device=dev),
        "m": torch.zeros(bs, L, device=dev), "seg": torch.ones(bs, L, device=dev),
    }

    def sample_batch() -> None:
        ei = torch.randint(0, N, (bs,), device=dev)
        tt = ar[None].expand(bs, -1)
        sb["o"].copy_(obs[ei[:, None], tt])
        sb["v"].copy_(vis[ei[:, None], tt])
        sb["va"].copy_(valid[ei[:, None], tt])
        sb["a"].copy_(act[ei[:, None], tt])
        b0 = torch.randint(C_CTX, L - B_BLIND - R_RELOCK + 1, (bs, 1), device=dev)
        blind = (arL[None] >= b0) & (arL[None] < b0 + B_BLIND)
        m = (torch.rand(bs, L, device=dev) > p_drop).float()
        m[:, :2] = 1.0
        m[blind] = 0.0
        sb["m"].copy_(m)
        # weight 2.5 on predictions of blind frames (prediction at t targets frame t+1)
        sb["seg"].copy_(1.0 + 1.5 * ((arL[None] >= b0 - 1) & (arL[None] < b0 + B_BLIND - 1)).float())

    def step_fn():
        o, v, va, a = sb["o"], sb["v"], sb["va"], sb["a"]
        pred, _, aux = model.forward_sequence(o[:, :L], v[:, :L] * sb["m"].unsqueeze(-1), a[:, :L], dt)
        w = (v[:, 1:] * va[:, 1:]) * sb["seg"].unsqueeze(-1)
        err = ((pred - o[:, 1:]) ** 2).mean(-1)
        loss = (err * w).sum() / w.sum().clamp_min(1.0) + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
        opt.step()
        return loss.detach(), aux.detach()

    graph_obj = None
    if use_graph:
        sample_batch()
        lr_t.fill_(0.0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                step_fn()
        torch.cuda.current_stream().wait_stream(s)
        graph_obj = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph_obj):
            g_loss, g_aux = step_fn()

    hist, vhist = [], []
    best_v, best_state = float("inf"), None
    t0 = time.time()

    def validate(it):
        nonlocal best_v, best_state
        model.eval()
        v = float(open_loop(model, val, dt, C_CTX, B_BLIND)[0].mean())
        model.train()
        vhist.append((it, v))
        if math.isfinite(v) and v < best_v:
            best_v = v
            best_state = [p.detach().clone() for p in params]

    for it in range(steps):
        cur = lr * min(1.0, (it + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / steps)))
        sample_batch()
        if graph_obj is not None:
            lr_t.fill_(cur)
            graph_obj.replay()
            loss, aux = g_loss, g_aux
        else:
            for g in opt.param_groups:
                g["lr"] = cur
            opt.zero_grad(set_to_none=True)
            loss, aux = step_fn()
        if it % 25 == 0:
            lv = float(loss)
            if not math.isfinite(lv):
                return {"diverged": True, "step": it, "train_s": round(time.time() - t0, 1), "hist": hist}
            hist.append(lv)
            if log_every and it % log_every == 0:
                print(f"  it {it:5d} loss {lv:.4f} aux {float(aux):.4f} ({time.time()-t0:.0f}s)", flush=True)
        if val_every and (it + 1) % val_every == 0:
            validate(it + 1)
    lv = float(loss)
    if not math.isfinite(lv) and best_state is None:
        return {"diverged": True, "step": steps, "train_s": round(time.time() - t0, 1), "hist": hist}
    if val_every and (not vhist or vhist[-1][0] != steps) and math.isfinite(lv):
        validate(steps)
    if best_state is not None:
        with torch.no_grad():
            for p, b in zip(params, best_state):
                p.copy_(b)
    best_it = min(vhist, key=lambda x: x[1])[0] if vhist else steps
    return {"diverged": False, "train_s": round(time.time() - t0, 1), "final_loss": float(np.mean(hist[-8:])),
            "hist": hist, "val_hist": vhist, "best_it": best_it, "best_val": best_v}


# =====================================================================================
# evaluation
# =====================================================================================

def _coarsen(x: Tensor, stride: int, n: int, mode: str) -> Tensor:
    """Take every `stride`-th step (obs) or average actions over each stride window."""
    if stride == 1:
        return x[:, :n]
    if mode == "pick":
        return x[:, : n * stride: stride]
    B, T = x.shape[:2]
    x = x[:, : n * stride]
    return x.reshape(B, n, stride, *x.shape[2:]).mean(2)


@torch.no_grad()
def _run(model, d: dict[str, Tensor], vis_in: Tensor, dt: float, feats: bool = False, chunk: int = 200):
    out_p, out_f = [], []
    n_samp = 4 if getattr(model, "stochastic", False) else 1
    for s in range(0, d["obs"].shape[0], chunk):
        sl = slice(s, s + chunk)
        p, f, _ = model.forward_sequence(d["obs"][sl], vis_in[sl], d["act"][sl], dt, return_feats=feats)
        for _ in range(n_samp - 1):
            p = p + model.forward_sequence(d["obs"][sl], vis_in[sl], d["act"][sl], dt)[0]
        out_p.append(p / n_samp)
        if feats:
            out_f.append(f)
    return torch.cat(out_p), (torch.cat(out_f) if feats else None)


def open_loop(model, d: dict[str, Tensor], dt: float, C: int, H: int, stride: int = 1, feats: bool = False):
    n = C + H
    dd = {"obs": _coarsen(d["obs"], stride, n, "pick"), "act": _coarsen(d["act"], stride, n, "mean")}
    vis = _coarsen(d["vis"], stride, n, "pick")
    valid = _coarsen(d["valid"], stride, n, "pick")
    vin = vis.clone()
    vin[:, C:] = 0.0
    pred, f = _run(model, dd, vin, dt * stride, feats)
    tgt, w = dd["obs"][:, C:n], valid[:, C:n]
    err = ((pred[:, C - 1: n - 1] - tgt) ** 2).mean(-1)                       # (N, H, K)
    per_step = ((err * w).sum((0, 2)) / w.sum((0, 2)).clamp_min(1.0)).cpu().numpy()
    # copy-last-seen reference
    last = dd["obs"][:, 0].clone()
    for t in range(C):
        vt = vis[:, t].unsqueeze(-1) > 0.5
        last = torch.where(vt, dd["obs"][:, t], last)
    cerr = ((last.unsqueeze(1) - tgt) ** 2).mean(-1)
    copy_step = ((cerr * w).sum((0, 2)) / w.sum((0, 2)).clamp_min(1.0)).cpu().numpy()
    return per_step, copy_step, f


def one_step(model, d: dict[str, Tensor], dt: float, drop: float = 0.0, seed: int = 123):
    vin = d["vis"].clone()
    if drop > 0:
        g = torch.Generator(device=vin.device).manual_seed(seed)
        keep = (torch.rand(vin.shape[:2], generator=g, device=vin.device) > drop).float()
        keep[:, :2] = 1.0
        vin = vin * keep.unsqueeze(-1)
    pred, f = _run(model, d, vin, dt, feats=(drop == 0))
    err = ((pred[:, 3:-1] - d["obs"][:, 4:]) ** 2).mean(-1)
    valid = d["valid"][:, 4:]
    out = {"all": float((err * valid).sum() / valid.sum())}
    occ = valid * (d["vis"][:, 4:] < 0.5).float()
    if occ.sum() > 50:
        out["occ"] = float((err * occ).sum() / occ.sum())
    return out, f


def _ridge_r2(Xtr, Ytr, Xte, Yte, gtr, alphas=(1e-2, 1e-1, 1, 10, 100, 1000)):
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-6
    my, sy = Ytr.mean(0), Ytr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mx) / sx, (Xte - mx) / sx
    Ytr_, Yte_ = (Ytr - my) / sy, (Yte - my) / sy

    def fit(X, Y, a):
        return np.linalg.solve(X.T @ X + a * len(X) / 100.0 * np.eye(X.shape[1]), X.T @ Y)

    folds = np.unique(gtr) % 3
    gid = np.unique(gtr)
    best, best_a = -1e9, alphas[0]
    for a in alphas:
        sc = []
        for k in range(3):
            te_g = gid[folds == k]
            m = np.isin(gtr, te_g)
            W = fit(Xtr[~m], Ytr_[~m], a)
            r = Ytr_[m] - Xtr[m] @ W
            sc.append(1 - (r ** 2).mean() / max(Ytr_[m].var(0).mean(), 1e-8))
        if np.mean(sc) > best:
            best, best_a = np.mean(sc), a
    W = fit(Xtr, Ytr_, best_a)
    r = Yte_ - Xte @ W
    r2 = 1 - (r ** 2).mean(0) / np.maximum(Yte_.var(0), 1e-8)
    return float(np.mean(r2))


def probe(feats: Tensor, lat: dict[str, Tensor], t_idx: np.ndarray, max_rows: int = 24000) -> dict[str, float]:
    F_ = feats.float().cpu().numpy()
    N = F_.shape[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    ntr = int(0.6 * N)
    eps_tr, eps_te = perm[:ntr], perm[ntr:]
    out = {}

    def rows(eps):
        e = np.repeat(eps, len(t_idx))
        t = np.tile(t_idx, len(eps))
        if len(e) > max_rows:
            s = rng.choice(len(e), max_rows, replace=False)
            e, t = e[s], t[s]
        return e, t

    etr, ttr = rows(eps_tr)
    ete, tte = rows(eps_te)
    for k, v in lat.items():
        Y = v.numpy()
        out[k] = _ridge_r2(F_[etr, ttr], Y[etr, ttr], F_[ete, tte], Y[ete, tte], etr)
    return out


def twin_score(model, a: dict[str, Tensor], b: dict[str, Tensor], dt: float, C: int = C_CTX, H: int = 32) -> dict[str, float]:
    """R^2 of the predicted counterfactual difference (a - b) against the true one, blind segment."""
    n = C + H
    out = []
    for d in (a, b):
        vin = d["vis"][:, :n].clone()
        vin[:, C:] = 0.0
        p, _ = _run(model, {"obs": d["obs"][:, :n], "act": d["act"][:, :n]}, vin, dt)
        out.append(p[:, C - 1: n - 1])
    true = a["obs"][:, C:n] - b["obs"][:, C:n]
    pred = out[0] - out[1]
    w = (a["valid"][:, C:n] * b["valid"][:, C:n]).unsqueeze(-1)
    res = ((pred - true) ** 2 * w).sum() / w.sum().clamp_min(1.0)
    tot = (true ** 2 * w).sum() / w.sum().clamp_min(1.0)
    return {"twin_r2": float(1 - res / tot.clamp_min(1e-8)), "twin_gap": float(tot)}


def evaluate(model, data: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    model.eval()
    nz = normalizer(data)
    dt = float(data["dt"])
    te = to_device(data["splits"]["test"], nz, dev)
    T = te["obs"].shape[1]
    C = C_CTX
    H = min(64, T - C - 1)
    res: dict[str, Any] = {}
    ps, cs, f_ol = open_loop(model, te, dt, C, H, feats=True)
    hs = [h for h in (8, 16, 32, 64) if h <= H] + ([H] if H not in (8, 16, 32, 64) else [])
    for h in hs:
        res[f"nmse@{h}"] = float(ps[:h].mean())
        res[f"copy@{h}"] = float(cs[:h].mean())
    res["curve"] = ps.tolist()
    res["copy_curve"] = cs.tolist()
    # zero-shot doubled time step: same physical horizon (32 fine steps = 16 coarse steps)
    C2, H2 = C // 2, 16
    if (C2 + H2) * 2 <= T:
        p2, c2, _ = open_loop(model, te, dt, C2, H2, stride=2)
        res["dt2x@32"] = float(p2.mean())
        res["dt2x_copy@32"] = float(c2.mean())
    os_, f_filt = one_step(model, te, dt)
    res["onestep"] = os_["all"]
    if "occ" in os_:
        res["occluded"] = os_["occ"]
    res["drop50"] = one_step(model, te, dt, drop=0.5)[0]["all"]
    if "ood" in data["splits"]:
        od = to_device(data["splits"]["ood"], nz, dev)
        po, co, _ = open_loop(model, od, dt, C, min(32, H))
        res["ood@32"] = float(po.mean())
        res["ood_copy@32"] = float(co.mean())
    if "twin_a" in data["splits"]:
        res.update(twin_score(model, to_device(data["splits"]["twin_a"], nz, dev), to_device(data["splits"]["twin_b"], nz, dev), dt))
    if "switch" in data["splits"]:
        Cs = SWITCH_T + 12
        swd, nsd = (to_device(data["splits"][k], nz, dev) for k in ("switch", "noswitch"))
        # long-running state: filter from t=0 through the switch, then 16 blind steps
        sw = open_loop(model, swd, dt, Cs, 16)
        ns = open_loop(model, nsd, dt, Cs, 16)
        res["switch_long@16"], res["switch_copy@16"] = float(sw[0].mean()), float(sw[1].mean())
        res["noswitch_long@16"] = float(ns[0].mean())
        # fresh 16-step window (4 pre-switch + 12 post-switch observations), as in training
        cut = lambda d_: {k: (v[:, Cs - C_CTX:] if k != "lat" else v) for k, v in d_.items()}  # noqa: E731
        res["switch@16"] = float(open_loop(model, cut(swd), dt, C_CTX, 16)[0].mean())
        res["noswitch@16"] = float(open_loop(model, cut(nsd), dt, C_CTX, 16)[0].mean())
        # one-step error trace around the switch (filtering with all observations)
        pred, _ = _run(model, to_device(data["splits"]["switch"], nz, dev), data["splits"]["switch"]["vis"].to(dev), dt)
        d_ = to_device(data["splits"]["switch"], nz, dev)
        e = ((pred[:, :-1] - d_["obs"][:, 1:]) ** 2).mean((-1, -2)).mean(0).cpu().numpy()
        res["switch_trace"] = e[SWITCH_T - 8: SWITCH_T + 24].tolist()
    # probes: while filtering (all observations) and while blind (after C context steps)
    res["probe_filt"] = probe(f_filt, te["lat"], np.arange(12, T - 1, 2))
    lat_b = {k: v[:, : C + H] for k, v in te["lat"].items()}
    res["probe_blind"] = probe(f_ol, lat_b, np.arange(C, C + min(32, H)))
    return res


# =====================================================================================
# linear-from-context reference predictor (ridge on the raw context window + actions)
# =====================================================================================

def _lin_feats(d: dict[str, Tensor], t0: int, C: int, H: int) -> np.ndarray:
    o = (d["obs"][:, t0:t0 + C] * d["vis"][:, t0:t0 + C, :, None]).flatten(1)
    v = d["vis"][:, t0:t0 + C].flatten(1)
    a = d["act"][:, t0:t0 + C + H].flatten(1)
    return torch.cat([o, v, a, torch.ones_like(v[:, :1])], 1).double().cpu().numpy()


class LinearContext:
    """Ridge map from (C observed frames, C+H actions) to the next H frames. Alpha picked on validation."""

    def __init__(self, data: dict[str, Any], C: int, H: int, dev: torch.device):
        nz = normalizer(data)
        tr = to_device(data["splits"]["train"], nz, dev)
        N, T = tr["obs"].shape[:2]
        n_val = max(64, N // 10)
        self.C, self.H = C, H
        offs = list(range(0, T - C - H + 1, max(1, (T - C - H) // 4)))[:5]
        X, Y, Wt = [], [], []
        for t0 in offs:
            X.append(_lin_feats(tr, t0, C, H))
            Y.append(tr["obs"][:, t0 + C:t0 + C + H].flatten(1).double().cpu().numpy())
        X, Y = np.stack(X, 1), np.stack(Y, 1)                     # (N, n_off, F)
        Xtr, Ytr = X[: N - n_val].reshape(-1, X.shape[-1]), Y[: N - n_val].reshape(-1, Y.shape[-1])
        Xv, Yv = X[N - n_val:, 0], Y[N - n_val:, 0]
        G, R = Xtr.T @ Xtr, Xtr.T @ Ytr
        best = (float("inf"), None)
        for a in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            Wm = np.linalg.solve(G + a * len(Xtr) / 100 * np.eye(len(G)), R)
            e = ((Xv @ Wm - Yv) ** 2).mean()
            if e < best[0]:
                best = (e, Wm)
        self.W = best[1]

    def predict(self, d: dict[str, Tensor], t0: int = 0) -> Tensor:
        P = _lin_feats(d, t0, self.C, self.H) @ self.W
        return torch.from_numpy(P).float().to(d["obs"].device).reshape(d["obs"].shape[0], self.H, *d["obs"].shape[2:])


def _masked(pred: Tensor, tgt: Tensor, w: Tensor) -> np.ndarray:
    err = ((pred - tgt) ** 2).mean(-1)
    return ((err * w).sum((0, 2)) / w.sum((0, 2)).clamp_min(1.0)).cpu().numpy()


def evaluate_linear(data: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    nz = normalizer(data)
    te = to_device(data["splits"]["test"], nz, dev)
    T = te["obs"].shape[1]
    C, H = C_CTX, min(64, T - C_CTX - 1)
    lm = LinearContext(data, C, H, dev)
    ps = _masked(lm.predict(te), te["obs"][:, C:C + H], te["valid"][:, C:C + H])
    res: dict[str, Any] = {"curve": ps.tolist()}
    for h in [h for h in (8, 16, 32, 64) if h <= H] + ([H] if H not in (8, 16, 32, 64) else []):
        res[f"nmse@{h}"] = float(ps[:h].mean())
    if "ood" in data["splits"]:
        od = to_device(data["splits"]["ood"], nz, dev)
        res["ood@32"] = float(_masked(lm.predict(od), od["obs"][:, C:C + H], od["valid"][:, C:C + H])[:32].mean())
    if "twin_a" in data["splits"]:
        a, b = (to_device(data["splits"][k], nz, dev) for k in ("twin_a", "twin_b"))
        h = min(32, H)
        true = a["obs"][:, C:C + h] - b["obs"][:, C:C + h]
        pred = lm.predict(a)[:, :h] - lm.predict(b)[:, :h]
        w = (a["valid"][:, C:C + h] * b["valid"][:, C:C + h]).unsqueeze(-1)
        tot = (true ** 2 * w).sum() / w.sum()
        res["twin_r2"] = float(1 - ((pred - true) ** 2 * w).sum() / w.sum() / tot)
        res["twin_gap"] = float(tot)
    if "switch" in data["splits"]:
        Cs = SWITCH_T + 12
        ls = LinearContext(data, Cs, 16, dev)
        lf = LinearContext(data, C, 16, dev)
        for k in ("switch", "noswitch"):
            d = to_device(data["splits"][k], nz, dev)
            res[f"{k}_long@16"] = float(_masked(ls.predict(d), d["obs"][:, Cs:Cs + 16], d["valid"][:, Cs:Cs + 16]).mean())
            res[f"{k}@16"] = float(_masked(lf.predict(d, t0=Cs - C), d["obs"][:, Cs:Cs + 16], d["valid"][:, Cs:Cs + 16]).mean())
    return res
