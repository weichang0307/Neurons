"""Check the golden integer backward pass against float autograd on the same weights and batch.

Builds the trainer from a trained checkpoint, records two random-action walker episodes as replay data, samples
8 windows, runs one golden TRAIN step (capturing the gradient buffers before AdamW) and the float version of the
same loss (exact tanh/sigmoid, no quantization). Prints cosine similarity and norm ratio per tensor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neurons.hw import golden as G  # noqa: E402
from neurons.hw.golden_train import GoldenTrainer, WM_GROUP, V_GROUP  # noqa: E402
from neurons.wm.control import run_episode  # noqa: E402


def record(seed):
    rng = np.random.default_rng(seed)
    rec = {"o": [], "a": [], "a_": np.zeros(6)}

    def c(kind, x):
        if kind == "observe":
            rec["o"].append(np.asarray(x, np.float64))
        elif kind == "act":
            rec["a_"] = np.clip(0.8 * rec["a_"] + 0.6 * rng.standard_normal(6), -1, 1)
            a = np.floor(rec["a_"] * 2 ** 14 + 0.5) / 2 ** 14
            rec["a"].append(a)
            return a
    r = run_episode("walker", c, seed=seed, steps=250, nominal=True, task="stand")
    return np.stack(rec["o"]), np.stack(rec["a"]), np.asarray(r["rewards"])


def main():
    dev = torch.device("cuda")
    ck = torch.load(ROOT / "outputs/wm_chip_v2/ckpt/scratch_rl_walker_stand_gap12_s16_full_seed0.pt", map_location=dev)
    P = {k: G.QTensor.from_float(v).to(dev) for k, v in G.float_params(ck).items()}
    tr = GoldenTrainer(P, ck["nz"]["mu"], ck["nz"]["sd"], dev, r_max=2.0)
    tr.z_mu = torch.floor(ck["zstat"]["mu"].double() * 4096 + 0.5).long().to(dev)
    tr.z_sd = torch.floor(ck["zstat"]["sd"].double() * 4096 + 0.5).long().to(dev)
    eps = [record(s) for s in (1, 2)]
    g = np.random.default_rng(0)
    n, L1 = 8, 49
    O, A, R = [], [], []
    for _ in range(n):
        e = eps[g.integers(2)]
        t0 = g.integers(0, 250 - L1 + 1)
        O.append(e[0][t0:t0 + L1]), A.append(e[1][t0:t0 + L1]), R.append(e[2][t0:t0 + L1])
    O, A, R = (torch.tensor(np.stack(x)) for x in (O, A, R))
    b0 = 12
    aq = torch.floor(A * 2 ** 14 + 0.5).long()
    rq = torch.floor(R * 2 ** 16 + 0.5).long()

    # ---- float reference with the same (dequantized) weights
    Pf = {k: v.float().float().requires_grad_(True) for k, v in tr.P.items()}
    mu, isd = tr.obs_mu.float().float(), tr.obs_isd.float().float()
    on = ((O.to(dev).float() - mu) * isd)                                     # (n, L1, 15)
    lin = lambda k, x: F.linear(x, Pf[k + ".w"], Pf[k + ".b"])  # noqa: E731
    x = torch.zeros(n, 128, device=dev)
    L = L1 - 1
    vis = [not (b0 <= t < b0 + 24) for t in range(L)]
    wts = torch.tensor([2.5 if (b0 - 1 <= t < b0 + 23) else 1.0 for t in range(L)], device=dev)
    preds, rh, aux, Z = [], [], 0.0, []
    dec = lambda x: lin("dec1", F.relu(lin("dec0", x)))  # noqa: E731
    for t in range(L):
        if vis[t]:
            err = on[:, t] - dec(x)
            h = F.relu(lin("upd0", torch.cat([x, on[:, t], err, torch.ones(n, 1, device=dev)], -1)))
            x = x + lin("upd2", F.relu(lin("upd1", h)))
        aux = aux + 0.03 * F.mse_loss(x, F.layer_norm(x, (128,)).detach())
        Z.append(x.detach())
        u = F.relu(lin("act", A[:, t].to(dev).float()))
        gi, gh = lin("gi", u), lin("gh", x)
        ir, iz, in_ = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r_, z_ = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        nn_ = torch.tanh(in_ + r_ * hn)
        x = (1 - z_) * nn_ + z_ * x
        preds.append(dec(x))
        rh.append(lin("rew1", F.relu(lin("rew0", x))).squeeze(-1))
    pred = torch.stack(preds, 1)
    l_obs = (((pred - on[:, 1:]) ** 2).mean(-1) * wts).sum() / (wts.sum() * n)
    l_rew = ((torch.stack(rh, 1) - R[:, :L].to(dev).float()) ** 2).mean()
    (l_obs + aux / L + l_rew).backward()

    # ---- golden: capture gradient buffers just before the optimizer
    cap = {}
    orig = tr._prep

    def grab(grp, names):
        for nm in names:
            for s in ("w", "b"):
                gb = tr.grads[f"{nm}.{s}"]
                cap[f"{nm}.{s}"] = (gb.m.double() * torch.exp2(gb.e.double())).view(-1)
        orig(grp, names)
    tr._prep = grab
    log = tr.update(O, aq, rq, b0)
    print(f"losses  golden: obs {log['obs']:.4f} rew {log['rew']:.5f} aux {log['aux']:.4f}   "
          f"float: obs {float(l_obs):.4f} rew {float(l_rew):.5f} aux {float(aux / L):.4f}")
    print(f"{'tensor':10s} {'cos':>7s} {'|g|/|gf|':>9s}")
    for nm in WM_GROUP:
        for s in ("w", "b"):
            k = f"{nm}.{s}"
            gf, gg = Pf[k].grad.double().view(-1), cap[k]
            cos = float(F.cosine_similarity(gf, gg, 0))
            print(f"{k:10s} {cos:7.4f} {float(gg.norm() / gf.norm().clamp_min(1e-30)):9.3f}")
    print("accumulator saturations:", G.STATS["acc_sat"])


def _spec_flags(argv):
    """--arx (streams 3,4 use the ARX hash) and --gblock B (gradient-buffer exponent per B-element block)."""
    from neurons.hw import golden as G
    if "--arx" in argv:
        G.CFG["arx_streams"] = (3, 4)
        argv.remove("--arx")
    if "--gblock" in argv:
        i = argv.index("--gblock")
        G.CFG["gbuf_block"] = int(argv[i + 1])
        del argv[i:i + 2]


if __name__ == "__main__":
    _spec_flags(sys.argv)
    main()
