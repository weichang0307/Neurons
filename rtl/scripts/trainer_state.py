"""Golden trainer rebuilt from a vector snapshot (<stem>_state_pre.npz), and state comparison helpers."""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
from neurons.hw import golden_train as GT  # noqa: E402

VDIR = ROOT / "outputs/wm_chip_v2/vectors_arx_gb16"
I64 = lambda a: torch.from_numpy(np.asarray(a)).to(torch.int64)  # noqa: E731


def load_trainer(stem: str) -> GT.GoldenTrainer:
    st = np.load(VDIR / f"{stem}_state_pre.npz")
    P = {}
    for k in st.files:
        if k.startswith("W.") and k.endswith(".m"):
            nm = k[2:-2]
            P[nm] = G.QTensor(I64(st[k]), int(st[f"W.{nm}.e"]))
    base = {k: v for k, v in P.items() if not k.startswith("vt")}
    tr = GT.GoldenTrainer(base, torch.zeros(15), torch.ones(15), "cpu")
    tr.use_graph = False
    for k, v in P.items():                                            # incl. the V target copy
        tr.P[k] = G.QTensor(v.m.clone(), torch.tensor(int(v.e)))
    tr.obs_mu = G.QTensor(I64(st["reg.obs_mu.m"]), int(st["reg.obs_mu.e"]))
    tr.obs_isd = G.QTensor(I64(st["reg.obs_isd.m"]), int(st["reg.obs_isd.e"]))
    tr.z_mu, tr.z_sd = I64(st["reg.z_mu"]).clone(), I64(st["reg.z_sd"]).clone()
    tr.n_upd = int(st["reg.n_upd"])
    for g in ("wm", "v"):
        tr.p1[g], tr.p2[g] = int(st[f"reg.beta1_pow.{g}"]), int(st[f"reg.beta2_pow.{g}"])
    for k, s in tr.adam.items():
        s.m = G.QTensor(I64(st[f"adam.{k}.m"]).clone(), torch.tensor(int(st[f"adam.{k}.m_e"])))
        s.c, s.T = I64(st[f"adam.{k}.c"]).clone(), torch.tensor(int(st[f"adam.{k}.T"]))
        s.fresh = tr.n_upd == 0
    for k, gb in tr.grads.items():
        gb.mp.copy_(I64(st[f"grad.{k}.m"])), gb.eb.copy_(I64(st[f"grad.{k}.e_block"]))
    tr.rng_b.ctr.fill_(int(st["rng.backward.ctr"]))
    tr.rng_o.ctr.fill_(int(st["rng.optimizer.ctr"]))
    return tr


def inputs(stem: str):
    z = np.load(VDIR / f"{stem}_inputs.npz")
    return torch.from_numpy(z["obs"]), I64(z["act_q14"]), I64(z["rew_q16"])


def compare(tr: GT.GoldenTrainer, stem: str) -> list[str]:
    """Names of state entries that differ from <stem>_state_post.npz."""
    st = np.load(VDIR / f"{stem}_state_post.npz")
    bad = []
    chk = lambda name, a: bad.append(name) if not np.array_equal(np.asarray(a), st[name]) else None  # noqa: E731
    for k, v in tr.P.items():
        chk(f"W.{k}.m", v.m.numpy()), chk(f"W.{k}.e", int(v.e))
    for k, s in tr.adam.items():
        chk(f"adam.{k}.m", s.m.m.numpy()), chk(f"adam.{k}.m_e", int(s.m.e)), chk(f"adam.{k}.c", s.c.numpy())
        chk(f"adam.{k}.T", int(s.T))
    chk("reg.z_mu", tr.z_mu.numpy()), chk("reg.z_sd", tr.z_sd.numpy()), chk("reg.n_upd", tr.n_upd)
    for g in ("wm", "v"):
        chk(f"reg.beta1_pow.{g}", tr.p1[g]), chk(f"reg.beta2_pow.{g}", tr.p2[g])
    chk("rng.backward.ctr", int(tr.rng_b.ctr)), chk("rng.optimizer.ctr", int(tr.rng_o.ctr))
    return bad


if __name__ == "__main__":
    import time
    for stem, b0 in (("10_TRAIN_fresh", 8), ("11_TRAIN", 13)):
        t = time.time()
        tr = load_trainer(stem)
        tr.update(*inputs(stem), b0)
        print(stem, "differs:", compare(tr, stem) or "none", f"({time.time() - t:.0f} s)")
