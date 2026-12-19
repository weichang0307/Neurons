#!/usr/bin/env python3
"""Test vectors for wm3_scalar (rtl/v3/src/scalar/wm3_scalar.v), the scalar unit (hardware report H6).

A command stream, one 512-bit line per command (cmd 5 / 6 = check an E_g / E_T register):
  TRAIN_A (golden job list): every EgMax with its per-lane exponents and lane mask, then the final E_g table;
  TRAIN_B (golden job list): every unit's sum of squares (NPUT), the clip (CLIP, expected GNORM and c), every
          stored unit exponent (ETMAX), then the final E_T table;
  synthetic clip cases against golden_v3.clip_from_sums (sizes, exponent spreads, zeros, c = 1, CLIP = 0).
Line fields (low bit first): cmd 3, tensor 5, unit 10, s 40, e 16, lane_en 8, b_v 1, clip_m 16, clip_e 16,
expected gnorm_m 16, gnorm_e 16, c_m 16, c_e 16, ea 8 x 16, eb 8 x 16.
Writes build/scalar/scalar_cmd.hex and scalar_meta.hex.
"""
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.golden_v3_jobs as J  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "build" / "scalar"
CLR, EGMAX, ETMAX, NPUT, CLIP, CHKEG, CHKET = range(7)
TID = {n: i for i, (n, _) in enumerate(g.TENSORS)}


def u(v, w):
    return int(v) & ((1 << w) - 1)


def line(cmd, tensor=0, unit=0, s=0, e=0, lane_en=0, b_v=0, clip=(0, 0), exp=(0, 0, 0, 0), ea=(0,) * 8,
         eb=(0,) * 8):
    f = [(cmd, 3), (tensor, 5), (unit, 10), (s, 40), (e, 16), (lane_en, 8), (b_v, 1), (clip[0], 16), (clip[1], 16)]
    f += [(x, 16) for x in exp] + [(x, 16) for x in ea] + [(x, 16) for x in eb]
    x, sh = 0, 0
    for v, w in f:
        x |= u(v, w) << sh
        sh += w
    return x


class CapA:
    LOG = []

    def step(self, j, env):
        if isinstance(j, J.EgMax):
            en = self.enabled(j)
            ed = [int(v) for v in self.get(j.d)[1].reshape(-1)]
            ex = [0] * 8 if j.x is None else [int(v) for v in self.get(j.x)[1].reshape(-1)]
            self.LOG.append(line(EGMAX, TID[j.tensor], lane_en=sum(1 << l for l in range(8) if en[l]),
                                 b_v=int(j.x is not None), ea=ed, eb=ex))
        return super().step(j, env)


class CapB:
    LOG = []

    def step(self, j, env):
        if isinstance(j, J.UnitIO) and j.store:
            name, _, _ = self.unit(env)
            self.LOG.append(("et", TID[name], int(self.get("Wn")[1][0, 0])))
        if isinstance(j, J.Clip):
            self.LOG.append(("clip", dict(self.regs)["CLIP"]))
        super().step(j, env)
        if isinstance(j, J.NormAcc):
            self.LOG.append(("sum", self.sums[-1], self.sexp[-1]))
        if isinstance(j, J.Clip):
            self.LOG.append(("res", self.gnorm, self.regs["C"]))


def clip_case(S_, E_, clip):
    gn, c, _ = g.clip_from_sums(torch.tensor(S_, dtype=torch.int64), torch.tensor(E_, dtype=torch.int64), clip)
    rows = [line(NPUT, unit=i, s=s, e=e) for i, (s, e) in enumerate(zip(S_, E_))]
    rows.append(line(CLIP, unit=len(S_), clip=clip, exp=(gn[0], gn[1], c[0], c[1])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [line(CLR)]
    # TRAIN_A: E_g
    CapA.LOG = []
    core, _ = S.run_command("TRAIN_A", CapA)
    rows += CapA.LOG
    rows += [line(CHKEG, TID[n], e=core.eg.get(n, 0)) for n, _ in g.TENSORS]
    n_eg = len(CapA.LOG)
    # TRAIN_B: unit sums, clip, E_T
    rows.append(line(CLR))
    CapB.LOG = []
    core, _ = S.run_command("TRAIN_B", CapB)
    sums = [x for x in CapB.LOG if x[0] == "sum"]
    clip = next(x[1] for x in CapB.LOG if x[0] == "clip")
    res = next(x for x in CapB.LOG if x[0] == "res")
    rows += [line(NPUT, unit=i, s=s, e=e) for i, (_, s, e) in enumerate(sums)]
    rows.append(line(CLIP, unit=len(sums), clip=clip, exp=(res[1][0], res[1][1], res[2][0], res[2][1])))
    rows += [line(ETMAX, t, e=e) for _, t, e in (x for x in CapB.LOG if x[0] == "et")]
    rows += [line(CHKET, TID[n], e=core.et[n]) for n, _ in g.TENSORS]
    real = (len(sums), clip, res)
    # synthetic clip cases
    rnd = random.Random(7)
    ncase = 0
    for case in range(40):
        n = rnd.choice([1, 2, 7, 8, 9, 64, 300, 802])
        base = rnd.randint(-120, 40)
        spread = rnd.choice([0, 2, 10, 60, 200])
        S_, E_ = [], []
        for _ in range(n):
            if rnd.random() < 0.1:
                S_.append(0)
            else:
                S_.append(rnd.randint(1, (1 << rnd.randint(1, 38)) - 1) if case % 3 else rnd.randint(1 << 28, 1 << 38))
            E_.append(2 * (base + rnd.randint(-spread, spread) // 2))
        if case == 5:
            S_ = [0] * n                                   # no gradient at all
        cm = rnd.choice([0, 1, 16384, 32767, rnd.randint(1, 32767)]) if case % 4 == 0 else rnd.randint(8192, 32767)
        ce = rnd.randint(-40, 40)
        rows += clip_case(S_, E_, (cm, ce))
        ncase += 1
    (OUT / "scalar_cmd.hex").write_text("".join(f"{r:0128x}\n" for r in rows))
    (OUT / "scalar_meta.hex").write_text(f"{len(rows):08x}\n")
    print(f"scalar vectors: {len(rows)} commands; TRAIN_A {n_eg} EGMAX; TRAIN_B {real[0]} units, CLIP {real[1]} -> "
          f"GNORM {real[2][1]}, c {real[2][2]}; {ncase} synthetic clip cases")


if __name__ == "__main__":
    main()
