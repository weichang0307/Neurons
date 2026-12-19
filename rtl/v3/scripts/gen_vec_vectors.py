#!/usr/bin/env python3
"""Test vectors for wm3_vec (rtl/v3/src/vec/wm3_vec.v), the vector unit (hardware report H5, H7, G20).

The four commands run on the lane-memory model of neurons/hw/v3_steps.py (the slot map of the step table). Every
vector-unit pass of a sample of the dynamic passes is captured: its step-table fields, the lane mask, the
registers it reads (top, emin, T_u, T_n, RNG_CTR, the SF16 register), the exponent-file entries of its sources,
and every lane-memory word of its operands before the pass; then the same words, the exponent-file writes and the
registers after the pass. The testbench preloads the words, runs the pass and compares.

Writes build/vec/vec_hdr.hex, vec_hdr2.hex (one line per pass), vec_win.hex, vec_wout.hex (address + 8 lane
words) and vec_meta.hex (counts).
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neurons.hw.golden_v3_jobs as J  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "build" / "vec"
USES_B = {"ADD", "SUB", "MUL", "MASK", "ADDF", "MULN16", "CODE"}
NO_D = {"MAX", "MAXU"}
HAS_D2 = {"SIGMOID", "TANH", "ENC"}
SAMPLE = {"INFER": (99, 0), "REFRESH": (2, 3), "TRAIN_A": (2, 11), "TRAIN_B": (2, 53)}


def u(v, w):
    return int(v) & ((1 << w) - 1)


def pack(fields):
    """[(value, width)] -> int, first field in the low bits."""
    x, sh = 0, 0
    for v, w in fields:
        x |= u(v, w) << sh
        sh += w
    return x


def words(addr, n):
    if addr < S.N_VEC:
        return list(range(addr >> 2, ((addr + n - 1) >> 2) + 1))
    return [512 + addr - S.N_VEC + i for i in range(n)]


class Capture(S.PhysMixin):
    LOG = None

    def _word(self, w):
        if w < 512:
            v = self.mem["V"][:, 4 * w:4 * w + 4]
            return [sum(u(v[l, i], 16) << (16 * i) for i in range(4)) for l in range(8)]
        s = w - 512
        return [u(self.mem["S"][l, s], 40) | (u(self.stg_e[l, s], 16) << 40) for l in range(8)]

    def _regs(self):
        top = getattr(self, "top", torch.zeros(8, 1, dtype=torch.int64))
        emin = getattr(self, "emin", torch.zeros(8, 1, dtype=torch.int64))
        return ([int(x) for x in top.reshape(-1)], [int(x) for x in emin.reshape(-1)],
                int(getattr(self, "Tn", 0)), int(self.rng.ctr) if self.rng is not None else 0)

    def step(self, j, env):
        if isinstance(j, J.NormAcc):
            return self.normacc(j, env)
        if not isinstance(j, J.VPass):
            return super().step(j, env)
        cnt = self.seen.setdefault(id(j), [0])
        cnt[0] += 1
        first, every = SAMPLE[self.CMD]
        take = cnt[0] <= first or (every and cnt[0] % every == 3)
        if not take:
            return super().step(j, env)
        f = S.JOBROW[id(j)]
        op = j.op
        n = f["len"]
        nd = j.k if op == "NEG" else (1 if op == "CONST" else n)
        if self.CMD == "TRAIN_B" and f.get("ulen"):
            n = nd = self.unit_len()
        rng_ = []
        if op != "CONST":
            rng_ += words(f["a"], n)
        if op in USES_B:
            rng_ += words(f["b"], 1 if f.get("bsc") else n)
        dw = [] if op in NO_D else words(f["d"], nd)
        d2w = words(f["d2"], nd) if "d2" in f else []
        inw = sorted(set(rng_ + dw + d2w))
        en = self.enabled(j)
        reg = self.regs.get(j.reg, (0, 0)) if j.reg else (0, 0)
        top, emin, tn, ctr = self._regs()
        efa = [int(x) for x in self.efile[:, f["ea"]]] if f.get("ea", 15) != 15 and op != "CONST" else [0] * 8
        efb = [int(x) for x in self.efile[:, f["eb"]]] if op in USES_B and f.get("eb", 15) != 15 else [0] * 8
        before = [(w, self._word(w)) for w in inw]
        super().step(j, env)
        top2, emin2, tn2, ctr2 = self._regs()
        efd = [int(x) for x in self.efile[:, f["ed"]]] if op not in NO_D and f.get("ed", 15) != 15 else [0] * 8
        efd2 = [int(x) for x in self.efile[:, f["ed2"]]] if "d2" in f and f.get("ed2", 15) != 15 else [0] * 8
        after = [(w, self._word(w)) for w in sorted(set(dw + d2w))]
        lane_en = sum(1 << l for l in range(8) if en[l])
        h1 = pack([(S.OPS.index(op), 8), (n, 9), (f.get("a", 0), 12), (f.get("b", 0), 12), (f.get("d", 0), 12),
                   (f.get("d2", 0), 12), (f.get("ea", 0), 4), (f.get("eb", 0), 4), (f.get("ed", 0), 4),
                   (f.get("ed2", 0), 4), (j.bits, 6), (int(j.sto), 1), (int(j.acc), 1), (j.k, 16), (j.ke, 8),
                   (reg[0], 16), (reg[1], 16), (lane_en, 8), (int(getattr(self, "Tu", 0)), 16), (tn, 16),
                   (ctr, 32)] + [(x, 24) for x in top] + [(x, 24) for x in emin] + [(x, 16) for x in efa]
                  + [(x, 16) for x in efb])
        h1 |= f.get("bsc", 0) << 1000                      # b is a scalar per lane
        h1 |= f.get("d2v", 0) << 1001                      # the second destination is present
        self.LOG.append((h1, (efd, efd2, top2, emin2, tn2, ctr2, 0), before, after))

    def normacc(self, j, env):
        """NormAcc (H6.1) runs on the vector unit as SQSUM: the unit's sum of squares, exponent 2e."""
        cnt = self.seen.setdefault(id(j), [0])
        cnt[0] += 1
        if not (cnt[0] <= 2 or cnt[0] % 23 == 3):
            return super().step(j, env)
        f = S.JOBROW[id(j)]
        n = self.unit_len()
        en = self.enabled(j)
        top, emin, tn, ctr = self._regs()
        efa = [int(x) for x in self.efile[:, f["ea"]]]
        before = [(w, self._word(w)) for w in words(f["a"], n)]
        super().step(j, env)
        sq, e2 = self.sums[-1], self.sexp[-1]
        lane_en = sum(1 << l for l in range(8) if en[l])
        h1 = pack([(S.OPS.index("SQSUM"), 8), (n, 9), (f["a"], 12), (0, 12), (0, 12), (0, 12), (f["ea"], 4),
                   (0, 4), (0, 4), (0, 4), (0, 6), (0, 1), (0, 1), (0, 16), (0, 8), (0, 16), (0, 16), (lane_en, 8),
                   (int(getattr(self, "Tu", 0)), 16), (tn, 16), (ctr, 32)] + [(x, 24) for x in top]
                  + [(x, 24) for x in emin] + [(x, 16) for x in efa] + [(0, 16)] * 8)
        self.LOG.append((h1, ([e2] * 8, [0] * 8, top, emin, tn, ctr, sq), before, []))

    def unit_len(self):
        return 32 if g_is_tile(self) else 2


def g_is_tile(core):
    return S.g.LAYOUT.is_tile[core.cur_unit]


class UnitTrack:
    """Remembers the TRAIN_B unit index (the unit length of ulen passes)."""

    def step(self, j, env):
        if "u" in env:
            self.cur_unit = env["u"]
        super().step(j, env)


def capture(cmd):
    S.build_table()
    cls = type("Cap" + cmd, (UnitTrack, Capture), {"SLOTS": S.allocate(cmd)[:3], "CMD": cmd, "LOG": []})
    orig = cls.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.seen = {}
    cls.__init__ = init
    S.run_command(cmd, cls)
    return cls.LOG


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    H1, H2, WI, WO = [], [], [], []
    stats = {}
    for cmd in S.ORDER:
        log = capture(cmd)
        stats[cmd] = len(log)
        for h1, (efd, efd2, top2, emin2, tn2, ctr2, sq), before, after in log:
            H1.append(h1)
            H2.append(pack([(x, 16) for x in efd] + [(x, 16) for x in efd2] + [(x, 24) for x in top2]
                           + [(x, 24) for x in emin2] + [(tn2, 16), (ctr2, 32), (len(WI), 24), (len(before), 16),
                                                         (len(WO), 24), (len(after), 16), (sq, 48)]))
            WI += [pack([(w, 10)] + [(x, 64) for x in ws]) for w, ws in before]
            WO += [pack([(w, 10)] + [(x, 64) for x in ws]) for w, ws in after]
    for name, rows, width in (("vec_hdr", H1, 1024), ("vec_hdr2", H2, 1024), ("vec_win", WI, 528),
                              ("vec_wout", WO, 528)):
        (OUT / f"{name}.hex").write_text("".join(f"{r:0{width // 4}x}\n" for r in rows))
    (OUT / "vec_meta.hex").write_text(f"{len(H1):08x}\n{len(WI):08x}\n{len(WO):08x}\n")
    print(f"vec vectors: {len(H1)} passes {stats}, {len(WI)} input words, {len(WO)} expected words")


if __name__ == "__main__":
    main()
