#!/usr/bin/env python3
"""Test vectors for the step sequencer (rtl/v3/src/ctrl/wm3_seq.v), hardware report H9.

Runs each command's job list on the golden interpreter with the lane-memory model of v3_steps (PhysMixin, whose
exponent file is the hardware's: one entry per slot exponent, masked lanes keep their old value) and records,
per job in execution order:
  pc        the step-table entry the sequencer must start
  var       the loop variable (t, i or u; 0 outside loops)
  lane_en   the lanes the job may write (lanes on, the entry's condition and the flags)
  reads     the exponent-file values the job reads through its operands a, b, d, d2 (8 lanes x 16 bit), with a
            don't-care mask for lanes that still hold the model's stale start value (never written)
  writes    the exponents the job writes into operand slots a, b, d, d2 (before the lane mask)
  hdr       the header words the job loads (INFER hdr, TRAIN_IN v / w / r), from which the flags come
One 2048-bit line per job: build/seq/seq_<cmd>.hex; build/seq/seq_meta.hex holds the job counts.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.golden_v3_jobs as J  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "build" / "seq"
STALE = 0x5A5A
OPS = ("a", "b", "d", "d2")
HDR_FIELDS = {"hdr", "v", "w", "r"}


def capture(cmd, pcs):
    phys = S.phys_mixin(cmd)
    log = []

    class Cap(phys):
        def step(self, j, env):
            self.rec = None
            if not isinstance(j, J.Loop):
                f = S.JOBROW[id(j)]
                en = self.enabled(j)
                var = env.get("t", env.get("i", env.get("u", 0)))
                hdr = []
                if isinstance(j, J.Load) and j.field_ in HDR_FIELDS:
                    if cmd == "INFER":
                        hdr = [int(self.img[5])]
                    else:
                        hdr = [int(self.img[S.BASES["TIN"] + b * 175 + var * 7]) for b in range(8)]
                self.rec = dict(pc=pcs[id(f)], var=var, en=sum(1 << b for b in range(8) if en[b]), f=f, reads={},
                                writes={}, hdr=hdr, ex=en)
            super().step(j, env)
            if self.rec is not None:
                log.append(self.rec)

        def _op(self, eidx):
            f = self.rec["f"]
            for o in ("d", "d2", "a", "b"):              # operands present in the entry
                if ("e" + o) in f and f["e" + o] == eidx:
                    return o
            raise AssertionError((cmd, self.rec["pc"], eidx, f))

        def get(self, ref):
            m, e = super().get(ref)
            name = ref if isinstance(ref, str) else ref[0]
            s = self._slot("r", name)
            if s.eidx >= 0 and self.rec is not None:
                o = self._op(s.eidx)
                assert o not in self.rec["writes"], ("read after write", cmd, self.rec["pc"])
                self.rec["reads"][o] = e[:, 0].clone()
            return m, e

        def put(self, ref, m, e, en):
            name = ref if isinstance(ref, str) else ref[0]
            s = self._slot("w", name)
            if s.eidx >= 0 and self.rec is not None:
                assert torch.equal(en, self.rec["ex"]), (cmd, self.rec["pc"])
                o = self._op(s.eidx)
                self.rec["writes"][o] = e[:, 0].clone()
            super().put(ref, m, e, en)

    S.run_command(cmd, Cap)
    return log


def u16(v):
    return int(v) & 0xFFFF


def line(r):
    x, sh = 0, 0

    def put(v, w):
        nonlocal x, sh
        x |= (int(v) & ((1 << w) - 1)) << sh
        sh += w
    put(r["pc"], 9)
    put(r["var"], 10)
    put(r["en"], 8)
    put(len(r["hdr"]), 4)
    put(sum(1 << i for i, o in enumerate(OPS) if o in r["reads"]), 4)
    put(sum(1 << i for i, o in enumerate(OPS) if o in r["writes"]), 4)
    for o in OPS:                                    # don't-care lanes of each read
        v = r["reads"].get(o)
        put(0 if v is None else sum(1 << b for b in range(8) if int(v[b]) == STALE), 8)
    sh = 64
    for o in OPS:
        v = r["reads"].get(o, torch.zeros(8))
        for b in range(8):
            put(u16(v[b]), 16)
    for o in OPS:
        v = r["writes"].get(o, torch.zeros(8))
        for b in range(8):
            put(u16(v[b]), 16)
    for b in range(8):
        put(r["hdr"][b] if b < len(r["hdr"]) else 0, 64)
    assert sh <= 2048
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, starts = S.build_table()
    pcs = {id(f): i for i, (f, _) in enumerate(rows)}
    meta = []
    for cmd in ("INFER", "REFRESH", "TRAIN_A", "TRAIN_B"):
        log = capture(cmd, pcs)
        (OUT / f"seq_{cmd.lower()}.hex").write_text("".join(f"{line(r):0512x}\n" for r in log))
        nr = sum(len(r["reads"]) for r in log)
        nw = sum(len(r["writes"]) for r in log)
        print(f"{cmd}: {len(log)} jobs, {nr} exponent reads, {nw} exponent writes")
        meta.append(len(log))
    (OUT / "seq_meta.hex").write_text("".join(f"{n:08x}\n" for n in meta))


if __name__ == "__main__":
    main()
