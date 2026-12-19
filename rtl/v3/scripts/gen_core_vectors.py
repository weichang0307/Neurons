#!/usr/bin/env python3
"""End-to-end vectors for the core (rtl/v3/src/wm3_core.v): one command on a full SRAM image.

For each command the golden job list runs with the lane-memory model of the step table (v3_steps.PhysMixin), on
an image laid out as the host would: W at BASE_W, the command's regions at their bases. Written to build/core/:
  <cmd>_img0.hex   the SRAM image before the command (64-bit words, address order, IMG words)
  <cmd>_img1.hex   the SRAM image after the command (the check)
  <cmd>_cfg.hex    the register writes: (address, value) pairs, the last one is CMD
  <cmd>_jobs.hex   per job, in order: pc and a checksum of the lane-memory values the job wrote, so the testbench
                   can name the first job that differs (debug aid; the image compare is the check)
Lane memory starts with the model's stale pattern 0x5A5A in every value (and staging exponent).
Checksum of a region: sum over the job's enabled lanes l and values i of v(l, i) * (8 i + l + 1) mod 2^64, with v the 16-bit value
(vector slots) or the 56-bit staging word value | e << 40 (staging), as unsigned.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.golden_v3_jobs as J  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "build" / "core"
IMG = 256000
M64 = (1 << 64) - 1
BASE_IO, BASE_REF = 250000, 240000
REG = {"BASE_W": 0x020, "BASE_OPT": 0x024, "BASE_SACT": 0x028, "BASE_SDLT": 0x02C, "BASE_TIN": 0x030,
       "BASE_IIO": 0x034, "BASE_RIN": 0x038, "BASE_RX0": 0x03C, "BASE_ROUT": 0x040, "ALPHA": 0x054,
       "LRWD": 0x058, "CLIP": 0x05C, "K_OBS": 0x060, "K_REW": 0x064, "RNG_CTR": 0x078, "CMD": 0x008}
CODE = {"INFER": 1, "TRAIN_A": 2, "TRAIN_B": 3, "REFRESH": 4}


def sf16(mv):
    m, e = mv
    return (int(m) & 0xFFFF) | ((int(e) & 0xFF) << 16)


def checksum(mem, stg_e, cls, a, n, en):
    v = mem[cls][:, a:a + n]
    if cls == "V":
        v = v & 0xFFFF
    else:
        v = (v & ((1 << 40) - 1)) | ((stg_e[:, a:a + n] & 0xFFFF) << 40)
    w = (8 * torch.arange(n)[None, :] + torch.arange(8)[:, None] + 1) * en[:, None]
    return int((v * w).sum()) & M64


def run(cmd):
    """Returns (img0, img1, cfg, jobs)."""
    rows, starts = S.build_table()
    pcs = {id(f): i for i, (f, _) in enumerate(rows)}
    phys = S.phys_mixin(cmd)
    jobs = []

    class Cap(phys):
        def step(self, j, env):
            self.regions = []
            super().step(j, env)
            f = S.JOBROW[id(j)]
            cs = 0
            for cls, a, n, en in self.regions:
                cs = (cs + checksum(self.mem, self.stg_e, cls, a, n, en)) & M64
            jobs.append((pcs[id(f)], cs, list(self.regions)))

        def put(self, ref, m, e, en):
            name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
            s = self._slot("w", name)
            self.regions.append((s.cls, s.base + (lo or 0), m.shape[1], en.long()))
            super().put(ref, m, e, en)

    P = S._params(1)
    cfg = {}
    if cmd in ("INFER", "REFRESH"):
        img = torch.zeros(IMG, dtype=torch.int64)
        g.write_w(img, S.BASES["W"], P)
        cfg["BASE_W"] = S.BASES["W"]
        gen = torch.Generator().manual_seed(1 + 10)
        if cmd == "INFER":                            # rebuild the INFER_IO block exactly as run_command does
            src = torch.zeros(60, dtype=torch.int64)
            src[5:6] = g.pack16(torch.tensor([[1, -12, 0, 0]]))
            src[6:8] = g.pack16(torch.cat([torch.randint(-16384, 16385, (6,), generator=gen), torch.zeros(2, dtype=torch.int64)]))
            src[8:12] = g.pack16(torch.cat([torch.randint(-8000, 8000, (15,), generator=gen), torch.zeros(1, dtype=torch.int64)]))
            src[12:13] = g.pack16(torch.tensor([[-15, 0, 0, 0]]))
            src[13:45] = g.pack16(torch.randint(-30000, 30000, (128,), generator=gen))
            img[BASE_IO:BASE_IO + 55] = src[5:60]
            cfg["BASE_IIO"] = BASE_IO
            img0 = img.clone()
            J.run_infer(img, BASE_IO, g.read_w(img, S.BASES["W"]), Cap)
        else:
            src = torch.zeros(3000, dtype=torch.int64)
            for l in range(8):
                for i in range(4):
                    o = 10 + 7 * (4 * l + i)
                    src[o:o + 1] = g.pack16(torch.tensor([[-12, 0, 0, 0]]))[0]
                    src[o + 1:o + 5] = g.pack16(torch.cat([torch.randint(-8000, 8000, (15,), generator=gen),
                                                           torch.zeros(1, dtype=torch.int64)]))
                    src[o + 5:o + 7] = g.pack16(torch.cat([torch.randint(-16384, 16385, (6,), generator=gen),
                                                           torch.zeros(2, dtype=torch.int64)]))
                g._write_state(src, 300 + 33 * l, torch.randint(-30000, 30000, (128,), generator=gen), -15)
            img[BASE_REF:BASE_REF + 3000] = src
            cfg.update(BASE_RIN=BASE_REF + 10, BASE_RX0=BASE_REF + 300, BASE_ROUT=BASE_REF + 600)
            img0 = img.clone()
            J.run_refresh(img, BASE_REF + 10, BASE_REF + 300, BASE_REF + 600, g.read_w(img, S.BASES["W"]), Cap)
        cfg["RNG_CTR"] = 0
    else:
        img0_box = {}

        class Cap0(Cap):
            def __init__(self, img, *a, **k):
                img0_box["img"] = img.clone()
                super().__init__(img, *a, **k)
        _, img = S.run_command(cmd, Cap0)
        img0 = img0_box["img"]
        for k in ("W", "OPT", "SACT", "SDLT", "TIN"):
            cfg["BASE_" + k] = S.BASES[k]
        win = S._window(1 + 1)
        cfg["K_OBS"] = sf16(g.sf16(2 / (15 * float(win["w"].sum()) / 16)))
        cfg["K_REW"] = sf16(g.sf16(2 / 192))
        cfg["CLIP"] = sf16((16384, -14))
        cfg["ALPHA"] = sf16(g.sf16(1e-4))
        cfg["LRWD"] = sf16(g.sf16(1e-7))
        cfg["RNG_CTR"] = 5 if cmd == "TRAIN_A" else 6
    cfg["CMD"] = CODE[cmd]
    return img0, img, cfg, jobs


def job_word(pc, cs, regions):
    """{checksum 64, regions 3 x (cls 1, base 12, n 10, lanes 8), nreg 2, pc 9} (low bits first: pc)."""
    assert len(regions) <= 3
    x, sh = pc, 9
    x |= len(regions) << sh
    sh += 2
    for cls, a, n, en in regions + [("V", 0, 0, torch.zeros(8, dtype=torch.long))] * (3 - len(regions)):
        x |= (int(cls == "S") | (a << 1) | (n << 13) | (sum(int(en[l]) << l for l in range(8)) << 23)) << sh
        sh += 31
    return x | (cs << 104)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmds = sys.argv[1:] or ["INFER", "REFRESH", "TRAIN_A", "TRAIN_B"]
    for cmd in cmds:
        img0, img1, cfg, jobs = run(cmd)
        c = cmd.lower()
        (OUT / f"{c}_img0.hex").write_text("".join(f"{int(x) & M64:016x}\n" for x in img0))
        (OUT / f"{c}_img1.hex").write_text("".join(f"{int(x) & M64:016x}\n" for x in img1))
        (OUT / f"{c}_cfg.hex").write_text("".join(f"{REG[k]:03x}{v & 0xFFFFFFFF:08x}\n" for k, v in cfg.items()))
        (OUT / f"{c}_jobs.hex").write_text("".join(f"{job_word(*j):048x}\n" for j in jobs))
        diff = int((img0 != img1).sum())
        print(f"{cmd}: {len(jobs)} jobs, {diff} SRAM words change, {len(cfg)} register writes")


if __name__ == "__main__":
    main()
