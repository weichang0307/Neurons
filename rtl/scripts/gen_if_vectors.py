"""Host-interface stress test of wm_top through AXI4-Lite only (tb/top/tb_top.sv, +prog=if_stress).

Targets the interface paths the coverage run left open (README "Coverage"). No golden model is needed: data
checks are LOAD / READ round trips of synthetic tensors, everything else is STATUS / register behaviour.

  starve     LOADs whose payload arrives in bursts with idle gaps and a late last word (FIFO_IN runs dry inside
             and at the end of the DMA payload), then READ round trips; READ with FIFO_OUT back-pressure
  rx_only    LOAD_BATCH accepted during a READ (held busy by a full FIFO_OUT); the READ finishes first, so the
             receive runs with the chip otherwise idle. Then: commands that need FIFO_IN, LOAD 0x60, TRAIN /
             ENCODE on the slot being received (BUSY), on the empty slot (NOT_READY), TRAIN bad slot (TARGET), a
             READ accepted alongside the receive, ABORT with only the receive running
  rx_done    a concurrent receive that completes while idle: slot full, chip idle, DONE not raised by it
  abort      ABORT during the microcode load (UCODE_OK cleared, NOT_READY until reloaded) and during an idle
             LOAD_BATCH; the chip works after each
  regs       IRQ_EN read-back, unmapped register reads return 0, unmapped writes are ignored
  ucode_err  a microcode image with a missing entry (RESTORE) and a bad micro-op (SNAPSHOT): the core's error is
             reported as BAD_OPCODE for non-LOAD/READ opcodes; the good image is reloaded and checked
STATUS.ACC_SAT is not reachable here: the only F-mode layers with a bias have K <= 159, so |acc| + aligned bias
stays below 2^39 (see README). It is tested at engine level (tb_prog sat case).
"""
import pathlib
import random
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wmcfg  # noqa: E402
from wmasm import Program  # noqa: E402
from wmchip import (NL, OP, SB_WORDS, SHAPES, T_OBSNORM, T_X, T_ZNORM, TNAMES, Chip, latent_bytes,  # noqa: E402
                    q32_bytes, tensor_bytes, to_words, vec_bytes)
from wmhost import (A_CTRL, A_FIL, A_FOL, A_ID, A_IEN, A_IST, E_ABRT, E_BUSY, E_NRDY, E_OPC, E_TGT, M32,  # noqa: E402
                    Script)

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "rtl/build/vec"
rnd = random.Random(7)
gen = torch.Generator().manual_seed(7)

img = Chip(Program(NL)).build().image()
cv = wmcfg.defaults()
CFG_N = len(cv)
UOP_BAD = 0x3F << 58                                         # 6-bit micro-op field, 15..63 undefined


def ucode_words(image):
    w = []
    for x in image:
        w += [x & M32, x >> 32]
    return w


def rand_m(n):
    return torch.randint(-32767, 32768, (n,), generator=gen)


def tensor_words(tid, e=-15):
    nm = TNAMES[tid >> 1]
    shape = SHAPES[nm] if not tid & 1 else (SHAPES[nm][0],)
    n = 1
    for d in shape:
        n *= d
    return to_words(tensor_bytes(rand_m(n), e))


def slow_fin(s, words, chunk, gap, last_gap):
    """Payload in bursts of `chunk` words with `gap` idle cycles between, the last word after `last_gap`."""
    body, last = words[:-1], words[-1:]
    for i in range(0, len(body), chunk):
        s.fin(body[i:i + chunk])
        s.idle(gap)
    s.idle(last_gap)
    s.fin(last)


s = Script()
uw = ucode_words(img)

# ================================================================ boot
s.rd(A_ID, 0x574D0002)
s.run(OP["LOAD"], 0x60, len(img), payload=uw, cid=0x60)
s.status(ucode=1, free=3, rx=0)
s.run(OP["INIT"], cid=0x01)

# ================================================================ starve: FIFO_IN dry inside and at the end of payloads
payloads = {
    0x02: tensor_words(0x02),                                 # gi.w 384 x 128 (the big READ below)
    0x03: tensor_words(0x03, e=-9),                           # gi.b, 769 bytes: last word holds one byte
    0x0B: tensor_words(0x0B),                                 # upd0.b, 128 elements
    T_OBSNORM: to_words(vec_bytes(rand_m(15).tolist(), -12, exp_first=True)
                        + vec_bytes(rand_m(15).tolist(), -14, exp_first=True)),
    T_ZNORM: to_words(q32_bytes([rnd.randrange(-2**31, 2**31) for _ in range(128)])
                      + q32_bytes([rnd.randrange(1, 2**31) for _ in range(128)])),
    T_X: to_words(latent_bytes(rand_m(128).tolist(), -13)),
}
s.run(OP["LOAD"], 0x02, payload=payloads[0x02], cid=0x102)
for k, (tid, w) in enumerate(p for p in payloads.items() if p[0] != 0x02):
    s.cmd(OP["LOAD"], tid, 0, cid=0x110 + k)
    slow_fin(s, w, chunk=(1, 3, 7, 16, 5)[k % 5], gap=(40, 3, 120, 9, 300)[k % 5], last_gap=(500, 64, 2000, 7, 1000)[k % 5])
    s.wait()
    s.status(done=1, busy=0, op=OP["LOAD"])
    s.run(OP["READ"], tid, out=w, cid=0x120 + k)
# READ with FIFO_OUT full for a while before the host drains it
s.cmd(OP["READ"], 0x03, cid=0x130)
s.idle(3000)
s.status(busy=1)
s.rd(A_FOL, 64)
s.fout(payloads[0x03])
s.wait()
s.status(done=1, busy=0)

# ================================================================ rx_only: LOAD_BATCH receive with the chip otherwise idle
batch = [rnd.getrandbits(32) for _ in range(SB_WORDS)]
big = payloads[0x02]
s.cmd(OP["READ"], 0x02, cid=0x200)                            # stalls on FIFO_OUT until drained
s.idle(200)
s.status(busy=1, rx=0)
s.cmd(OP["LOAD_BATCH"], 1, 0)                                 # READ takes no FIFO_IN: receive accepted
s.status(busy=1, rx=1, err=0, free=3)
s.refuse(OP["LOAD_BATCH"], 0, 0, E_BUSY, busy=1)              # one receive at a time
s.fin(batch[:1000])
s.fout(big)                                                   # READ completes; receive still running
s.wait()
s.status(busy=0, done=1, rx=1, free=3, op=OP["READ"], err=E_BUSY)   # ERR stays until the next CMD
s.rd(A_FIL, 64)
# commands that need FIFO_IN: BUSY while the receive owns it (busy = 0)
s.refuse(OP["OBSERVE"], 0, 0, E_BUSY)
s.refuse(OP["COMMIT"], 0, 0, E_BUSY)
s.refuse(OP["LOAD"], 0x03, 0, E_BUSY)
s.refuse(OP["IMAGINE"], 8, 16, E_BUSY)
s.refuse(OP["LOAD"], 0x60, len(img), E_BUSY)                  # microcode load too (image untouched)
s.status(ucode=1, err=E_BUSY)
s.refuse(OP["LOAD_BATCH"], 0, 0, E_BUSY)                      # still one receive at a time
# the slot being received / the empty slot / bad slot
s.refuse(OP["TRAIN"], 1, 13, E_BUSY)
s.refuse(OP["TRAIN"], 0, 13, E_NRDY)
s.refuse(OP["TRAIN"], 2, 13, E_TGT)
s.refuse(OP["ENCODE"], 1, 49, E_BUSY)
s.refuse(OP["ENCODE"], 0, 49, E_NRDY)
# a command without FIFO_IN runs alongside the receive
s.run(OP["READ"], 0x0B, out=payloads[0x0B], cid=0x210)
s.status(rx=1)
s.fin(batch[1000:3000])
s.rd(A_FIL, 64)
# ABORT with only the receive running: receive stops, ABORTED reported, slot left empty, FIFOs flushed
s.wr(A_CTRL, 0x2)
s.status(busy=0, rx=0, err=E_ABRT, free=3)                    # (DONE of the READ before is left as it was)
s.rd(A_FIL, 64)
s.rd(A_FOL, 0)
s.run(OP["READ"], 0x0B, out=payloads[0x0B], cid=0x211)       # chip usable

# ================================================================ rx_done: concurrent receive completes while idle
s.cmd(OP["READ"], 0x02, cid=0x220)
s.idle(200)
s.cmd(OP["LOAD_BATCH"], 0, 0)
s.fin(batch[:500])
s.fout(big)
s.wait()
s.status(busy=0, done=1, rx=1, free=3)
s.fin(batch[500:])
s.idle(50)
s.status(busy=0, done=1, rx=0, err=0, free=2)                 # slot 0 full; DONE still from the READ
s.refuse(OP["ENCODE"], 1, 49, E_NRDY)                         # slot 1 empty
s.wr(A_CTRL, 0x1)                                             # SOFT_RESET empties the slots
s.status(busy=0, done=0, rx=0, err=0, free=3)

# ================================================================ abort: microcode load and idle LOAD_BATCH
s.cmd(OP["LOAD"], 0x60, len(img), cid=0x300)
s.fin(uw[:301])                                               # odd count: stops between the two halves of a word
s.idle(20)
s.status(busy=1, ucode=0)
s.wr(A_CTRL, 0x2)
s.status(busy=0, done=0, err=E_ABRT, ucode=0, rx=0)
s.rd(A_FIL, 64)
s.refuse(OP["INIT"], 0, 0, E_NRDY)
s.refuse(OP["READ"], 0x03, 0, E_NRDY)
s.run(OP["LOAD"], 0x60, len(img), payload=uw, cid=0x301)
s.status(ucode=1)
s.run(OP["READ"], 0x03, out=payloads[0x03], cid=0x302)       # weights survive a microcode reload

s.cmd(OP["LOAD_BATCH"], 1, 0, cid=0x310)                      # idle LOAD_BATCH: busy (kind BATCH)
s.fin(batch[:100])
s.status(busy=1, rx=1, free=3)
s.refuse(OP["READ"], 0x03, 0, E_BUSY, busy=1)
s.wr(A_CTRL, 0x2)
s.status(busy=0, done=0, rx=0, err=E_ABRT, free=3)
s.run(OP["LOAD_BATCH"], 1, payload=batch, cid=0x311)          # full receive afterwards
s.status(free=1, rx=0)
s.wr(A_CTRL, 0x1)
s.status(free=3)

# ================================================================ regs
for v in (0x5, 0x2, 0x7, 0x0):
    s.wr(A_IEN, v)
    s.rd(A_IEN, v)
for a in (0x024, 0x028, 0x03C, 0x048, 0x080, 0x0FC, 0x100 + 4 * CFG_N, 0x400, 0xFFC):
    s.rd(a, 0)
for a in (0x024, 0x0FC, 0x100 + 4 * CFG_N, 0xFFC):           # ignored writes
    s.wr(a, 0xFFFFFFFF)
s.rd(A_IEN, 0)
s.rd(A_IST, 0)
for i, v in enumerate(cv):
    s.rd(0x100 + 4 * i, v)
s.status(busy=0, err=0, free=3, ucode=1)

# ================================================================ ucode_err: missing entry and bad micro-op
bad = list(img)
assert bad[OP["RESTORE"]] != 0 and bad[OP["SNAPSHOT"]] != 0
bad[OP["RESTORE"]] = 0                                         # no entry
bad[OP["SNAPSHOT"]] = len(img)                                 # entry -> an undefined micro-op
bad.append(UOP_BAD)
s.run(OP["LOAD"], 0x60, len(bad), payload=ucode_words(bad), cid=0x400)
for op in ("RESTORE", "SNAPSHOT"):
    s.cmd(OP[op], 0, 0)
    s.wait()
    s.status(busy=0, done=0, err=E_OPC, op=OP[op])
s.wr(A_IST, 0x7)
s.run(OP["LOAD"], 0x60, len(img), payload=uw, cid=0x401)
s.run(OP["SNAPSHOT"], 0, 0, cid=0x402)
s.run(OP["RESTORE"], 0, 0, cid=0x403)
s.run(OP["READ"], 0x03, out=payloads[0x03], cid=0x404)

s.write(OUT / "if_stress.hex")
print(f"if_stress.hex: {len(s.lines)} lines")
