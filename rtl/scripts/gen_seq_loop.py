"""Sequencer control test: nested LOOP/ENDLOOP, loop-index address patches, RNGADV and SETEXP.

Program (command 0x0F, 2 lanes):  SETEXP b; LOOP 2 (reg 1) { LOOP 3 (reg 0) {
    EW MUL stochastic: y[r1][r0] = a[r0] * b   (src0 patched by reg0, dst patched by reg0 and reg1)
    RNGADV lanes*128 } }  END
Expected values: the golden requant with one stream-3 RNG whose counter advances call by call, as the
sequencer's counter does.
"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rtl/scripts"))
from neurons.hw import golden as G  # noqa: E402
from wmasm import Microcode, Program, ew_fields  # noqa: E402,F401

G.CFG["arx_streams"] = (3, 4)
torch.manual_seed(5)
NL, OP = 2, 0xF
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
pg = Program(NL)
A = [pg.vec(f"a{i}", 128) for i in range(3)]          # consecutive: 8 words apart
Bv = pg.vec("b", 128)
Y = [[pg.vec(f"y{j}{i}", 128) for i in range(3)] for j in range(2)]   # y[j][i] = Y[0][0] + 8 i + 24 j
assert all(A[i].addr == A[0].addr + 8 * i for i in range(3))
assert all(Y[j][i].addr == Y[0][0].addr + 8 * i + 24 * j for j in range(2) for i in range(3))
uc = Microcode(NL)
uc.begin(OP)
uc.setexp(0b11, Bv, -9)
uc.loop(2, 1)
uc.loop(3, 0)
uc.ew("MUL", 128, [A[0], Bv], [Y[0][0]], rnd="stoch",
      patches=[(0, 1, 8), (0, 7, 8), (1, 7, 24)])          # src0 += 8 r0; dst0 += 8 r0 + 24 r1
uc.rngadv(NL * 128)
uc.endloop()
uc.endloop()
uc.end()
img = uc.image()

rng = G.RNG(77, 3, "cpu")
pg.comment(0, NL)
pg.add(6, *[(k, 16) for k in rng.keys])
pg.load_ucode(img)
a = [G.BV((torch.randn(NL, 128) * 9000).round().clamp(-32767, 32767).to(torch.int64), T([[-15 + i], [-13 - i]]))
     for i in range(3)]
b = G.BV((torch.randn(NL, 128) * 9000).round().clamp(-32767, 32767).to(torch.int64), T([[-9], [-9]]))
for i in range(3):
    pg.load_vec(A[i], a[i].m, a[i].e)
pg.load_vec(Bv, b.m, T([[0], [0]]))                       # exponent comes from SETEXP
pg.command(OP)
for j in range(2):
    for i in range(3):
        y = G.requant(a[i].m * b.m, a[i].e + b.e, 16, rng)
        pg.check_vec(Y[j][i], y.m, y.e)
pg.write(ROOT / "rtl/build/vec/seq_loop.hex")
print(f"seq_loop: {len(img)} microcode words, {len(pg.lines)} lines")
