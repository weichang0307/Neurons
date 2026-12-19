#!/usr/bin/env python3
"""Diagrams for wm_chip_v3_spec.md. Run: python3 docs/hw/img/make_v3_diagrams.py
Writes v3_<name>.svg (used by the spec) and v3_<name>.png (preview) next to this file.
Same drawing helpers and colours as make_diagrams.py (v2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_diagrams import C, D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RED = "#993C1D"


def save(d, name):
    d.save("v3_" + name)


# ------------------------------------------------------------------------------------------------ system
def system():
    d = D(840, 450)
    d.group(20, 20, 220, 290, "Host")
    d.box(40, 60, 180, 50, "Agent", "MR.Q actor + critic on c")
    d.box(40, 135, 180, 50, "Replay buffer", "õ, a, r, latents c")
    d.box(40, 210, 180, 56, "Host CPU", "stages inputs, issues cmds")
    d.arrow([(130, 112), (130, 133)], both=True)
    d.arrow([(130, 187), (130, 208)], both=True)

    d.group(290, 20, 260, 360, "Dual-port SRAM, 2.03 MB")
    regions = [("W", "weights, 367 KB", "purple"), ("OPT", "AdamW m, √v, 369 KB", "purple"),
               ("SCR_ACT", "forward records, 633 KB", "teal"), ("SCR_DELTA", "δ records, 633 KB", "teal"),
               ("TRAIN_IN", "8 windows, 11 KB", "amber"), ("INFER_IO", "360 B", "amber"),
               ("REF_IN / X0 / OUT", "12 KB", "amber")]
    y = 50
    for name, sub, col in regions:
        d.box(310, y, 220, 40, name, sub, color=col, fs=10)
        y += 45

    d.group(600, 20, 220, 290, "WM core")
    d.box(625, 60, 170, 50, "Registers", "AXI4-Lite slave", color="purple")
    d.box(625, 135, 170, 50, "Command FSM", "4 hard-wired programs", color="purple")
    d.box(625, 210, 170, 56, "Datapath", "16 MACs, vector, scalar", color="purple")
    d.arrow([(710, 112), (710, 133)])
    d.arrow([(710, 187), (710, 208)])

    d.arrow([(222, 238), (308, 238)], both=True, label="port A", lpos=(262, 226))
    d.arrow([(623, 238), (532, 238)], both=True, label="port B, 64 bit", lpos=(578, 226))
    d.box(610, 330, 150, 50, "Lane memory", "64 KB, core only", color="teal", fs=10)
    d.arrow([(690, 268), (690, 328)], both=True, label="port L", lpos=(725, 300))
    d.arrow([(130, 268), (130, 405), (810, 405), (810, 85), (797, 85)])
    d.text(470, 395, "AXI4-Lite (control registers)")
    d.arrow([(780, 268), (780, 425), (100, 425), (100, 270)], color=RED)
    d.text(470, 438, "irq (command done)", color=RED)
    d.text(130, 340, "The host may use other\nregions while a command\nruns, never that\ncommand's regions.",
           fs=8)
    save(d, "system")


# ------------------------------------------------------------------------------------------------ filter
def filter_step():
    d = D(900, 470)
    d.group(20, 20, 400, 340, "assimilate(x, õ)   — only when v = 1")
    d.box(40, 60, 70, 40, "x", color="teal")
    d.box(40, 140, 70, 40, "õ", color="amber")
    d.box(130, 60, 140, 40, "decoder", "W_d1, ReLU, W_d2", color="purple", fs=10)
    d.box(290, 60, 110, 40, "e = õ − p", color="gray", fs=10)
    d.box(140, 140, 260, 40, "q = [x, õ, e, 1]   (159)", color="gray", fs=10)
    d.box(140, 210, 260, 50, "update MLP", "W_u1 → ReLU → W_u2 → ReLU → W_u3", color="purple", fs=10)
    d.box(250, 295, 150, 40, "c = x + Δ", color="teal", fs=10)
    d.arrow([(112, 80), (138, 80)])
    d.arrow([(272, 80), (288, 80)], label="p", lpos=(280, 92))
    d.arrow([(345, 102), (345, 138)])
    d.arrow([(112, 160), (138, 160)])
    d.arrow([(75, 102), (75, 120), (125, 120), (125, 150), (138, 150)])
    d.arrow([(270, 182), (270, 208)])
    d.arrow([(325, 262), (325, 293)], label="Δ", lpos=(336, 276))
    d.arrow([(75, 102), (75, 315), (248, 315)])

    d.group(450, 20, 430, 340, "evolve(c, a)   — GRU")
    d.box(470, 60, 70, 40, "a", color="amber")
    d.box(570, 60, 150, 40, "u = ReLU(W_a a)", color="purple", fs=10)
    d.box(570, 140, 130, 40, "gh = W_hh c", color="purple", fs=10)
    d.box(730, 140, 130, 40, "gi = W_ih u", color="purple", fs=10)
    d.box(570, 215, 290, 50, "r, z = σ(·)    n = tanh(·)", "32-segment PWL tables", color="purple", fs=10)
    d.box(650, 295, 210, 40, "x' = (1 − z) n + z c", color="teal", fs=10)
    d.arrow([(542, 80), (568, 80)])
    d.arrow([(722, 80), (795, 80), (795, 138)])
    d.arrow([(635, 182), (635, 213)])
    d.arrow([(795, 182), (795, 213)])
    d.arrow([(755, 267), (755, 293)])
    d.arrow([(402, 315), (435, 315), (435, 160), (568, 160)])
    d.arrow([(435, 315), (648, 315)])

    d.box(470, 395, 410, 50, "heads(x')", "ô = W_d2 ReLU(W_d1 x')     r̂ = W_r2 ReLU(W_r1 x')", color="coral", fs=10)
    d.arrow([(862, 315), (875, 315), (875, 380), (675, 380), (675, 393)])
    d.text(225, 400, "MACs: assimilate + evolve ≈ 170K,  heads ≈ 27K", fs=10)
    d.text(225, 425, "W_d1, W_d2 are shared by the assimilate decoder and the ô head.", fs=9)
    save(d, "filter_step")


# ------------------------------------------------------------------------------------------------ INFER sequence
def infer_seq():
    d = D(820, 360)
    cols = {"Agent": 110, "Host CPU": 330, "SRAM (INFER_IO)": 540, "WM core": 730}
    for k, x in cols.items():
        d.box(x - 75, 20, 150, 36, k, color="purple" if k == "WM core" else "gray", fs=10)
        d.ax.plot([x, x], [58, 340], color="#B4B2A9", lw=0.8, ls=(0, (3, 3)))

    def msg(y, a, b, label, color="#5F5E5A"):
        xa, xb = cols[a], cols[b]
        d.arrow([(xa, y), (xb, y)], color=color)
        d.text((xa + xb) / 2, y - 10, label, fs=9, color=color)
    msg(85, "Host CPU", "SRAM (INFER_IO)", "write õ_t, v_t, a_{t−1}, first")
    msg(120, "Host CPU", "WM core", "CMD = INFER")
    d.ax.add_patch(Rectangle((cols["WM core"] - 8, 130), 16, 90, fc=C["purple"][0], ec=C["purple"][1], lw=0.9))
    d.text(cols["WM core"] - 18, 160, "evolve(c_{t−1}, a_{t−1})\nheads(x_t)\nassimilate(x_t, õ_t)", fs=8, ha="right")
    msg(225, "WM core", "SRAM (INFER_IO)", "c_t, ô_t, r̂_{t−1}")
    msg(252, "WM core", "Host CPU", "irq", color=RED)
    msg(285, "Host CPU", "Agent", "c_t (read from INFER_IO)")
    msg(320, "Agent", "Host CPU", "a_t → environment; c_t → replay")
    save(d, "infer_seq")


# ------------------------------------------------------------------------------------------------ training window
def window():
    d = D(900, 260)
    x0, cw = 110, 30
    b0 = 6
    d.text(20, 45, "step t", fs=10, ha="left", bold=True)
    d.text(20, 85, "v_t (sees õ)", fs=10, ha="left", bold=True)
    d.text(20, 125, "w_t (loss)", fs=10, ha="left", bold=True)
    for t in range(24):
        x = x0 + t * cw
        d.text(x + cw / 2, 45, str(t), fs=8)
        blind = b0 <= t < b0 + 12
        col = C["gray"] if blind else C["teal"]
        d.ax.add_patch(Rectangle((x + 1, 70), cw - 2, 30, fc=col[0], ec=col[1], lw=0.8))
        d.text(x + cw / 2, 85, "0" if blind else "1", fs=9, color=col[2])
        heavy = b0 - 1 <= t < b0 + 11
        col = C["coral"] if heavy else C["gray"]
        d.ax.add_patch(Rectangle((x + 1, 110), cw - 2, 30, fc=col[0], ec=col[1], lw=0.8))
        d.text(x + cw / 2, 125, "2.5" if heavy else "1", fs=8, color=col[2])

    def brace(t0, t1, y, label):
        xa, xb = x0 + t0 * cw + 2, x0 + t1 * cw - 2
        d.ax.plot([xa, xa, xb, xb], [y - 6, y, y, y - 6], color="#5F5E5A", lw=0.9)
        d.text((xa + xb) / 2, y + 14, label, fs=9)
    brace(0, b0, 165, f"warm-up (b0 = {b0})")
    brace(b0, b0 + 12, 165, "blind: 12 steps, evolve only")
    brace(b0 + 12, 24, 165, "re-lock")
    d.text(450, 210, "Blind start b0 ~ U{4..8}, drawn by the host per window. 8 windows per update, all start from s_0 = 0;",
           fs=9)
    d.text(450, 230, "full BPTT over the 24 steps. Loss: ô_{t+1} vs õ_{t+1} weighted by w_t, plus r̂_t vs r_t.", fs=9)
    save(d, "window")


# ------------------------------------------------------------------------------------------------ TRAIN dataflow
def train():
    d = D(900, 400)
    d.group(20, 20, 520, 360, "TRAIN_A  — weights read only")
    d.box(40, 60, 130, 44, "TRAIN_IN", "8 × 24 steps", color="amber", fs=10)
    d.box(200, 60, 140, 44, "forward", "t = 0 → 23, 8 lanes", color="purple", fs=10)
    d.box(370, 60, 150, 44, "SCR_ACT", "411 words / step", color="teal", fs=10)
    d.box(200, 150, 140, 44, "loss", "L_obs, L_rew, δô, δr̂", color="purple", fs=10)
    d.box(200, 240, 140, 44, "backward (BPTT)", "t = 23 → 0", color="purple", fs=10)
    d.box(370, 240, 150, 44, "SCR_DELTA", "412 words / step", color="teal", fs=10)
    d.box(40, 150, 130, 44, "W", "read only", color="purple", fs=10)
    d.arrow([(172, 82), (198, 82)])
    d.arrow([(342, 82), (368, 82)])
    d.arrow([(270, 106), (270, 148)])
    d.arrow([(270, 196), (270, 238)])
    d.arrow([(342, 262), (368, 262)])
    d.arrow([(445, 106), (445, 140), (360, 140), (360, 250), (342, 250)], ls="--")
    d.text(440, 160, "activations\nfor masks, gates", fs=8, ha="left")
    d.arrow([(105, 148), (105, 130), (250, 130), (250, 106)])
    d.arrow([(105, 196), (105, 262), (198, 262)])
    d.text(280, 330, "No weight gradient is formed in TRAIN_A; only the δ vectors are stored.", fs=9)

    d.group(570, 20, 310, 360, "TRAIN_B  — weights updated")
    d.box(590, 60, 270, 50, "pass 1: gradient norm", "every tile: ΔW = Σ δ·inputᵀ → ‖g‖²", color="purple", fs=10)
    d.box(590, 140, 270, 40, "c = min(1, CLIP / ‖g‖)", color="gray", fs=10)
    d.box(590, 210, 270, 50, "pass 2: update", "every tile: ΔW again, g = c·ΔW, AdamW", color="purple", fs=10)
    d.box(590, 290, 130, 44, "W", "written", color="purple", fs=10)
    d.box(730, 290, 130, 44, "OPT", "m, √v", color="purple", fs=10)
    d.arrow([(725, 112), (725, 138)])
    d.arrow([(725, 182), (725, 208)])
    d.arrow([(655, 262), (655, 288)])
    d.arrow([(795, 262), (795, 288)], both=True)
    d.ax.plot([555, 555], [82, 262], color="#5F5E5A", lw=1.1, ls="--")
    d.ax.plot([522, 555], [82, 82], color="#5F5E5A", lw=1.1, ls="--")
    d.ax.plot([522, 555], [262, 262], color="#5F5E5A", lw=1.1, ls="--")
    d.arrow([(555, 85), (588, 85)], ls="--")
    d.arrow([(555, 235), (588, 235)], ls="--")
    d.text(555, 300, "both record\nregions feed\nboth passes", fs=8)
    save(d, "train")


# ------------------------------------------------------------------------------------------------ schedule
def schedule():
    d = D(960, 250)
    x0, sc = 130, 14.0           # px per ms
    rows = [("step t", [("INFER", 0.25, "amber"), ("TRAIN_A", 19.3, "purple"), ("REFRESH", 1.7, "teal")]),
            ("step t+1", [("INFER", 0.25, "amber"), ("TRAIN_B", 20.3, "coral"), ("REFRESH", 1.7, "teal")])]
    for i, (lab, segs) in enumerate(rows):
        y = 40 + i * 70
        d.text(20, y + 20, lab, fs=10, ha="left", bold=True)
        x = x0
        for name, ms, col in segs:
            w = ms * sc
            f, s, t, _ = C[col]
            d.ax.add_patch(Rectangle((x, y), w, 40, fc=f, ec=s, lw=0.9))
            if w > 60:
                d.text(x + w / 2, y + 20, f"{name}  {ms:g} ms", fs=9, color=t, bold=True)
            x += w
        d.ax.add_patch(Rectangle((x, y), x0 + 45 * sc - x, 40, fc="white", ec="#B4B2A9", lw=0.8, hatch="//"))
        d.text(x + (x0 + 45 * sc - x) / 2, y + 20, "idle / slack", fs=9)
    for ms, lab, ha in ((45, "45 ms budget ", "right"), (50, " 50 ms step", "left")):
        xx = x0 + ms * sc
        d.ax.plot([xx, xx], [30, 175], color=RED if ms == 45 else "#5F5E5A", lw=1.0, ls="--")
        d.text(xx, 188, lab, fs=9, color=RED if ms == 45 else "#5F5E5A", ha=ha)
    d.text(x0 - 2, 22, "INFER (0.25 ms, amber) runs first; REFRESH (1.7 ms, teal) runs after TRAIN.", fs=8, ha="left")
    d.text(450, 215, "Bars: busy time at 100% MAC utilization with 16 MACs; the worst step fits the 45 ms budget at "
                     "47% utilization.", fs=9)
    d.text(450, 235, "Weights change only at the end of TRAIN_B.", fs=9)
    save(d, "schedule")


# ------------------------------------------------------------------------------------------------ memory map
def memory():
    d = D(900, 200)
    regs = [("W", 45889, "purple"), ("OPT", 46090, "purple"), ("SCR_ACT", 79176, "teal"),
            ("SCR_DELTA", 79112, "teal"), ("I/O", 1400 + 45 + 224 + 264 + 1056, "amber"),
            ("free", 262144 - 253256, "gray")]
    x0, W = 30, 840
    x = x0
    tot = 262144
    for name, words, col in regs:
        w = words / tot * W
        f, s, t, _ = C[col]
        d.ax.add_patch(Rectangle((x, 50), w, 56, fc=f if name != "free" else "white", ec=s, lw=0.9,
                                 hatch="//" if name == "free" else None))
        if w > 50:
            d.text(x + w / 2, 70, name, fs=10, color=t, bold=True)
            d.text(x + w / 2, 90, f"{words * 8 / 1000:.0f} KB", fs=9, color=t)
        elif name == "free":
            d.text(x + w, 145, f"free {words * 8 / 1000:.0f} KB", fs=8, ha="right")
        else:
            d.text(x - 4, 125, f"I/O {words * 8 / 1000:.0f} KB", fs=8, ha="right")
        x += w
    d.text(x0, 35, "0", fs=9, ha="left")
    d.text(x0 + W, 35, "262,144 words × 64 bit = 2 MB", fs=9, ha="right")
    d.text(450, 165, "I/O = TRAIN_IN 11 KB + INFER_IO + REF_IN / REF_X0 / REF_OUT. Total used 2.03 MB (96.6%).", fs=9)
    save(d, "memory")


# ------------------------------------------------------------------------------------------------ core
def core():
    d = D(900, 460)
    d.box(30, 30, 170, 50, "AXI4-Lite slave", "registers (§8)", color="purple")
    d.box(240, 30, 170, 50, "Command FSM", "4 command programs", color="purple")
    d.box(450, 30, 190, 50, "Loop sequencer", "lane, step, tile", color="purple")
    d.arrow([(202, 55), (238, 55)])
    d.arrow([(412, 55), (448, 55)])
    d.arrow([(325, 28), (325, 6)], color=RED)
    d.text(340, 12, "irq", color=RED, ha="left")
    d.box(680, 30, 180, 50, "Address generators", "region bases + records", color="purple")
    d.arrow([(642, 55), (678, 55)])
    d.box(680, 120, 180, 50, "Port B interface", "64 bit, read/write FIFOs", color="teal")
    d.arrow([(770, 82), (770, 118)])
    d.arrow([(862, 145), (890, 145)], both=True)
    d.text(880, 170, "SRAM", fs=9)

    d.group(30, 200, 830, 240, "Datapath, 200 MHz")
    d.box(50, 240, 240, 60, "Weight tile buffer", "double-buffered 16×16 + exponents", color="teal")
    d.box(320, 240, 260, 60, "MAC array", "16 × INT16×INT16, 40-bit acc", color="purple")
    d.box(610, 240, 230, 60, "Lane / activation buffers", "8 × 128 states, one step", color="teal")
    d.box(50, 340, 240, 60, "Vector unit", "ReLU, PWL σ/tanh, gating, requant", color="purple", fs=10)
    d.box(320, 340, 260, 60, "ΔW tile accumulator", "256 × 40 bit, norm accumulator", color="purple", fs=10)
    d.box(610, 340, 230, 60, "Scalar unit", "loss, isqrt/div, AdamW, ARX32", color="purple", fs=10)
    d.arrow([(292, 270), (318, 270)])
    d.arrow([(608, 270), (582, 270)])
    d.arrow([(450, 302), (450, 338)])
    d.arrow([(320, 300), (170, 338)])
    d.arrow([(582, 370), (608, 370)])
    d.arrow([(770, 172), (770, 205), (170, 205), (170, 238)], both=True)
    d.arrow([(725, 205), (725, 238)], both=True)
    save(d, "core")


# ------------------------------------------------------------------------------------------------ BPTT unrolled
def bptt():
    d = D(900, 420)
    cols = [("t = 0", True, "õ_0, a_0"), ("t = 1", True, "õ_1, a_1"), ("…", None, ""),
            ("t = b0 (blind)", False, "a_b0 only"), ("…", None, ""), ("t = 23", True, "õ_23, a_23")]
    x = 90
    d.box(20, 175, 50, 40, "s_0", "= 0", color="teal", fs=9)
    prev = (72, 195)
    for lab, vis, inp in cols:
        if vis is None:
            d.arrow([prev, (x + 30, 195)])
            d.text(x + 15, 180, "…", fs=14)
            prev = (x + 30, 195)
            x += 45
            continue
        d.text(x + 55, 60, lab, fs=10, bold=True, color="#2C2C2A")
        d.text(x + 55, 78, inp, fs=8)
        if vis:
            d.box(x, 175, 48, 40, "A", color="purple", fs=10)
        else:
            d.box(x, 175, 48, 40, "skip", color="gray", fs=9, bold=False)
        d.box(x + 62, 175, 48, 40, "E", color="purple", fs=10)
        d.box(x + 62, 100, 48, 40, "H", color="coral", fs=10)
        d.arrow([prev, (x - 2, 195)])
        d.arrow([(x + 50, 195), (x + 60, 195)])
        d.arrow([(x + 86, 173), (x + 86, 142)])
        d.text(x + 114, 112, "ô, r̂ →\nloss", fs=8, color=RED, ha="left")
        d.ax.plot([x + 86, x + 86], [217, 245], color="#0F6E56", lw=0.9, ls=":")
        d.text(x + 55, 258, "SCR_ACT", fs=8, color="#0F6E56")
        prev = (x + 112, 195)
        x += 140
    d.box(x - 5, 175, 60, 40, "s_24", color="teal", fs=9)
    d.arrow([prev, (x - 7, 195)])
    d.arrow([(x + 25, 300), (90, 300)], color=RED, ls="--")
    d.text(470, 315, "backward: δs flows from t = 23 back to t = 0, adding each step's prediction errors; "
                     "δ records → SCR_DELTA", fs=9, color=RED)
    d.text(470, 28, "forward: one window (all 8 run together), s_t → assimilate (A) → evolve (E) → s_{t+1}, "
                    "heads (H) predict ô_{t+1}, r̂_t", fs=9)
    d.text(470, 355, "A = assimilate õ_t (skipped in the blind span, where c_t = s_t).  E = GRU step with a_t.  "
                     "H = decoder + reward heads.", fs=9)
    d.text(470, 378, "Weight gradients are not formed here: TRAIN_B sums δ × input over all 8 × 24 records, "
                     "one weight tile at a time.", fs=9)
    save(d, "bptt")


# ================================================================================================ hardware design report
def mac_modes():
    d = D(900, 330)
    panels = [("1.  y = W · x", "forward", "W tile", "streamed\nfrom SRAM", "x  (per lane)", "held", "y rows",
               "8 lanes share\neach weight"),
              ("2.  δ_in = Wᵀ · δ", "backward", "W tile", "same tiles,\nsame order", "δ  (per lane)", "held",
               "δ_in columns", "8 lanes share\neach weight"),
              ("3.  ΔW += δ · inputᵀ", "TRAIN_B", "δ slice", "from\nSCR_DELTA", "input slice", "from\nSCR_ACT",
               "16×16 ΔW tile\naccumulator", "no weights read")]
    for i, (title, when, a, asub, b, bsub, out, note) in enumerate(panels):
        x = 20 + i * 295
        d.group(x, 20, 275, 290, f"{title}")
        d.text(x + 14, 50, when, fs=9, ha="left")
        d.box(x + 20, 70, 110, 56, a, asub, color="purple" if i < 2 else "teal", fs=10)
        d.box(x + 145, 70, 110, 56, b, bsub, color="teal" if i < 2 else "teal", fs=10)
        d.box(x + 50, 160, 175, 44, "16 multipliers", "16 × 16 bit", color="coral", fs=10)
        d.box(x + 50, 235, 175, 50, out, color="gray", fs=10)
        d.arrow([(x + 75, 128), (x + 110, 158)])
        d.arrow([(x + 200, 128), (x + 165, 158)])
        d.arrow([(x + 137, 206), (x + 137, 233)])
        d.text(x + 137, 300, note.replace("\n", " "), fs=8)
    d.save("v3hw_mac_modes")


def workload():
    d = D(900, 300)
    rows = [("INFER", [(0.196, "purple", "W·x")]),
            ("REFRESH", [(5.456, "purple", "W·x")]),
            ("TRAIN_A", [(30.98, "purple", "forward W·x"), (30.83, "teal", "backward Wᵀ·δ")]),
            ("TRAIN_B", [(30.98, "coral", "norm pass δ·inputᵀ"), (30.98, "amber", "update pass δ·inputᵀ")])]
    x0, sc = 120, 10.5
    for i, (name, segs) in enumerate(rows):
        y = 30 + i * 55
        d.text(20, y + 18, name, fs=10, ha="left", bold=True, color="#2C2C2A")
        x = x0
        tot = 0
        for v, col, lab in segs:
            f, s_, t, _ = C[col]
            w = v * sc
            d.ax.add_patch(Rectangle((x, y), max(w, 1.5), 36, fc=f, ec=s_, lw=0.9))
            if w > 120:
                d.text(x + w / 2, y + 18, f"{lab}  {v:.1f}M", fs=9, color=t)
            x += w
            tot += v
        d.text(x + 8, y + 18, f"{tot:.1f}M" if tot >= 1 else f"{tot * 1000:.0f}K", fs=10, ha="left", bold=True)
    d.text(450, 265, "MACs per command. Worst control step = INFER + TRAIN_A + REFRESH = 67.5M "
                     "→ 4.2M cycles on 16 multipliers (21 ms at 100%).", fs=9)
    d.save("v3hw_workload")


def mac_engine():
    d = D(920, 560)
    # inputs
    d.box(20, 40, 150, 50, "a_in", "2 × 16 bit", color="purple", fs=10)
    d.box(20, 110, 150, 50, "b_in", "16 × 16 bit", color="teal", fs=10)
    d.box(20, 180, 150, 70, "control", "outer, last, shift,\nacc_sel, lane_en", color="gray", fs=10)
    d.group(200, 20, 200, 250, "Stage 1: multiply")
    d.box(220, 60, 160, 50, "operand select", "DOT: a[i mod 2]  OUTER: a0", color="gray", fs=9)
    d.box(220, 135, 160, 60, "16 multipliers", "16 × 16 → 32 bit", color="coral", fs=10)
    d.text(300, 225, "registered products", fs=9)
    d.group(430, 20, 220, 250, "Stage 2: combine, shift")
    d.box(450, 55, 180, 55, "DOT: 8 lane sums", "pair + exact partial (38 bit)", color="purple", fs=9)
    d.box(450, 125, 180, 40, "OUTER: 16 products", color="purple", fs=9)
    d.box(450, 185, 180, 50, "16 round shifters", "x >> shift, round half up", color="purple", fs=9)
    d.group(680, 20, 220, 250, "Stage 3: accumulate")
    d.box(700, 55, 180, 55, "saturating adders", "16 × 40 bit", color="purple", fs=10)
    d.box(700, 135, 180, 90, "accumulator array", "16 rows × 16 cols\n× 40 bit (10.2 Kbit)", color="teal",
          fs=10)
    d.arrow([(172, 65), (218, 85)])
    d.arrow([(172, 135), (205, 135), (205, 165), (218, 165)])
    d.arrow([(300, 112), (300, 133)])
    d.arrow([(382, 165), (448, 82)])
    d.arrow([(382, 165), (448, 145)])
    d.arrow([(540, 112), (540, 123)])
    d.arrow([(540, 167), (540, 183)])
    d.arrow([(632, 210), (665, 210), (665, 82), (698, 82)])
    d.arrow([(790, 112), (790, 133)], both=True)
    # side ports
    d.box(700, 320, 180, 60, "drain port", "1 row (16 × 40 bit) / cycle", color="amber", fs=10)
    d.arrow([(790, 227), (790, 318)])
    d.box(700, 420, 180, 50, "out_data → vector unit", "or norm / AdamW path", color="gray", fs=9)
    d.arrow([(790, 382), (790, 418)])
    d.box(430, 320, 220, 60, "init / clr port", "bias row load, clear all", color="amber", fs=10)
    d.arrow([(652, 350), (680, 350), (680, 200), (698, 200)])
    for i_, line in enumerate(["No exponents inside: the sequencer computes", "`shift` per tile (modes 1, 2) or per record",
                               "(mode 3), and the exponent of each drained row."]):
        d.text(540, 410 + 18 * i_, line, fs=8)
    d.group(20, 320, 380, 160, "Latency")
    d.text(210, 370, "issue t  →  products at t+1  →  addends at t+2", fs=9)
    d.text(210, 392, "→  written at the end of t+2", fs=9)
    d.text(210, 420, "a drain issued at t+3 sees it (ACC_LAT = 3)", fs=9, bold=True)
    d.text(210, 448, "init / clr write at the end of their own cycle", fs=9)
    d.save("v3hw_mac_engine")


def mac_mapping():
    d = D(920, 370)
    d.group(20, 20, 430, 340, "DOT mode (modes 1 and 2): 8 lanes × 2")
    for l in range(8):
        y = 60 + l * 30
        d.box(40, y, 60, 24, f"lane {l}", color="gray", fs=8, bold=False)
        d.box(115, y, 120, 24, f"a0·b{2*l} + a1·b{2*l+1}", color="coral", fs=8, bold=False)
        d.box(250, y, 70, 24, "+ partial", color="purple", fs=8, bold=False)
        d.box(335, y, 95, 24, f"acc[sel][{l}]", color="teal", fs=8, bold=False)
    d.text(235, 315, "mode 1: a = W[r][c], W[r][c+1];  b = x(c), x(c+1) per lane", fs=8)
    d.text(235, 335, "mode 2: a = W[r][c], W[r+1][c];  b = δ(r), δ(r+1) per lane", fs=8)
    d.group(480, 20, 420, 340, "OUTER mode (mode 3): 1 × 16")
    d.box(500, 60, 120, 30, "a0 = δ[r]", color="purple", fs=9)
    for j in range(8):
        y = 105 + j * 24
        d.box(640, y, 120, 20, f"a0·b{j}  …  a0·b{j+8}", color="coral", fs=8, bold=False)
        d.box(775, y, 110, 20, f"acc[r][{j}], [{j+8}]", color="teal", fs=8, bold=False)
    d.arrow([(560, 92), (560, 200), (638, 200)])
    d.text(690, 315, "b = 16 inputs of one record, held for 16 cycles;", fs=8)
    d.text(690, 335, "a0 = one δ value per cycle (r = 0 … 15)", fs=8)
    d.save("v3hw_mac_mapping")


def layer_loop():
    d = D(940, 400)
    d.group(20, 20, 580, 230, "One layer, mode 1 (mode 2: same, by columns)")
    d.box(40, 60, 150, 60, "port B", "weight tile: 64 words", color="gray", fs=10)
    d.box(40, 150, 150, 70, "tile buffer", "2 tiles: load / use", color="amber", fs=10)
    d.box(230, 60, 150, 60, "input buffer", "x: 16 per lane × 8 lanes", color="teal", fs=10)
    d.box(230, 150, 150, 70, "MAC engine", "DOT, 128 cycles / tile", color="coral", fs=10)
    d.box(420, 150, 160, 70, "accumulator bank", "16 outputs × 8 lanes", color="purple", fs=10)
    d.arrow([(115, 122), (115, 148)])
    d.arrow([(192, 185), (228, 185)])
    d.arrow([(305, 122), (305, 148)])
    d.arrow([(382, 185), (418, 185)])
    for i_, l in enumerate(["for R (16 outputs):", "  bias → bank (init)", "  for C (tiles):", "    128 issues,",
                            "    shift E_T − e_tile"]):
        d.text(410, 62 + 17 * i_, l, fs=9, ha="left", bold=(i_ == 0))
    d.group(630, 20, 290, 230, "Vector unit (H5)")
    d.box(650, 60, 250, 50, "drain + per-lane max", "after each row block", color="purple", fs=9)
    d.box(650, 125, 250, 40, "40-bit staging (whole vector)", color="amber", fs=9)
    d.box(650, 180, 250, 50, "round (per-lane exponent)", "ReLU, combine terms, gates", color="purple", fs=9)
    d.arrow([(582, 185), (615, 185), (615, 85), (648, 85)])
    d.arrow([(775, 112), (775, 123)])
    d.arrow([(775, 167), (775, 178)])
    d.box(650, 290, 250, 50, "record write", "SCR_ACT / SCR_DELTA, 8 lanes", color="gray", fs=9)
    d.box(330, 290, 250, 50, "next layer's input buffer", "starts after the first 16 values", color="teal", fs=9)
    d.arrow([(775, 232), (775, 288)])
    d.arrow([(720, 232), (720, 260), (455, 260), (455, 288)])
    d.text(165, 300, "Bubble between layers ≈ 50 cycles:", fs=9, bold=True)
    d.text(165, 320, "the output exponent needs the whole vector,", fs=9)
    d.text(165, 340, "so the next layer waits for the last drain.", fs=9)
    d.save("v3hw_layer_loop")


def step_order():
    d = D(940, 560)
    MAC, VEC = "coral", "purple"

    def row(y, label, items, x=140):
        if label:
            d.text(80, y + 22, label, fs=10, bold=True)
        for name, kind, w in items:
            d.box(x, y, w, 40, name, color=MAC if kind == "m" else ("gray" if kind == "g" else VEC), fs=9)
            x += w + 8
    d.group(20, 15, 900, 320, "TRAIN_A, time step t (8 windows = 8 lanes, all at the same t)")
    row(55, "forward", [("W_d1", "m", 50), ("W_d2 → p", "m", 75), ("e, q", "v", 45), ("W_u1", "m", 55), ("W_u2", "m", 55),
                        ("W_u3", "m", 55), ("c = s + Δ", "v", 75), ("W_a", "m", 50), ("W_ih", "m", 55), ("W_hh", "m", 55),
                        ("gates", "v", 55)])
    row(103, "", [("W_d1", "m", 55), ("W_d2 → ô", "m", 80), ("W_r1", "m", 55), ("W_r2 → r̂", "m", 80),
                  ("loss: δô, δr̂", "v", 100)])
    row(170, "backward", [("δô, δr̂ (read)", "g", 100), ("W_d2ᵀ", "m", 55), ("W_r2ᵀ", "m", 55), ("W_d1ᵀ", "m", 55),
                          ("W_r1ᵀ", "m", 55), ("γ, δgi, δgh", "v", 95), ("W_ihᵀ", "m", 55), ("W_hhᵀ", "m", 55),
                          ("δc", "v", 45)])
    row(218, "", [("W_u3ᵀ", "m", 55), ("W_u2ᵀ", "m", 55), ("W_u1ᵀ", "m", 55), ("W_d2ᵀ", "m", 55), ("W_d1ᵀ", "m", 55),
                  ("δs_t → step t−1", "v", 120)])
    d.text(470, 298, "Assimilate layers (W_u*, decoder) run only at time steps where some window is visible; "
                     "other lanes are masked.", fs=9)
    d.group(20, 350, 900, 195, "TRAIN_B, each pass (norm, then update)")
    lines = ["for tensor (20):",
             "    for tile (R, C) of the tensor:            (full 16×16 tiles, one at a time)",
             "        clear the bank",
             "        for gradient pair (1 or 2), for record (b, t) that uses it:",
             "            read 2 header words + δ[R] (4 words) + input[C] (4 words);  16 OUTER issues, shift E_g − e_δ − e_in",
             "        drain twice (max, then round to INT16) → norm: Σ g²  |  update: clip, AdamW, write W, OPT",
             "    bias blocks: OUTER with a0 = 1, b = δ[R], one issue per record"]
    for i, l in enumerate(lines):
        d.text(50, 385 + 21 * i, l, fs=10, ha="left", bold=(i == 0))
    d.box(640, 222, 80, 32, "MAC layer", color=MAC, fs=8)
    d.box(728, 222, 85, 32, "vector unit", color=VEC, fs=8)
    d.box(821, 222, 85, 32, "read only", color="gray", fs=8)
    d.save("v3hw_step_order")


def buffers():
    d = D(940, 560)
    d.group(20, 20, 200, 510, "Outside the core")
    d.box(40, 60, 160, 170, "main SRAM", "2 MB, dual-port\nport B: 64 bit", color="gray", fs=10)
    d.box(40, 290, 160, 200, "lane memory", "8 × 1024 × 64 bit (64 KB)\nport L, single-port",
          color="teal", fs=10)
    d.group(250, 20, 670, 510, "WM core")
    d.box(280, 60, 250, 55, "tile buffer (flops)", "2 tiles, 8 Kbit", color="amber", fs=10)
    d.box(280, 135, 250, 55, "record buffer (flops)", "TRAIN_B, 2 entries, 1 Kbit", color="amber", fs=10)
    d.box(280, 210, 250, 55, "exponent file (flops)", "per slot and lane, ≈ 5 Kbit", color="amber", fs=10)
    d.box(620, 60, 280, 120, "MAC engine (H2)", "a: tile buffer or record δ\nb: lane memory or record input", color="coral", fs=10)
    d.box(620, 300, 280, 120, "vector unit (H5)", "max, round, ReLU, gates,\nsums, loss, AdamW", color="purple", fs=10)
    d.arrow([(202, 88), (278, 88)])
    d.arrow([(202, 162), (278, 162)])
    d.arrow([(532, 88), (618, 88)])
    d.arrow([(532, 162), (575, 162), (575, 118), (618, 118)])
    d.arrow([(202, 330), (590, 330), (590, 150), (618, 150)], label="b: 8 lanes × 2 values", lpos=(400, 318))
    d.arrow([(760, 182), (760, 298)], label="drain", lpos=(790, 240))
    d.arrow([(202, 390), (618, 390)], both=True, label="vector slots and 40-bit staging", lpos=(400, 378))
    d.arrow([(618, 310), (560, 310), (560, 285), (120, 285), (120, 232)], label="AdamW: W, OPT rows", lpos=(400, 297))
    d.save("v3hw_buffers")


def _box2(d, x, y, w, h, title, lines, color="gray", fs=10):
    """Box with a title line and several subtitle lines, spaced so they never overlap."""
    d.box(x, y, w, h, "", color=color, fs=fs)
    t, st = C[color][2], C[color][3]
    n = len(lines)
    y0 = y + h / 2 - 8 * n
    d.ax.text(x + w / 2, y0, title, ha="center", va="center", fontsize=fs, color=t, fontweight="bold")
    for k, line in enumerate(lines):
        d.ax.text(x + w / 2, y0 + 17 + 15 * k, line, ha="center", va="center", fontsize=fs - 2, color=st)


def vec_unit():
    d = D(960, 640)
    _box2(d, 20, 50, 180, 95, "pass header", ["op, len, a, b, d, d2,", "bits, sto, acc, k, ke,", "lane_en"])
    _box2(d, 20, 165, 180, 80, "core registers", ["top / emin (MAX),", "T_u, T_n, RNG_CTR"])
    _box2(d, 20, 265, 180, 60, "exponent file", ["ea, eb per lane"], color="amber")
    _box2(d, 20, 420, 180, 95, "results with done", ["top / emin, T_n,", "RNG_CTR; ed, ed2", "→ exponent file"])
    d.group(225, 20, 320, 345, "Pass engine (one control flow)")
    _box2(d, 260, 55, 270, 55, "group address former", ["4 elements: words of a, b, old d, d2"], color="purple", fs=9)
    _box2(d, 260, 130, 270, 55, "read queue (12 slots)", ["1 word / cycle, latency 2, tagged"], color="purple", fs=9)
    _box2(d, 260, 205, 270, 65, "read buffer (2 sets × 12 × 512 bit)", ["operand words; old d / d2 words,", "results merged in place"],
          color="teal", fs=9)
    _box2(d, 260, 290, 130, 60, "reductions", ["MAX, MAXU,", "CODE 1st sweep"], color="purple", fs=9)
    _box2(d, 400, 290, 130, 60, "write queue", ["8 slots,", "we = lane_en"], color="purple", fs=9)
    d.group(575, 20, 365, 345, "8 lanes in step (wm3_vlane)")
    for l in range(4):
        _box2(d, 595, 55 + l * 75, 325, 60, f"lanes {2*l}, {2*l+1}",
              ["select → multiply / table → add → saturate"], color="coral", fs=9)
    _box2(d, 225, 450, 715, 70, "lane memory (port L, outside the core)",
          ["8 banks × 1024 × 64 bit;  words 0–511: vector slots, 4 × 16 bit;  "
           "words 512–1023: staging, 40 bit + own exponent"], color="teal", fs=10)
    d.arrow([(202, 97), (258, 82)])
    d.arrow([(202, 205), (223, 205)])
    d.arrow([(202, 295), (223, 295)])
    d.arrow([(395, 112), (395, 128)])
    d.arrow([(258, 157), (245, 157), (245, 448)], label="l_addr", lpos=(270, 420))
    d.arrow([(395, 448), (395, 272)], label="l_rdata", lpos=(360, 420))
    d.arrow([(480, 352), (480, 448)], label="l_wdata", lpos=(515, 420))
    d.arrow([(532, 237), (593, 237)], label="a, ea, b, eb", lpos=(560, 222))
    d.arrow([(757, 342), (757, 385), (558, 385), (558, 262), (532, 262)], label="d, xd, d2, xd2 (3 cycles later)",
            lpos=(680, 400))
    d.arrow([(300, 352), (300, 395), (110, 395), (110, 418)])
    d.text(480, 560, "A pass: for each group of 4 elements: read words → wait 2 → 4 elements into the lanes, "
                     "results 3 cycles later → write words.", fs=9)
    d.text(480, 582, "CODE runs two sweeps (find T_n, then encode). MAX and MAXU only reduce; they write nothing.", fs=9)
    d.save("v3hw_vec_unit")


def vec_lane():
    d = D(960, 520)
    _box2(d, 20, 60, 160, 75, "a, ea", ["40 bit + exponent", "(16-bit values sign-extended)"], color="teal")
    _box2(d, 20, 155, 160, 60, "b, eb", ["or k, reg_m, a table"], color="teal")
    _box2(d, 20, 240, 160, 95, "pass constants", ["op, bits, sto, k, ke,", "T_u, T_n, ctr,", "er (ROUND target)"])
    d.group(200, 20, 250, 400, "Stage 1: select, multiply")
    _box2(d, 220, 55, 210, 60, "multiplier 18 × 18", ["MUL, MULK, SCALE, MULN16,", "PWL slope × offset"], color="coral", fs=9)
    _box2(d, 220, 130, 210, 50, "tanh table", ["33 points, Q14 (σ uses x / 2)"], color="purple", fs=9)
    _box2(d, 220, 195, 210, 50, "P8 / N16 / LG64 tables", ["log8 decode and encode"], color="purple", fs=9)
    _box2(d, 220, 260, 210, 50, "ARX32 draw", ["ctr + 8·i + lane"], color="purple", fs=9)
    _box2(d, 220, 325, 210, 50, "leading one", ["ENC: position, 6 fraction bits"], color="purple", fs=9)
    d.group(475, 20, 250, 400, "Stage 2: line up, add")
    _box2(d, 495, 55, 210, 65, "sum rules", ["ADD / SUB: coarser grid (H5.2)", "ADDF: finer, capped (G11)"], color="purple", fs=9)
    _box2(d, 495, 135, 210, 50, "round shifter", ["half up, or + random bits"], color="purple", fs=9)
    _box2(d, 495, 200, 210, 50, "result exponent", ["per op: ea + eb, max, fixed …"], color="amber", fs=9)
    _box2(d, 495, 265, 210, 75, "simple ops", ["MASK, RELU, NEG, COPY,", "1 − x, CONST, DEC, CODE"], color="purple", fs=9)
    d.group(750, 20, 190, 400, "Stage 3: saturate")
    _box2(d, 765, 55, 160, 80, "clamp", ["sums: 40 bit", "ROUND: ± (2^(bits−1) − 1)", "TO_Q12: ± 16384"], color="purple", fs=9)
    _box2(d, 765, 150, 160, 50, "ENC finish", ["(L + r5) >> 5"], color="purple", fs=9)
    _box2(d, 765, 230, 160, 80, "out", ["d (40 bit), xd (16 bit)", "d2 (40 bit), xd2 (16 bit)"], color="teal")
    d.arrow([(182, 97), (218, 85)])
    d.arrow([(182, 185), (200, 185), (200, 100), (218, 100)])
    d.arrow([(432, 85), (493, 88)])
    d.arrow([(432, 155), (493, 160)])
    d.arrow([(707, 88), (763, 95)])
    d.arrow([(707, 225), (763, 262)])
    d.arrow([(845, 202), (845, 228)])
    d.text(480, 450, "Registers between the stages; one element enters per cycle, its result leaves 3 cycles later (out_v).",
           fs=9)
    d.text(480, 472, "Formulas: neurons/hw/golden_v3.py; plain-integer form: rtl/v3/scripts/vec_model.py.", fs=9)
    d.save("v3hw_vec_lane")


def vec_timing():
    d = D(960, 330)
    d.text(480, 25, "Overlapped groups (G21 b), steady state, example d = a + b (vector slots, each group's values in one word)",
           fs=10, bold=True)
    x0, cw = 130, 55
    d.text(65, 80, "lanes", fs=9, bold=True)
    d.text(65, 150, "port L", fs=9, bold=True)
    for g, c0 in ((0, 0), (1, 7)):
        name = "group n" if g == 0 else "group n+1"
        _box2(d, x0 + cw * c0, 55, cw * 4 - 4, 50, f"feed 4 ({name})", [], color="coral", fs=9)
        _box2(d, x0 + cw * (c0 + 4), 55, cw * 3 - 4, 50, "last results", [], color="purple", fs=9)
    port = [(0, "W d", "n−1", "teal"), (1, "R a", "n+1", "amber"), (2, "R b", "n+1", "amber"), (3, "R d", "n+1", "amber"),
            (7, "W d", "n", "teal"), (8, "R a", "n+2", "amber"), (9, "R b", "n+2", "amber"), (10, "R d", "n+2", "amber")]
    for c, a, b, col in port:
        _box2(d, x0 + cw * c, 125, cw - 4, 50, a, [b], color=col, fs=9)
    for c in range(14):
        d.text(x0 + cw * c + cw / 2 - 2, 192, str(c), fs=8)
    d.text(480, 222, "7 cycles per group of 4 values while port L needs fewer than 7 accesses (measured average: 2.3 cycles "
                     "per value).", fs=9)
    d.text(480, 244, "Port L takes one access per cycle, writes first: the last group's writes, then the next group's reads "
                     "into the second read set.", fs=9)
    d.text(480, 266, "Staging operands take one read per element (4 per group), so ADD / ADDF on staging are port-bound "
                     "(up to 12 accesses per group).", fs=9)
    d.text(480, 288, "A vector destination word shared by two groups (unaligned slot) is taken from the last group's merged "
                     "copy.", fs=9)
    d.save("v3hw_vec_timing")

def scalar_unit():
    d = D(960, 560)
    _box2(d, 20, 50, 180, 80, "vector unit", ["SQSUM: one unit's", "sum of squares S, 2e"], color="purple")
    _box2(d, 20, 150, 180, 80, "sequencer", ["command, tensor, unit,", "CLIP register"])
    _box2(d, 20, 250, 180, 80, "exponent file", ["e_delta, e_input", "per lane (EGMAX)"], color="amber")
    d.group(225, 20, 715, 360, "Scalar unit (wm3_scalar)")
    _box2(d, 250, 55, 200, 60, "NPUT", ["S, 2e → word 896 + u/8,", "bank u mod 8"], color="purple", fs=9)
    _box2(d, 250, 135, 200, 75, "E_g registers (20)", ["EGMAX: max over enabled", "lanes of e_delta + e_input"],
          color="amber", fs=9)
    _box2(d, 250, 230, 200, 75, "E_T registers (20)", ["ETMAX: max of the", "stored unit exponents"], color="amber", fs=9)
    _box2(d, 480, 55, 200, 75, "sweep 1: E_c", ["max over nonzero S", "of (E + bitlen S) − 47"], color="purple", fs=9)
    _box2(d, 480, 150, 200, 75, "sweep 2: tot", ["S lined up on E_c", "(8 per cycle), ≤ 57 bits"], color="purple", fs=9)
    _box2(d, 480, 245, 200, 75, "square root", ["R = isqrt(tot · 2^32)", "1 bit / cycle, 48 cycles"], color="coral", fs=9)
    _box2(d, 710, 55, 210, 75, "GNORM", ["‖g‖ = R · 2^(E_c/2 − 16)", "→ SF16"], color="teal", fs=9)
    _box2(d, 710, 150, 210, 75, "division", ["Q = CLIP_M · 2^64 / R", "1 bit / cycle, 80 cycles"], color="coral", fs=9)
    _box2(d, 710, 245, 210, 75, "c", ["min(1, CLIP / ‖g‖) → SF16", "(register C)"], color="teal", fs=9)
    _box2(d, 225, 440, 715, 60, "lane memory (port L): words 896–1023 hold the 802 unit sums",
          ["one word per 8 units: bits 0–39 S, bits 40–55 its exponent 2e"], color="teal", fs=10)
    d.arrow([(202, 90), (248, 85)])
    d.arrow([(202, 290), (248, 175)])
    d.arrow([(202, 190), (223, 190)])
    d.arrow([(350, 117), (350, 125), (238, 125), (238, 438)], label="write", lpos=(212, 400))
    d.arrow([(580, 438), (580, 400), (465, 400), (465, 90), (478, 90)], label="read twice", lpos=(520, 412))
    d.arrow([(465, 187), (478, 187)])
    d.arrow([(580, 132), (580, 148)])
    d.arrow([(580, 227), (580, 243)])
    d.arrow([(682, 282), (695, 282), (695, 92), (708, 92)])
    d.arrow([(815, 132), (815, 148)])
    d.arrow([(815, 227), (815, 243)])
    d.text(480, 530, "CLIP of TRAIN_B (802 units): 342 cycles. NPUT, EGMAX, ETMAX: 1 cycle each.", fs=9)
    d.save("v3hw_scalar_unit")

def agen():
    d = D(960, 520)
    _box2(d, 20, 60, 170, 80, "sequencer (H9)", ["job: tensor, field,", "unit, slot, enables"])
    _box2(d, 20, 170, 170, 80, "layout header", ["wm3_layout.vh: shapes,", "field descr., pairs"], color="amber")
    _box2(d, 20, 280, 170, 70, "region bases", ["W, OPT, SCR_ACT, SCR_δ,", "TRAIN_IN, IO, REF"])
    d.group(215, 20, 520, 400, "Address generators (src/agen)")
    _box2(d, 240, 55, 220, 70, "wm3_ag_tile  (P1, P2)", ["MATVEC: E_T, bias, tiles", "row- or column-block order"],
          color="purple", fs=9)
    _box2(d, 240, 140, 220, 70, "wm3_ag_field  (P3)", ["LOAD / STORE: per lane", "exponent entry + words"],
          color="purple", fs=9)
    _box2(d, 240, 225, 220, 80, "wm3_ag_grad  (P4)", ["GRADUNIT: E_g; per b, t: header", "(reads v_t back), δ[R], input[C]"],
          color="coral", fs=9)
    _box2(d, 240, 320, 220, 80, "wm3_ag_unit  (P5)", ["UNITIO: W, m, √v code", "and their entries"], color="purple", fs=9)
    _box2(d, 490, 225, 220, 80, "wm3_ag_ucnt", ["TRAIN_B unit counter", "u → (tensor, R, C)"], color="amber", fs=9)
    _box2(d, 490, 55, 220, 150, "one access per cycle", ["kind (word / entry / header)", "addr (port B), we, be",
          "lane-memory word, bank", "taken when the consumer", "is ready (adv)"], color="gray", fs=9)
    _box2(d, 760, 60, 180, 80, "port B", ["2 MB SRAM, 64 bit", "latency 2"], color="teal")
    _box2(d, 760, 170, 180, 80, "port L", ["lane memory, 8 banks", "(field and unit I/O)"], color="teal")
    _box2(d, 490, 320, 220, 80, "UNITIO gather buffer", ["8 W words / 4 m words", "↔ 1 word in each bank"],
          color="teal", fs=9)
    d.arrow([(192, 100), (238, 100)])
    d.arrow([(192, 210), (213, 210)])
    d.arrow([(192, 315), (213, 315)])
    d.arrow([(462, 90), (488, 90)])
    d.arrow([(462, 175), (488, 175)])
    d.arrow([(488, 285), (462, 285)])
    d.arrow([(462, 375), (488, 375)])
    d.arrow([(712, 100), (758, 100)])
    d.arrow([(712, 190), (758, 210)])
    d.arrow([(712, 360), (850, 360), (850, 252)])
    d.arrow([(462, 245), (476, 245), (476, 190), (488, 190)])
    d.arrow([(462, 335), (476, 335), (476, 245)])
    d.text(480, 470, "Port-L addresses of the vector and scalar passes (P6) are generated inside wm3_vec / wm3_scalar.", fs=9)
    d.save("v3hw_agen")

def seq():
    d = D(960, 520)
    _box2(d, 20, 60, 170, 90, "host (AXI4-Lite)", ["CMD, STATUS, ERR,", "bases, SF16 scalars,", "RNG_CTR, irq"])
    _box2(d, 215, 60, 190, 90, "wm3_regs", ["register map (spec §8)", "start / E_BUSY / E_OPC", "CYCLES, TRAIN_STEP"],
          color="amber", fs=9)
    d.group(430, 20, 510, 400, "Step sequencer (wm3_seq)")
    _box2(d, 455, 55, 200, 80, "step table (ROM)", ["448 entries x 146 bit", "constant logic"], color="amber", fs=9)
    _box2(d, 455, 150, 200, 90, "pc + one loop", ["FETCH → EXEC → WAIT", "LOOP / ENDLOOP:", "counter, variable t / i / u"],
          color="purple", fs=9)
    _box2(d, 455, 255, 200, 70, "flags", ["v, first per lane", "(from header words)"], color="coral", fs=9)
    _box2(d, 455, 340, 200, 60, "lane enables", ["lanes on & condition"], color="coral", fs=9)
    _box2(d, 690, 55, 225, 80, "exponent file", ["15 entries x 8 lanes x 16 bit", "read: a, b, d, d2"], color="teal", fs=9)
    _box2(d, 690, 150, 225, 70, "MAX registers", ["top, emin (vector unit)"], color="teal", fs=9)
    _box2(d, 690, 235, 225, 70, "SF16 register mux", ["K_OBS, K_REW, CLIP,", "ALPHA, LRWD, C"], color="teal", fs=9)
    _box2(d, 690, 320, 225, 80, "job port", ["job_start, entry, var,", "lane_en  →  job_done"], color="gray", fs=9)
    d.arrow([(192, 105), (213, 105)])
    d.arrow([(407, 105), (453, 190)], label="start", lpos=(415, 160))
    d.arrow([(555, 137), (555, 148)])
    d.arrow([(555, 242), (555, 253)])
    d.arrow([(555, 327), (555, 338)])
    d.arrow([(657, 370), (688, 370)])
    d.arrow([(657, 195), (688, 360)])
    d.text(480, 470, "Blocks (MAC side, vector unit, scalar unit, record transfers) run each job and report done; "
           "they write result exponents and header words back.", fs=9)
    d.save("v3hw_seq")

def core_top():
    d = D(960, 600)
    _box2(d, 20, 40, 170, 80, "wm3_regs", ["AXI4-Lite, spec §8", "CMD, bases, SF16"], color="amber", fs=9)
    _box2(d, 20, 140, 170, 100, "wm3_seq", ["step table walk", "exponent file, flags,", "lane enables, MAX regs"],
          color="amber", fs=9)
    _box2(d, 20, 260, 170, 70, "unit counter", ["wm3_ag_ucnt:", "u → (tensor, R, C)"], color="amber", fs=9)
    d.group(215, 20, 500, 480, "wm3_core: one job at a time")
    d.text(340, 52, "job controllers", fs=9)
    _box2(d, 235, 65, 210, 70, "wm3_jx_fld", ["LOAD, STORE, ZERO,", "E_g / E_T store"], color="purple", fs=9)
    _box2(d, 235, 150, 210, 70, "wm3_jx_mv", ["MATVEC: 2-tile buffer,", "issue, drain to staging"], color="purple", fs=9)
    _box2(d, 235, 235, 210, 70, "wm3_jx_gu", ["GRADUNIT: record buffer,", "OUTER issues, 2 drains"], color="coral", fs=9)
    _box2(d, 235, 320, 210, 70, "wm3_jx_ui", ["UNITIO: 512-bit gather", "buffer, unit top T"], color="purple", fs=9)
    d.text(590, 52, "compute blocks", fs=9)
    _box2(d, 480, 150, 210, 70, "wm3_mac", ["16 multipliers,", "DOT or OUTER"], color="teal", fs=9)
    _box2(d, 480, 245, 210, 70, "wm3_vec", ["VPASS, NORMACC (SQSUM)", "8 lanes x 3 stages"], color="teal", fs=9)
    _box2(d, 480, 335, 210, 70, "wm3_scalar", ["EGMAX, NPUT, CLIP,", "ETMAX, E_g / E_T"], color="teal", fs=9)
    _box2(d, 235, 415, 455, 60, "port multiplexers", ["port B and port L follow the running job's block"],
          color="gray", fs=9)
    _box2(d, 760, 120, 180, 80, "port B", ["SRAM 64 bit,", "latency 2"], color="gray")
    _box2(d, 760, 330, 180, 80, "port L", ["lane memory 8 x 64 bit,", "latency 2"], color="gray")
    d.arrow([(105, 122), (105, 138)])
    d.arrow([(105, 242), (105, 258)])
    d.arrow([(192, 190), (233, 190)], label="job", lpos=(212, 178))
    d.arrow([(447, 185), (478, 185)])
    d.arrow([(447, 270), (478, 190)])
    d.arrow([(692, 445), (720, 445), (720, 160), (758, 160)])
    d.arrow([(692, 445), (720, 445), (720, 370), (758, 370)])
    d.text(480, 530, "Each controller drives the ports only while its job runs.", fs=9)
    d.text(480, 552, "Results go back to the exponent file, the flags (header words) and the registers (C, GNORM, RNG_CTR).",
           fs=9)
    d.save("v3hw_core")


if __name__ == "__main__":
    for f in (system, filter_step, infer_seq, window, train, bptt, schedule, memory, core, mac_modes, workload, mac_engine, mac_mapping, layer_loop, step_order, buffers, vec_unit, vec_lane, vec_timing, scalar_unit, agen, seq, core_top):
        f()
    print("ok")
