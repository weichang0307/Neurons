#!/usr/bin/env python3
"""Diagrams for wm_chip_architecture_guide.md. Run: python3 docs/hw/img/make_diagrams.py
Writes <name>.svg (used by the guide) and <name>.png (preview) next to this file."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).parent
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["svg.fonttype"] = "none"

C = {  # fill, stroke, title, subtitle
    "purple": ("#EEEDFE", "#534AB7", "#3C3489", "#534AB7"),
    "teal": ("#E1F5EE", "#0F6E56", "#085041", "#0F6E56"),
    "gray": ("#F1EFE8", "#5F5E5A", "#2C2C2A", "#5F5E5A"),
    "coral": ("#FAECE7", "#993C1D", "#712B13", "#993C1D"),
    "amber": ("#FAEEDA", "#854F0B", "#633806", "#854F0B"),
}
LINE = "#5F5E5A"


class D:
    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")

    def box(self, x, y, w, h, title, sub=None, color="gray", fs=11, bold=True, r=7):
        f, s, t, st = C[color]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=f, ec=s, lw=0.9))
        cy = y + h / 2
        if sub:
            self.ax.text(x + w / 2, cy - 8, title, ha="center", va="center", fontsize=fs, color=t,
                         fontweight="bold" if bold else "normal")
            self.ax.text(x + w / 2, cy + 10, sub, ha="center", va="center", fontsize=fs - 2, color=st)
        else:
            self.ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=fs, color=t,
                         fontweight="bold" if bold else "normal")

    def group(self, x, y, w, h, label):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                                         fc="none", ec="#888780", lw=0.8, ls=(0, (4, 3))))
        self.ax.text(x + 14, y + 16, label, ha="left", va="center", fontsize=11, color="#2C2C2A", fontweight="bold")

    def arrow(self, pts, both=False, color=LINE, label=None, lpos=None, ls="-"):
        for i in range(len(pts) - 1):
            last = i == len(pts) - 2
            first = i == 0
            style = "-"
            if last and both and first:
                style = "<|-|>"
            elif last:
                style = "-|>"
            elif first and both:
                style = "<|-"
            self.ax.add_patch(FancyArrowPatch(pts[i], pts[i + 1], arrowstyle=style, mutation_scale=11,
                                              color=color, lw=1.1, shrinkA=0, shrinkB=0, ls=ls))
        if label:
            x, y = lpos
            self.ax.text(x, y, label, ha="center", va="center", fontsize=9, color="#5F5E5A")

    def text(self, x, y, s, fs=9, color="#5F5E5A", ha="center", bold=False):
        self.ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, fontweight="bold" if bold else "normal")

    def save(self, name):
        for ext in ("svg", "png"):
            self.fig.savefig(OUT / f"{name}.{ext}", dpi=150 if ext == "png" else 100, facecolor="white")
        plt.close(self.fig)


def system_context():
    d = D(760, 480)
    d.group(20, 20, 720, 340, "SoC")
    d.box(50, 60, 170, 56, "Host memory", "replay buffer")
    d.box(50, 170, 170, 56, "Host CPU", "episodes, conversion")
    d.arrow([(135, 118), (135, 168)], both=True)
    d.group(290, 50, 420, 290, "WM macro")
    d.box(320, 90, 170, 50, "AXI4-Lite slave", color="purple")
    d.box(510, 90, 170, 50, "Command FSM", color="purple")
    d.box(320, 170, 360, 50, "Microcode sequencer + datapath", color="purple")
    d.box(320, 250, 360, 50, "SRAM banks, ≈1.4 MB", color="teal")
    d.arrow([(222, 182), (300, 182), (300, 115), (318, 115)], both=True)
    d.text(258, 170, "AXI4-Lite")
    d.arrow([(492, 115), (508, 115)])
    d.arrow([(595, 142), (595, 168)])
    d.arrow([(500, 222), (500, 248)], both=True)
    d.arrow([(318, 208), (222, 208)], color="#993C1D")
    d.text(262, 220, "irq", color="#993C1D")
    d.box(250, 410, 260, 50, "Robot / environment", color="amber")
    d.arrow([(248, 422), (200, 422), (200, 228)])
    d.text(224, 410, "sensors")
    d.arrow([(110, 228), (110, 448), (248, 448)])
    d.text(178, 461, "actuators")
    d.save("system_context")


def session_flow():
    d = D(760, 230)
    d.box(20, 60, 150, 60, "Boot", "microcode, weights")
    d.box(200, 60, 150, 60, "Seed episodes", "random actions")
    d.box(380, 60, 160, 60, "Episode", "250 control steps", color="purple")
    d.box(580, 60, 160, 60, "Training pause", "125 × TRAIN, ≈1.8 s", color="teal")
    d.arrow([(172, 90), (198, 90)])
    d.arrow([(352, 90), (378, 90)])
    d.arrow([(542, 82), (578, 82)])
    d.arrow([(578, 100), (542, 100)])
    d.text(560, 50, "repeat")
    d.text(275, 140, "then LOAD normalizer")
    d.text(460, 140, "step = observe, plan, commit", fs=8)
    d.text(380, 200, "The world model is frozen while acting and learns only in the pause.", fs=10)
    d.save("session_flow")


def top_level():
    d = D(760, 610)
    d.box(120, 20, 220, 50, "AXI4-Lite slave", "registers, FIFOs")
    d.box(420, 20, 220, 50, "Command FSM", "decode, busy, error")
    d.arrow([(342, 45), (418, 45)])
    d.box(420, 100, 220, 50, "Microcode sequencer", "4K × 64-bit programs")
    d.arrow([(530, 72), (530, 98)])
    d.arrow([(640, 45), (700, 45)], color="#993C1D")
    d.text(720, 45, "irq", color="#993C1D")
    d.group(20, 180, 720, 220, "Datapath, 200 MHz")
    d.box(40, 215, 210, 56, "Matrix engine", "16 × 8 INT16 MACs", color="purple")
    d.box(275, 215, 210, 56, "Requant unit", "block-FP rounding", color="purple")
    d.box(510, 215, 210, 56, "Elementwise unit", "GRU, ReLU, LUTs", color="purple")
    d.arrow([(252, 243), (273, 243)])
    d.arrow([(487, 243), (508, 243)])
    d.box(40, 300, 155, 56, "RNG", "ARX + hash32", color="purple")
    d.box(215, 300, 155, 56, "Planner unit", "top-E, softmax, refit", color="purple")
    d.box(390, 300, 155, 56, "Optimizer", "AdamW, 16 / cycle", color="purple")
    d.box(565, 300, 155, 56, "Scalar SFU", "isqrt, divide", color="purple")
    d.arrow([(530, 152), (530, 178)])
    d.arrow([(230, 72), (230, 178)])
    d.text(240, 125, "payloads", ha="left")
    d.group(20, 430, 720, 160, "SRAM, ≈1.4 MB")
    banks = [("Weights", "385 KB"), ("Momentum", "192 KB"), ("√v code", "192 KB"), ("Grad buffer", "387 KB"),
             ("Checkpoints", "96 KB"), ("Activations", "63 KB"), ("Train stage", "36 KB"), ("V tgt, misc", "71 KB")]
    for i, (t, s) in enumerate(banks):
        x = 40 + (i % 4) * 172
        y = 462 + (i // 4) * 62
        d.box(x, y, 160, 52, t, s, color="teal")
    d.arrow([(380, 402), (380, 428)], both=True)
    d.save("top_level")


def command_fsm():
    d = D(760, 325)
    d.box(40, 15, 130, 40, "Reset", bold=True)
    d.arrow([(105, 57), (105, 83)])
    d.box(40, 85, 130, 56, "Idle", "wait for CMD", color="purple")
    d.box(215, 85, 130, 56, "Decode", "opcode, length", color="purple")
    d.box(390, 85, 130, 56, "Receive", "payload → SRAM", color="purple")
    d.box(565, 85, 150, 56, "Execute", "run program", color="teal")
    d.arrow([(172, 113), (213, 113)])
    d.arrow([(347, 113), (388, 113)])
    d.arrow([(522, 113), (563, 113)])
    d.arrow([(640, 143), (640, 193)])
    d.box(565, 195, 150, 56, "Send result", "→ FIFO out", color="purple")
    d.box(390, 195, 130, 56, "Done", "raise irq", color="purple")
    d.arrow([(563, 223), (522, 223)])
    d.box(215, 195, 130, 56, "Error", "status code", color="coral")
    d.arrow([(280, 143), (280, 193)], label="bad opcode", lpos=(330, 168))
    d.arrow([(455, 253), (455, 280), (20, 280), (20, 113), (38, 113)])
    d.arrow([(280, 253), (280, 280)])
    d.text(240, 292, "back to idle")
    d.text(380, 312, "Receive / Send are skipped when a command has no payload / result", fs=8)
    d.save("command_fsm")


def matrix_engine():
    d = D(760, 420)
    x0, y0, cw, ch = 230, 110, 42, 15
    for r in range(16):
        for c in range(8):
            d.box(x0 + c * cw, y0 + r * ch, cw - 6, ch - 4, "", color="purple", r=2)
    d.box(40, y0 - 2, 150, ch * 16, "Weight SRAM", "16 weights / cycle", color="teal")
    for r in range(0, 16, 3):
        d.arrow([(192, y0 + r * ch + 5), (226, y0 + r * ch + 5)])
    d.box(x0 - 3, 30, cw * 8, 50, "Activations, broadcast", "8 lanes: trajectories or windows", color="gray")
    for c in range(8):
        d.arrow([(x0 + c * cw + 18, 82), (x0 + c * cw + 18, 106)])
    d.box(x0 - 3, y0 + 16 * ch + 20, cw * 8, 40, "40-bit accumulators → requant unit", color="gray", fs=10,
          bold=False)
    d.arrow([(x0 + cw * 4 - 3, y0 + 16 * ch + 2), (x0 + cw * 4 - 3, y0 + 16 * ch + 18)])
    d.text(590, 150, "16 × 8 = 128 MACs", fs=11, color="#3C3489", bold=True, ha="left")
    d.text(590, 175, "INT16 × INT16", ha="left")
    d.text(590, 205, "each weight read", ha="left")
    d.text(590, 220, "is used by 8 lanes", ha="left")
    d.text(590, 260, "modes:", ha="left", bold=True)
    d.text(590, 278, "F  y = W·x", ha="left")
    d.text(590, 296, "B  δx = Wᵀ·δy", ha="left")
    d.text(590, 314, "G  ΔW += Σ δ ⊗ x", ha="left")
    d.save("matrix_engine")


def memory_bar():
    d = D(760, 230)
    banks = [("Weights", 385, "purple"), ("Momentum", 192, "purple"), ("√v code", 192, "purple"),
             ("Grad buffer", 387, "coral"), ("Checkpoints", 96, "teal"), ("Activations", 63, "teal"),
             ("Train stage", 36, "gray"), ("Misc", 71, "gray")]
    tot = sum(b[1] for b in banks)
    x, W = 20, 720
    small = 0
    for name, kb, col in banks:
        w = W * kb / tot
        f, s_, t, _ = C[col]
        d.ax.add_patch(FancyBboxPatch((x, 50), w - 2, 60, boxstyle="round,pad=0,rounding_size=3", fc=f, ec=s_, lw=0.8))
        if w > 90:
            d.text(x + w / 2, 70, name, fs=9, color=t, bold=True)
            d.text(x + w / 2, 92, f"{kb} KB", fs=9, color=t)
        else:
            d.text(x + w / 2, 80, f"{kb}", fs=8, color=t)
        x += w
    d.text(380, 25, f"On-chip SRAM ≈ {tot / 1024:.2f} MB", fs=11, color="#2C2C2A", bold=True)
    d.text(380, 135, "small banks, left to right: checkpoints 96 · activations 63 · train stage 36 · misc 71 (KB)", fs=9)
    d.text(380, 175, "purple: weights + AdamW state   coral: gradient buffer   teal: training activations   gray: IO, misc",
           fs=9)
    d.text(380, 200, "Per trained weight: 16-bit W + 8-bit m + 8-bit √v code + 16-bit gradient = 6 bytes", fs=9)
    d.save("memory_bar")


# ---------------------------------------------------------------- command diagrams
# amber = host data in / out, purple = compute, teal = chip state / SRAM


def legend(d, y):
    for i, (c, t) in enumerate([("amber", "host data in / out"), ("purple", "compute"), ("teal", "chip state")]):
        d.box(200 + i * 150, y, 14, 14, "", color=c, r=2)
        d.text(220 + i * 150, y + 7, t, ha="left")


def cmd_observe():
    d = D(760, 300)
    d.text(20, 20, "OBSERVE(o): correct the belief x with a sensor reading", fs=12, color="#2C2C2A", ha="left", bold=True)
    d.box(20, 60, 110, 50, "o", "15 sensors", color="amber")
    d.box(160, 60, 130, 50, "Normalize", "õ = (o − μ) / σ", color="purple")
    d.box(330, 60, 130, 50, "Error", "e = õ − ô", color="purple")
    d.box(490, 60, 130, 50, "Update MLP", "upd([x, õ, e, 1])", color="purple")
    d.box(650, 60, 90, 50, "x += Δ", color="purple")
    d.box(160, 170, 130, 50, "Belief x", "128 × 16-bit", color="teal")
    d.box(330, 170, 130, 50, "Decoder", "ô = predict(x)", color="purple")
    d.arrow([(132, 85), (158, 85)])
    d.arrow([(292, 85), (328, 85)])
    d.arrow([(462, 85), (488, 85)])
    d.arrow([(622, 85), (648, 85)])
    d.arrow([(292, 195), (328, 195)])
    d.arrow([(395, 168), (395, 112)])
    d.arrow([(225, 168), (225, 140), (540, 140), (540, 112)])
    d.arrow([(695, 112), (695, 245), (225, 245), (225, 222)])
    d.text(460, 257, "x is overwritten in place; nothing is returned", fs=9)
    legend(d, 278)
    d.save("cmd_observe")


def cmd_commit():
    d = D(760, 250)
    d.text(20, 20, "COMMIT(a): advance the belief x with the executed action", fs=12, color="#2C2C2A", ha="left", bold=True)
    d.box(20, 60, 110, 50, "a", "6 × Q14", color="amber")
    d.box(160, 60, 150, 50, "Action layer", "u = ReLU(W_a ã + b)", color="purple")
    d.box(340, 60, 170, 50, "GRU gates", "r, z, n", color="purple")
    d.box(540, 60, 200, 50, "Blend", "x ← (1 − z) ⊙ n + z ⊙ x", color="purple")
    d.box(340, 160, 170, 50, "Belief x", "128 × 16-bit", color="teal")
    d.arrow([(132, 85), (158, 85)])
    d.arrow([(312, 85), (338, 85)])
    d.arrow([(512, 85), (538, 85)])
    d.arrow([(425, 158), (425, 112)])
    d.arrow([(640, 112), (640, 185), (512, 185)])
    legend(d, 228)
    d.save("cmd_commit")


def cmd_plan():
    d = D(760, 470)
    d.text(20, 20, "PLAN(mode, N): choose an action by MPPI in imagination", fs=12, color="#2C2C2A", ha="left", bold=True)
    d.box(20, 55, 150, 50, "Plan mean, std", "shifted one step", color="teal")
    d.box(20, 140, 150, 50, "Belief x", "start of every rollout", color="teal")
    d.group(200, 45, 540, 290, "3 iterations")
    d.group(220, 80, 330, 170, "N / 8 batches of 8 lanes")
    d.box(240, 115, 130, 50, "Sample", "mean + std · noise", color="purple")
    d.box(395, 115, 140, 50, "Rollout, H = 8", "evolve + reward", color="purple")
    d.box(395, 185, 140, 50, "Horizon value", "R += γᴴ · V(x)", color="purple")
    d.box(580, 115, 140, 50, "Top-E list", "best returns", color="purple")
    d.box(580, 255, 140, 50, "Refit", "softmax → mean, std", color="purple")
    d.text(305, 190, "RNG stream 1", fs=8)
    d.arrow([(172, 80), (205, 80), (205, 140), (238, 140)])
    d.arrow([(172, 165), (380, 165), (380, 150), (393, 150)])
    d.arrow([(372, 140), (393, 140)])
    d.arrow([(465, 167), (465, 183)])
    d.arrow([(537, 210), (560, 210), (560, 140), (578, 140)])
    d.arrow([(650, 167), (650, 253)])
    d.arrow([(578, 280), (305, 280), (305, 167)])
    d.text(440, 292, "next iteration", fs=8)
    d.box(350, 370, 170, 50, "Pick", "eval: mean[0] · train: elite", color="purple")
    d.box(580, 370, 140, 50, "Action a", "→ output FIFO", color="amber")
    d.arrow([(650, 307), (650, 330), (435, 330), (435, 368)])
    d.arrow([(522, 395), (578, 395)])
    d.text(435, 432, "RNG stream 2 (training)", fs=8)
    d.text(20, 395, "≈8 ms at N = 64", fs=9, ha="left")
    d.text(20, 412, "≈17 ms at N = 128", fs=9, ha="left")
    legend(d, 448)
    d.save("cmd_plan")


def cmd_train():
    d = D(760, 380)
    d.text(20, 20, "TRAIN(slot, b0): one learning update on 8 windows × 49 steps", fs=12, color="#2C2C2A", ha="left",
           bold=True)
    d.box(20, 55, 130, 56, "Stage slot", "batch from host", color="amber")
    d.box(180, 55, 170, 56, "Forward, 48 steps", "assimilate + evolve", color="purple")
    d.box(380, 55, 150, 56, "Losses", "obs + reward", color="purple")
    d.box(560, 55, 180, 56, "Backward, 48 steps", "recompute, Wᵀδ, ΔW", color="purple")
    d.box(180, 150, 170, 50, "Checkpoints", "x at every step", color="teal")
    d.box(560, 150, 180, 50, "Gradient buffer", "387 KB", color="teal")
    d.arrow([(152, 83), (178, 83)])
    d.arrow([(352, 83), (378, 83)])
    d.arrow([(532, 83), (558, 83)])
    d.arrow([(265, 113), (265, 148)])
    d.arrow([(352, 175), (450, 175), (450, 130), (600, 130), (600, 113)])
    d.text(400, 165, "reload", fs=8)
    d.arrow([(650, 113), (650, 148)])
    d.box(20, 245, 150, 56, "V head", "216 pairs, own grads", color="purple")
    d.box(195, 245, 120, 56, "Clip", "norm ≤ 1 / 10", color="purple")
    d.box(340, 245, 120, 56, "AdamW", "m, √v, W", color="purple")
    d.box(485, 245, 120, 56, "V target", "EMA", color="purple")
    d.box(630, 245, 110, 56, "Normalizer", "every 20", color="purple")
    d.arrow([(650, 202), (650, 225), (95, 225), (95, 243)])
    d.arrow([(172, 273), (193, 273)])
    d.arrow([(317, 273), (338, 273)])
    d.arrow([(462, 273), (483, 273)])
    d.arrow([(607, 273), (628, 273)])
    d.box(270, 320, 260, 40, "3 losses (Q16) → output FIFO", color="amber", fs=10, bold=False)
    d.text(20, 340, "≈15 ms per update", fs=9, ha="left")
    d.save("cmd_train")


def cmd_imagine():
    d = D(760, 300)
    d.text(20, 20, "IMAGINE(n, H): roll out host-given actions, without touching the live belief", fs=12,
           color="#2C2C2A", ha="left", bold=True)
    d.box(20, 55, 150, 50, "Start latents", "payload or live x", color="amber")
    d.box(20, 140, 150, 50, "Actions", "[n][H][6]", color="amber")
    d.group(200, 45, 360, 175, "for h = 0 … H−1 (n ≤ 8 lanes)")
    d.box(220, 90, 150, 50, "evolve(x, a_h)", "action layer + GRU", color="purple")
    d.box(395, 90, 145, 50, "Heads", "r̂ = reward(x), V(x)", color="purple")
    d.arrow([(172, 80), (190, 80), (190, 105), (218, 105)])
    d.arrow([(172, 165), (190, 165), (190, 125), (218, 125)])
    d.arrow([(372, 115), (393, 115)])
    d.arrow([(295, 142), (295, 180), (250, 180), (250, 142)])
    d.text(330, 193, "x carried to next step", fs=8)
    d.box(590, 70, 150, 50, "Per step", "r̂, V (Q16)", color="amber")
    d.box(590, 150, 150, 50, "Latents", "if RET_LATENTS", color="amber")
    d.arrow([(542, 105), (588, 95)])
    d.arrow([(542, 125), (565, 125), (565, 175), (588, 175)])
    d.text(380, 245, "≈40 µs per step for 8 lanes · live x and plan unchanged · V in per-step reward units", fs=9)
    legend(d, 272)
    d.save("cmd_imagine")


def cmd_encode():
    d = D(760, 300)
    d.text(20, 20, "ENCODE(slot, T): re-filter a stored batch with the current model", fs=12, color="#2C2C2A",
           ha="left", bold=True)
    d.box(20, 55, 150, 50, "Stage slot", "8 windows", color="amber")
    d.box(20, 140, 150, 50, "Start x", "zero or live x", color="teal")
    d.group(200, 45, 360, 175, "for t = 0 … T−1 (8 lanes)")
    d.box(220, 90, 150, 50, "Assimilate", "o_t, all visible", color="purple")
    d.box(395, 90, 145, 50, "Evolve", "a_t, + heads if asked", color="purple")
    d.arrow([(172, 80), (190, 80), (190, 105), (218, 105)])
    d.arrow([(172, 165), (190, 165), (190, 125), (218, 125)])
    d.arrow([(372, 115), (393, 115)])
    d.arrow([(467, 142), (467, 180), (295, 180), (295, 142)])
    d.text(380, 193, "x carried to next step", fs=8)
    d.box(590, 70, 150, 50, "Latents z_t", "[8][T] × 260 B", color="amber")
    d.box(590, 150, 150, 50, "r̂, V", "if RET_HEADS", color="amber")
    d.arrow([(295, 88), (295, 74), (570, 74), (570, 90), (588, 90)])
    d.text(520, 66, "z_t", fs=8)
    d.arrow([(542, 125), (565, 125), (565, 175), (588, 175)])
    d.text(380, 245, "≈3.7 ms for 8 × 49 · no state change · discard the first ~16 steps (burn-in)", fs=9)
    legend(d, 272)
    d.save("cmd_encode")


def cmd_sequence():
    d = D(760, 330)
    d.text(20, 20, "Command sequence: one control step, then the training pause", fs=12, color="#2C2C2A", ha="left",
           bold=True)
    d.text(20, 80, "Host", fs=11, color="#2C2C2A", ha="left", bold=True)
    d.text(20, 160, "Chip", fs=11, color="#2C2C2A", ha="left", bold=True)
    d.ax.plot([70, 740], [80, 80], color="#B4B2A9", lw=0.8)
    d.ax.plot([70, 740], [160, 160], color="#B4B2A9", lw=0.8)
    # acting step
    d.box(80, 140, 60, 40, "OBS", color="purple", fs=9)
    d.box(145, 140, 150, 40, "PLAN ≈ 8 ms", color="purple", fs=9)
    d.box(300, 60, 90, 40, "motors", color="amber", fs=9)
    d.box(390, 140, 75, 40, "COMMIT", color="purple", fs=9)
    d.arrow([(85, 85), (95, 137)])
    d.arrow([(280, 137), (300, 100)])
    d.text(110, 105, "o", fs=8)
    d.text(300, 118, "a", fs=8)
    d.arrow([(390, 100), (410, 137)])
    d.ax.plot([80, 455], [210, 210], color="#534AB7", lw=0.8)
    d.text(267, 222, "one control step, 50 ms (20 Hz) · repeat 250 ×", fs=8)
    # training pause
    d.box(480, 60, 70, 40, "LOAD 0", color="amber", fs=8)
    d.box(555, 140, 85, 40, "TRAIN 0", color="teal", fs=9)
    d.box(565, 60, 70, 40, "LOAD 1", color="amber", fs=8)
    d.box(645, 140, 85, 40, "TRAIN 1", color="teal", fs=9)
    d.arrow([(515, 102), (560, 137)])
    d.arrow([(600, 102), (650, 137)])
    d.ax.plot([480, 735], [210, 210], color="#0F6E56", lw=0.8)
    d.text(607, 222, "training pause · 125 updates ≈ 1.8 s", fs=8)
    d.text(380, 265, "LOAD_BATCH into the free slot is the one command accepted while the chip is busy,", fs=9)
    d.text(380, 283, "so the next batch uploads while the current one trains.", fs=9)
    d.text(380, 310, "OBS = OBSERVE, LOAD = LOAD_BATCH", fs=8)
    d.save("cmd_sequence")


# ---------------------------------------------------------------- world model


def world_model():
    d = D(800, 560)
    d.text(20, 20, "The world model: one time step", fs=12, color="#2C2C2A", ha="left", bold=True)
    d.group(155, 45, 320, 395, "1. Assimilate: use the sensors")
    d.box(20, 80, 110, 50, "o_t", "15 sensors", color="amber")
    d.box(20, 300, 110, 50, "x_t", "belief, 128", color="teal")
    d.box(175, 80, 130, 50, "Normalize", "õ = (o − μ) / σ", color="purple")
    d.box(175, 175, 130, 50, "Decoder", "128→128→15", color="purple")
    d.box(330, 125, 125, 50, "Error", "e = õ − ô", color="purple")
    d.box(175, 275, 280, 50, "Update MLP", "[x, õ, e, 1]: 159→128→128→128", color="purple")
    d.box(175, 370, 280, 50, "Add", "x⁺ = x + Δ", color="purple")
    d.arrow([(132, 105), (173, 105)])
    d.arrow([(307, 105), (392, 105), (392, 123)])
    d.arrow([(307, 200), (392, 200), (392, 177)])
    d.text(330, 190, "ô", fs=9)
    d.arrow([(392, 227), (392, 273)])
    d.text(410, 250, "õ, e", fs=9)
    d.arrow([(132, 325), (145, 325), (145, 200), (173, 200)])
    d.arrow([(145, 300), (173, 300)])
    d.arrow([(145, 325), (145, 395), (173, 395)])
    d.arrow([(315, 327), (315, 368)])
    d.text(330, 348, "Δ", fs=9)
    d.group(495, 45, 285, 250, "2. Evolve: one step ahead")
    d.box(510, 80, 100, 50, "a_t", "6 actions", color="amber")
    d.box(630, 80, 135, 50, "Action layer", "6→128, ReLU", color="purple")
    d.box(510, 180, 255, 56, "GRU", "gates r, z, n from u and x⁺", color="purple")
    d.arrow([(612, 105), (628, 105)])
    d.arrow([(697, 132), (697, 178)])
    d.text(712, 155, "u", fs=9)
    d.arrow([(457, 395), (485, 395), (485, 208), (508, 208)])
    d.text(470, 407, "x⁺", fs=9)
    d.box(560, 315, 160, 50, "x_t+1", "becomes the next x_t", color="teal")
    d.arrow([(640, 238), (640, 313)])
    d.group(495, 385, 285, 120, "3. Heads")
    d.box(510, 420, 120, 50, "Reward head", "128→64→1", color="purple")
    d.box(645, 420, 120, 50, "V head", "128→128→1", color="purple")
    d.arrow([(600, 367), (570, 418)])
    d.arrow([(680, 367), (705, 418)])
    d.text(570, 488, "r̂: reward of the step", fs=8)
    d.text(705, 488, "V: long-term reward", fs=8)
    d.text(20, 470, "Parameters (INT16):", fs=9, ha="left", bold=True)
    d.text(20, 488, "world model 172K", fs=9, ha="left")
    d.text(20, 504, "reward head 8K", fs=9, ha="left")
    d.text(20, 520, "V head 17K (+ 17K target copy)", fs=9, ha="left")
    legend(d, 535)
    d.save("world_model")


def world_model_unrolled():
    d = D(800, 330)
    d.text(20, 20, "The same step, unrolled over time", fs=12, color="#2C2C2A", ha="left", bold=True)

    def row(y, label, steps, tail=None):
        d.text(20, y + 20, label, fs=10, color="#2C2C2A", ha="left", bold=True)
        x = 175
        d.box(x, y, 40, 40, "x", color="teal", fs=10)
        x += 40
        for kind, sub in steps:
            d.arrow([(x + 2, y + 20), (x + 14, y + 20)])
            x += 16
            if kind == "A":
                d.box(x, y, 62, 40, "A", sub, color="purple", fs=10)
            elif kind == "-":
                d.box(x, y, 62, 40, "skip", sub, color="gray", fs=9, bold=False)
            else:
                d.box(x, y, 62, 40, "E", sub, color="purple", fs=10)
            x += 62
        if tail:
            d.arrow([(x + 2, y + 20), (x + 14, y + 20)])
            d.box(x + 16, y, 60, 40, tail, color="purple", fs=10)

    row(55, "Acting", [("A", "o_t"), ("E", "a_t"), ("A", "o_t+1"), ("E", "a_t+1"), ("A", "o_t+2"), ("E", "a_t+2"),
                       ("A", "…")])
    row(135, "Training window", [("A", "o_0"), ("E", "a_0"), ("-", "blind"), ("E", "a_b"), ("-", "blind"),
                                 ("E", "a_b+1"), ("A", "o_b+24")])
    row(215, "Planning", [("E", "a'_0"), ("E", "a'_1"), ("E", "a'_2"), ("E", "…"), ("E", "a'_7")], tail="+ V")
    d.text(400, 285, "A = assimilate (OBSERVE), E = evolve (COMMIT); the reward head runs after every E.", fs=9)
    d.text(400, 305, "Blind span: 24 steps without sensors, so the model learns to predict the way the planner uses it.",
           fs=9)
    d.save("world_model_unrolled")


if __name__ == "__main__":
    system_context()
    session_flow()
    top_level()
    command_fsm()
    matrix_engine()
    memory_bar()
    for f in (cmd_sequence, cmd_observe, cmd_commit, cmd_plan, cmd_train, cmd_imagine, cmd_encode):
        f()
    world_model()
    world_model_unrolled()
    print("ok")
