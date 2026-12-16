#!/usr/bin/env python3
"""Whole-chip storage budget for the flat-GRU RL chip (see storage_v2.md).

All sizes are in bytes. The words are 16-bit unless stated otherwise. Run:  python3 docs/hw/storage_budget.py
"""
from __future__ import annotations

KB = 1024


def linear(i, o):
    return i * o + o


def model_params(d, Dobs, A, Ha, Hu, Hd, Hr, Hv):
    """Flat-GRU WM + reward/continue head + V head. Layer list mirrors neurons/wm/models.py FlatGRU."""
    wm = {
        "act_proj": linear(A, Ha),
        "gru": linear(Ha, 3 * d) + linear(d, 3 * d),
        "dec": linear(d, Hd) + linear(Hd, Dobs),
        "upd": linear(d + 2 * Dobs + 1, Hu) + linear(Hu, Hu) + linear(Hu, d),
    }
    heads = {"rew_cont": linear(d, Hr) + linear(Hr, 2), "V": linear(d, Hv) + linear(Hv, 1)}
    return wm, heads


def budget(name, d=96, Dobs=32, A=8, Ha=64, Hu=96, Hd=64, Hr=64, Hv=64,
           opt="sgdm", replay_T=8192, replay_bytes_per_step=None,
           lanes=8, L=48, N=512, H=8, E=64, filt=32, snaps=4, ucode_words=4096, host_replay=False, grad_group=50_000):
    wm, heads = model_params(d, Dobs, A, Ha, Hu, Hd, Hr, Hv)
    P = sum(wm.values()) + sum(heads.values())
    Pv = heads["V"]
    items = {}
    # --- parameters ---
    items["weights (WM+heads)"] = 2 * P
    items["V target (EMA copy)"] = 2 * Pv
    items["optimizer state"] = int(2 * P * {"sgd": 0, "sgdm": 1, "sgdm8": 0.5, "adam8": 1, "adam": 2}[opt])   # sgdm8 = INT8 momentum; adam8 = INT8 m + log8 sqrt(v)
    # AdamW needs the whole gradient before updating: grouped BPTT passes, buffer holds the largest
    # group (16-bit block FP) plus V's own gradient (see training_datapath_v2.md)
    adam = opt.startswith("adam")
    items["gradient buffer (largest group + V)"] = (2 * min(grad_group, P - Pv) + 2 * Pv) if adam else 0
    # --- replay (raw obs/act/rew/done, 8-bit by default) ---
    bps = replay_bytes_per_step or (Dobs + A + 2)          # 8-bit obs, act, reward, done/flags
    items["replay buffer"] = 0 if host_replay else replay_T * bps
    # host-held replay: the host streams training windows in; the chip double-buffers one batch
    # (lanes windows x L steps) and stages the current 64-step chunk before sending it out
    items["replay staging (host replay)"] = (2 * lanes * L * bps + 64 * bps) if host_replay else 0
    # --- training working set: `lanes` windows trained at once, groups accumulate into momentum ---
    items["BPTT state checkpoints (x per step per lane)"] = 2 * lanes * (L + 1) * d
    # per-frame recompute scratch per lane: inputs of every layer + GRU gates + LN stats
    layer_inputs = A + Ha + d + d + Hd + (d + 2 * Dobs + 1) + Hu + Hu + d + Hr + d + Hv
    items["recompute scratch (1 frame x lanes)"] = 2 * lanes * (layer_inputs + 4 * d + 4)
    items["backprop deltas (x lanes)"] = 2 * lanes * 2 * (d + max(Hu, Ha, Hd, Hr, Hv) + 3 * d)
    items["TD(lambda) / return scratch"] = 2 * lanes * (L + 1) * 2
    # --- planner (MPPI/CEM): trajectory states in lanes; elites stored as (return, sample index) ---
    items["planner trajectory states"] = 2 * lanes * d
    items["planner mean/std/warm-start"] = 2 * 3 * H * A
    items["planner elite list (ret32+idx16)"] = E * 6
    items["planner weighted-sum accumulators (32b)"] = 4 * 2 * H * A
    # --- acting / filtering ---
    items["live state + snapshots"] = 2 * (1 + snaps) * d
    items["refilter history (obs+act)"] = 2 * filt * (Dobs + A)
    # --- control ---
    items["microcode (64-bit words)"] = 8 * ucode_words
    items["LUTs (sigmoid,tanh,exp,rsqrt,recip)"] = 5 * 64 * 4
    items["config regs + per-tensor scales + host FIFO"] = 1 * KB
    return name, P, items


def area(total_bytes):
    """Very rough macro area (mm^2) per node. Assumptions, to be replaced with real compiler numbers:
    28nm HD SRAM ~0.55 MB/mm^2 incl. periphery; 65nm ~0.12 MB/mm^2; SKY130 OpenRAM ~6 KB/mm^2."""
    mb = total_bytes / (KB * KB)
    return {"28nm": mb / 0.55, "65nm": mb / 0.12, "sky130": total_bytes / KB / 6}


CONFIGS = [
    budget("lean", d=96, Hv=64, opt="sgdm", replay_T=4096),
    budget("baseline", d=128, Hu=128, Hv=128, opt="sgdm", replay_T=8192),
    budget("65nm-target", d=128, Hu=128, Hv=128, opt="sgdm8", replay_T=4096, replay_bytes_per_step=32),
    budget("host-replay", d=128, Hu=128, Hv=128, opt="sgdm8", replay_bytes_per_step=32, host_replay=True),
    budget("host-adam8", d=128, Hu=128, Hv=128, opt="adam8", replay_bytes_per_step=32, host_replay=True),
    budget("generous", d=128, Hu=128, Hv=128, opt="adam", replay_T=16384, replay_bytes_per_step=2 * (32 + 8 + 2)),
]

if __name__ == "__main__":
    keys = list(CONFIGS[0][2].keys())
    print(f"{'item':48s}" + "".join(f"{n:>12s}" for n, _, _ in CONFIGS))
    for k in keys:
        print(f"{k:48s}" + "".join(f"{it[k] / KB:11.1f}K" for _, _, it in CONFIGS))
    tot = [sum(it.values()) for _, _, it in CONFIGS]
    print(f"{'TOTAL':48s}" + "".join(f"{t / KB:11.1f}K" for t in tot))
    print(f"{'params':48s}" + "".join(f"{p:12d}" for _, p, _ in CONFIGS))
    for node in ("28nm", "65nm", "sky130"):
        print(f"{'SRAM area mm^2 @ ' + node:48s}" + "".join(f"{area(t)[node]:12.1f}" for t in tot))
