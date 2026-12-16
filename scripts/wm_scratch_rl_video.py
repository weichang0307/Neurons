#!/usr/bin/env python3
"""Video of a from-scratch RL checkpoint (scripts/wm_scratch_rl.py) next to random actions.

    MUJOCO_GL=egl python scripts/wm_scratch_rl_video.py --tag _elite64
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from neurons.wm.control import RewardModel, ValuePlanner, run_episode  # noqa: E402
from neurons.wm.models import build_model  # noqa: E402
from neurons.wm.value import _mlp  # noqa: E402
from wm_control_video import font  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="walker")
    ap.add_argument("--task", default="stand")
    ap.add_argument("--tag", default="_elite64")
    ap.add_argument("--seeds", default="10000,10001,10002")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--size", type=int, default=260)
    args = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(OUT / "ckpt" / f"scratch_rl_{args.domain}_{args.task}{args.tag}.pt", map_location=dev, weights_only=False)
    nz, zstat = ck["nz"], ck["zstat"]
    K, D, A, dt, gamma, r_max, Wf = 1, nz["mu"].shape[-1], nz["amu"].shape[-1], 0.05, 0.99, 2.0, 32
    wm = build_model("Flat-GRU", K, D, A, dt).to(dev)
    wm.load_state_dict(ck["wm"])
    wm.eval()
    rm = RewardModel(K * D, A).to(dev)
    rm.load_state_dict(ck["rm"])
    vnet = nn.ModuleList([_mlp(wm.d, 1) for _ in range(2)]).to(dev)
    vnet.load_state_dict(ck["v"])

    class VView:
        scale = 1.0 / (1.0 - gamma)

        @torch.no_grad()
        def value(self, z):
            zn = (z - zstat["mu"]) / zstat["sd"]
            return torch.stack([hd(zn).squeeze(-1) for hd in vnet]).mean(0).clamp(0, r_max) * self.scale

    fake = {"splits": {"train": {"obs": torch.randn(2, 4, K, D), "act": torch.randn(2, 4, A),
                                 "vis": torch.ones(2, 4, K), "valid": torch.ones(2, 4, K)}}, "dt": dt, "K": K, "D": D, "A": A}
    planner = ValuePlanner(wm, rm, fake, dev, VView(), horizon=8, n_pi=0, n_samples=512)
    planner.nz = nz

    def filt(obs_list, act_list):
        t = len(obs_list) - 1
        lo = max(0, t - Wf + 1)
        o = (torch.as_tensor(np.stack(obs_list[lo:]), device=dev).view(-1, 1, K, D) - nz["mu"]) / nz["sd"]
        a = (torch.as_tensor(np.stack(act_list[lo:t]), device=dev).view(-1, 1, A) - nz["amu"]) / nz["asd"] if t > lo else None
        st = wm.init_state(1, dev)
        vis = torch.ones(1, K, device=dev)
        for i in range(o.shape[0]):
            st, _ = wm.assimilate(st, o[i], vis)
            if i < o.shape[0] - 1:
                st, _ = wm.evolve(st, a[i], dt)
        return st, o[-1]

    def plan_ctrl():
        h = {"o": [], "a": []}

        def c(kind, x):
            if kind == "reset":
                planner.reset()
                h["o"], h["a"] = [], []
            elif kind == "observe":
                h["o"].append(np.asarray(x, np.float32))
                with torch.no_grad():
                    planner.st, planner.o_last = filt(h["o"], h["a"])
            elif kind == "act":
                return planner.act()
            elif kind == "commit":
                h["a"].append(np.asarray(x, np.float32))
        return c

    rng = np.random.default_rng(0)
    ou = {}

    def random_ctrl(kind, x):
        if kind == "reset":
            ou["a"] = np.zeros(A)
        elif kind == "act":
            ou["a"] = np.clip(0.8 * ou["a"] + 0.6 * rng.standard_normal(A), -1, 1)
            return ou["a"]

    seeds = [int(s) for s in args.seeds.split(",")]
    cols = [("Random actions", random_ctrl, seeds[0])] + [(f"Learned from scratch, start {i+1}", plan_ctrl(), s) for i, s in enumerate(seeds)]
    eps = []
    for name, c, s in cols:
        r = run_episode(args.domain, c, seed=s, steps=args.steps, nominal=True, task=args.task, render=args.size)
        eps.append((name, r))
        print(f"{name:<36} return {r['return']:.0f}", flush=True)

    S, pad, head, foot = args.size, 6, 26, 30
    W, H = len(cols) * (S + pad) + pad, 36 + head + S + foot
    fb, fs = font(15), font(12)
    out = OUT / "samples" / f"scratch_rl_{args.domain}_{args.task}{args.tag}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
    for t in range(args.steps):
        img = Image.new("RGB", (W, H), (18, 22, 30))
        dr = ImageDraw.Draw(img)
        dr.text((pad, 9), f"walker-stand, standard physics. World model + reward model + value all learned from scratch (300 episodes).  t = {t*dt:4.1f} s",
                fill=(230, 230, 230), font=fb)
        for j, (name, e) in enumerate(eps):
            x0, y0 = pad + j * (S + pad), 36
            dr.text((x0, y0 + 4), name, fill=(240, 240, 240), font=fb)
            img.paste(Image.fromarray(e["frames"][t]), (x0, y0 + head))
            R = float(np.sum(e["rewards"][: t + 1]))
            yb = y0 + head + S + 6
            dr.rectangle([x0, yb, x0 + S, yb + 8], fill=(50, 56, 70))
            dr.rectangle([x0, yb, x0 + int(S * min(R / (2 * args.steps), 1)), yb + 8], fill=(90, 200, 140))
            dr.text((x0, yb + 11), f"return so far {R:5.0f} / final {e['return']:.0f}", fill=(200, 205, 215), font=fs)
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close()
    proc.wait()
    print("saved", out)


if __name__ == "__main__":
    main()
