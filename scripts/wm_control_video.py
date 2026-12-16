#!/usr/bin/env python3
"""Side-by-side video of controllers on the same episodes (same start state and hidden physics).

    MUJOCO_GL=egl python scripts/wm_control_video.py --domain cartpole --seeds 2,4
Rows = episodes, columns = controllers. Writes an H.264 mp4 to outputs/wm_suite_v2/samples/.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from neurons.wm.control import WMPlanner, run_episode, train_reward_model  # noqa: E402
from neurons.wm.datasets import load_dataset  # noqa: E402
from neurons.wm.tdmpc2_policy import flat_obs, load_agents  # noqa: E402
from wm_control import HORIZON, get_model  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2" / "samples"


def font(sz):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--domain", default="cartpole")
    ap.add_argument("--seeds", default="2,4")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    dev = torch.device("cuda")
    d = load_dataset(f"dmc_{args.domain}")
    from neurons.wm.datasets import DMC_SPECS
    task = args.task or DMC_SPECS[args.domain]["task"]
    rkey = "reward" if task == DMC_SPECS[args.domain]["task"] else f"reward_{task}"
    rm, _ = train_reward_model(d, dev, key=rkey)
    H = HORIZON[args.domain]

    ctrls = {}
    st = {}

    def random_ctrl(kind, x, st=st):
        if kind == "reset":
            st["rng"], st["a"] = np.random.default_rng(0), np.zeros(d["A"])
        elif kind == "act":
            st["a"] = np.clip(0.9 * st["a"] + math.sqrt(1 - 0.81) * 0.5 * st["rng"].standard_normal(d["A"]) * 1.5, -1, 1)
            return st["a"]
    ctrls["Random actions"] = random_ctrl
    name, pol = [x for x in load_agents(args.domain) if x[0].startswith(f"{args.domain}-{task}-")][0]
    ctrls["TD-MPC2 agent"] = lambda kind, x: pol.act(flat_obs(x.observation)) if kind == "act" else None
    for nm in ("Flat-GRU", "Slot-RepoPCN"):
        pl = WMPlanner(get_model(nm, d, dev), rm, d, dev, horizon=H)

        def wm_ctrl(kind, x, pl=pl):
            if kind == "reset":
                pl.reset()
            elif kind == "observe":
                pl.observe(x)
            elif kind == "act":
                return pl.act()
            elif kind == "commit":
                pl.commit(x)
        ctrls[f"MPPI + {nm}"] = wm_ctrl

    seeds = [int(s) for s in args.seeds.split(",")]
    eps = {}
    for s in seeds:
        for cname, c in ctrls.items():
            r = run_episode(args.domain, c, seed=s, steps=args.steps, render=args.size, task=task)
            eps[(s, cname)] = r
            print(f"episode {s} {cname:<24} return {r['return']:.0f}", flush=True)

    S, pad, head, foot = args.size, 6, 34, 30
    cols, rows = list(ctrls), seeds
    W = len(cols) * (S + pad) + pad
    Hh = 40 + len(rows) * (head + S + foot + pad)
    f_big, f_small = font(15), font(12)
    out = OUT / f"control_{args.domain}_{task}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hh}", "-r", str(args.fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    dt = float(d["dt"])
    for t in range(args.steps):
        img = Image.new("RGB", (W, Hh), (18, 22, 30))
        dr = ImageDraw.Draw(img)
        dr.text((pad, 10), f"{args.domain}-{task}, same start and hidden physics per row.   t = {t * dt:4.2f} s", fill=(230, 230, 230), font=f_big)
        for i, s in enumerate(rows):
            y0 = 40 + i * (head + S + foot + pad)
            ph = eps[(s, cols[0])]["phys"]
            for j, cname in enumerate(cols):
                x0 = pad + j * (S + pad)
                e = eps[(s, cname)]
                dr.text((x0, y0 + 2), cname, fill=(240, 240, 240), font=f_big)
                if j == 0:
                    dr.text((x0, y0 + 19), f"episode {s}: g x{ph[0]:.2f}, damping x{ph[1]:.2f}, mass x{ph[2]:.2f}", fill=(160, 170, 185), font=f_small)
                img.paste(Image.fromarray(e["frames"][t]), (x0, y0 + head))
                R = float(np.sum(e["rewards"][: t + 1]))
                frac = R / (2 * args.steps)
                yb = y0 + head + S + 6
                dr.rectangle([x0, yb, x0 + S, yb + 8], fill=(50, 56, 70))
                dr.rectangle([x0, yb, x0 + int(S * min(frac, 1)), yb + 8], fill=(90, 200, 140))
                dr.text((x0, yb + 11), f"return so far {R:5.0f} / final {e['return']:.0f}", fill=(200, 205, 215), font=f_small)
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close()
    proc.wait()
    print("saved", out)


if __name__ == "__main__":
    main()
