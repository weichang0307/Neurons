#!/usr/bin/env python3
"""Render trained MR.Q-style walker policies (outputs/mrq_walker/<tag>.pt) side by side to MP4.

    MUJOCO_GL=egl python3 scripts/mrq_walker_video.py --tags gru_s0 stack_s0 vel_s0 --episodes 2
"""
import argparse
import functools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mrq_walker import Actor, Encoder, OUT  # noqa: E402
from neurons.wm.control import run_episode  # noqa: E402

LABEL = {"gru": "MR.Q gru K=16", "stack": "MR.Q stack K=4", "vel": "MR.Q + velocities (oracle)", "rssm": "MR.Q rssm K=16",
         "rssmnorec": "MR.Q rssm, no decoder", "rssmsum": "MR.Q rssm, summed recon"}


def load(tag, dev):
    a = json.load(open(OUT / f"{tag}.json"))["args"]
    K = a["K"]
    D = 15 + (9 if a["vel"] else 0)
    enc, actor = Encoder(D, 6, K, a["enc"]).to(dev), None
    ck = torch.load(OUT / f"{tag}.pt", map_location=dev)
    enc.load_state_dict(ck["enc"])
    actor = Actor(enc.zs_dim, 6).to(dev)
    actor.load_state_dict(ck["actor"])
    return enc.eval(), actor.eval(), a


def controller(enc, actor, K, A, dev):
    ho, ha = [], []

    def c(kind, x):
        if kind == "reset":
            ho.clear(), ha.clear()
        elif kind == "observe":
            ho.append(np.asarray(x, np.float32))
        elif kind == "act":
            t = len(ho) - 1
            o = np.stack(ho[max(0, t - K + 1):t + 1])
            aa = np.stack(([np.zeros(A, np.float32)] + ha)[max(0, t - K + 1):t + 1])
            if len(o) < K:
                p = K - len(o)
                o = np.concatenate([np.repeat(o[:1], p, 0), o])
                aa = np.concatenate([np.zeros((p, A), np.float32), aa])
            w = torch.as_tensor(np.concatenate([o, aa], -1), device=dev)[None]
            with torch.no_grad():
                return actor(enc.zs(w))[0][0].cpu().numpy()
        elif kind == "commit":
            ha.append(np.asarray(x, np.float32))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["gru_s0", "stack_s0", "vel_s0"])
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=20_000)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    S, n = args.size, len(args.tags)
    out = Path(args.out) if args.out else OUT / "videos" / f"mrq_{'_'.join(args.tags)}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S * n}x{S}",
                             "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                            stdin=subprocess.PIPE)
    models = [load(t, dev) for t in args.tags]
    for k in range(args.episodes):
        runs = []
        for (enc, actor, a), tag in zip(models, args.tags):
            ep = functools.partial(run_episode, vel=True) if a["vel"] else run_episode
            r = ep("walker", controller(enc, actor, a["K"], 6, dev), seed=args.seed0 + k, steps=250, nominal=True,
                   task="walk", render=S, camera=0)
            runs.append(r)
            print(f"ep {k + 1} {tag}: return {r['return']:.1f}", flush=True)
        cums = [np.cumsum(r["rewards"]) for r in runs]
        for t in range(250):
            tiles = []
            for i, (r, tag) in enumerate(zip(runs, args.tags)):
                img = np.ascontiguousarray(r["frames"][t])
                for j, txt in enumerate([LABEL[tag.split("_")[0]], f"ep {k + 1}  t {t:3d}  return {cums[i][t]:5.1f}"]):
                    y = 20 + 20 * j
                    cv2.putText(img, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(img)
            proc.stdin.write(np.concatenate(tiles, 1).tobytes())
    proc.stdin.close(), proc.wait()
    print("video ->", out)


if __name__ == "__main__":
    main()
