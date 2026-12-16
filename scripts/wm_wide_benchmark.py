#!/usr/bin/env python3
"""Wide world-model benchmark runner.

    # run all jobs (restartable: finished jobs are skipped); several workers may share the GPU
    python scripts/wm_wide_benchmark.py run --worker 0 --n-workers 2
    # aggregate results into tables + figures
    python scripts/wm_wide_benchmark.py aggregate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import torch  # noqa: E402

from neurons.wm.datasets import DATASETS, load_dataset  # noqa: E402
from neurons.wm.models import MODEL_SPECS, build_model, n_params  # noqa: E402
from neurons.wm.protocol import evaluate, evaluate_linear, train_model  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"
RUNS = OUT / "runs"


def job_list(datasets, models, seeds):
    return [(ds, m, s) for s in seeds for ds in datasets for m in models]


def run(args) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    jobs = job_list(args.datasets.split(","), args.models.split(","), [int(s) for s in args.seeds.split(",")])
    mine = [j for i, j in enumerate(jobs) if i % args.n_workers == args.worker]
    cache = {}
    for k, (ds, mname, seed) in enumerate(mine):
        path = RUNS / f"{ds}__{mname}__s{seed}.json"
        if path.exists():
            continue
        try:
            if ds not in cache:
                cache.clear()
                cache[ds] = load_dataset(ds)
            d = cache[ds]
            if mname == "Linear":
                if seed != 0:
                    continue
                t0 = time.time()
                res = {"dataset": ds, "model": "Linear", "seed": 0, "params": 0, **evaluate_linear(d, dev)}
                res["wall_s"] = round(time.time() - t0, 1)
                path.write_text(json.dumps(res))
                print(f"[w{args.worker}] {ds:<16} Linear nmse@32 {res.get('nmse@32', float('nan')):.4f}", flush=True)
                continue
            torch.manual_seed(seed)
            model = build_model(mname, d["K"], d["D"], d["A"], d["dt"], target_params=args.params)
            t0 = time.time()
            info = train_model(model, d, dev, steps=args.steps, bs=args.bs, lr=args.lr, seed=seed, val_every=args.val_every)
            res = {"dataset": ds, "model": mname, "seed": seed, "params": n_params(model),
                   "steps": args.steps, "bs": args.bs, **{k2: v for k2, v in info.items()}}
            if not info["diverged"]:
                res.update(evaluate(model, d, dev))
            res["wall_s"] = round(time.time() - t0, 1)
            path.write_text(json.dumps(res))
            msg = f"best_it {res.get('best_it')} nmse@32 {res.get('nmse@32', float('nan')):.4f} copy@32 {res.get('copy@32', float('nan')):.3f}" if not info["diverged"] else "DIVERGED"
            print(f"[w{args.worker} {k+1}/{len(mine)}] {ds:<16} {mname:<13} s{seed} {res['params']/1e3:.0f}k {res['wall_s']:.0f}s {msg}", flush=True)
        except Exception:
            print(f"[w{args.worker}] FAILED {ds} {mname} s{seed}\n{traceback.format_exc()}", flush=True)
        finally:
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--n-workers", type=int, default=1)
    r.add_argument("--datasets", default=",".join(DATASETS))
    r.add_argument("--models", default="Linear," + ",".join(MODEL_SPECS))
    r.add_argument("--seeds", default="0,1,2")
    r.add_argument("--steps", type=int, default=2000)
    r.add_argument("--val-every", type=int, default=250)
    r.add_argument("--bs", type=int, default=512)
    r.add_argument("--lr", type=float, default=2e-3)
    r.add_argument("--params", type=int, default=200_000)
    sub.add_parser("aggregate")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        from wm_wide_aggregate import aggregate  # noqa: PLC0415
        aggregate(RUNS, OUT)


if __name__ == "__main__":
    main()
