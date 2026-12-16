"""Aggregate wide-benchmark runs into tables (markdown + json) and figures."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REFERENCE = ["Linear"]  # shown in tables, excluded from ranks / win rates
CHAOTIC = {"dmc_acrobot", "dmc_walker", "dmc_quadruped"}  # long-horizon error is uninformative: excluded from nmse@H
TIER = {"nri_springs5": "A", "nri_charged5": "A", "dmc_pendulum": "A", "dmc_cartpole": "A", "dmc_acrobot": "A",
        "dmc_reacher": "A", "dmc_cheetah": "A", "dmc_walker": "A", "dmc_quadruped": "A"}
MODELS = ["Linear", "Slot-GRU", "Slot-RSSM", "Slot-ODE", "Slot-CTGRU", "Slot-RepoPCN", "Flat-GRU", "Transformer"]
COLORS = {"Linear": "#000000", "Slot-GRU": "#7c3aed", "Slot-RSSM": "#db2777", "Slot-ODE": "#d97706", "Slot-CTGRU": "#059669",
          "Slot-RepoPCN": "#0284c7", "Flat-GRU": "#64748b", "Transformer": "#b91c1c"}
# (metric key, lower_is_better, label)
METRICS = [
    ("nmse@8", True, "open-loop 8 steps"),
    ("nmse@32", True, "open-loop 32 steps"),
    ("nmse@H", True, "open-loop max horizon (2x train blind)"),
    ("onestep", True, "one-step filtering"),
    ("drop50", True, "one-step, 50% obs dropped"),
    ("dt2x@32", True, "zero-shot 2x dt, 32-step span"),
    ("ood@32", True, "OOD split, 32 steps"),
    ("occluded", True, "hidden-object one-step (permanence)"),
    ("twin_r2", False, "counterfactual twins R2 (hidden property used)"),
    ("switch@16", True, "after mid-episode switch, fresh 16-step window"),
    ("switch_long@16", True, "after mid-episode switch, long-running state"),
    ("switch_cost_long", True, "switch / no-switch error ratio, long-running state"),
    ("probe_filt", False, "probe R2 while filtering (all latents)"),
    ("probe_hidden", False, "probe R2 of hidden physical properties (filtering)"),
    ("probe_blind", False, "probe R2 while blind"),
]


def _get(r: dict, key: str):
    if key == "nmse@H":
        if r.get("dataset") in CHAOTIC:
            return None
        ks = [k for k in r if k.startswith("nmse@")]
        return r[max(ks, key=lambda k: int(k[5:]))] if ks else None
    if key == "switch_cost_long":
        a, b = r.get("switch_long@16"), r.get("noswitch_long@16")
        return a / b if a is not None and b else None
    if key == "probe_hidden":
        v = r.get("probe_filt") or {}
        v = [x for k, x in v.items() if k not in ("vel", "qvel")]
        return float(np.mean(v)) if v else None
    if key in ("probe_filt", "probe_blind"):
        v = r.get(key)
        return float(np.mean(list(v.values()))) if v else None
    return r.get(key)


def aggregate(runs_dir: Path, out_dir: Path) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*.json"))]
    by = defaultdict(list)
    for r in runs:
        by[(r["dataset"], r["model"])].append(r)
    datasets = sorted({r["dataset"] for r in runs}, key=lambda s: (TIER.get(s, "B"), s))
    models = [m for m in MODELS if any(r["model"] == m for r in runs)]

    table: dict = {}
    for key, low, _ in METRICS:
        table[key] = {}
        for ds in datasets:
            row = {}
            for m in models:
                vals = [_get(r, key) for r in by[(ds, m)] if not r.get("diverged")]
                vals = [v for v in vals if v is not None and np.isfinite(v)]
                ndiv = sum(1 for r in by[(ds, m)] if r.get("diverged"))
                if vals:
                    row[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals), "diverged": ndiv}
                elif ndiv:
                    row[m] = {"mean": None, "std": None, "n": 0, "diverged": ndiv}
            if row:
                table[key][ds] = row
    # copy-last reference per dataset (same for every model)
    copy = {}
    for ds in datasets:
        rr = [r for r in runs if r["dataset"] == ds and "copy@32" in r]
        if rr:
            copy[ds] = {k: rr[0][k] for k in rr[0] if k.startswith("copy@") or k.endswith("_copy@32")}

    # ranks (per dataset, by seed-mean) and geometric-mean error relative to Flat-GRU
    ranks = {}
    rel = {}
    for key, low, _ in METRICS:
        rk = defaultdict(list)
        rl = defaultdict(list)
        for ds, row in table[key].items():
            ok = {m: v["mean"] for m, v in row.items() if v["mean"] is not None and m not in REFERENCE}
            if len(ok) < 2:
                continue
            order = sorted(ok, key=lambda m: ok[m] if low else -ok[m])
            for i, m in enumerate(order):
                rk[m].append(i + 1)
            for m in row:  # diverged models get last rank
                if row[m]["mean"] is None and m not in REFERENCE:
                    rk[m].append(len(ok) + 1)
            if low and "Flat-GRU" in ok and key not in ("switch_cost_long",) and ok["Flat-GRU"] > 0:
                for m, v in ok.items():
                    rl[m].append(np.log(max(v, 1e-6) / ok["Flat-GRU"]))
        ranks[key] = {m: float(np.mean(v)) for m, v in rk.items()}
        if rl:
            rel[key] = {m: float(np.exp(np.mean(v))) for m, v in rl.items()}

    # pairwise win-rate on open-loop nmse@32 across (dataset, seed)
    wins = {}
    learned = [m for m in models if m not in REFERENCE]
    for a in learned:
        for b in learned:
            if a == b:
                continue
            w = n = 0
            for ds in datasets:
                ra = {r["seed"]: r.get("nmse@32") for r in by[(ds, a)]}
                rb = {r["seed"]: r.get("nmse@32") for r in by[(ds, b)]}
                for s in ra:
                    if s in rb and ra[s] is not None and rb[s] is not None:
                        n += 1
                        w += ra[s] < rb[s]
            wins[f"{a}>{b}"] = (w, n)

    summary = {"datasets": datasets, "models": models, "table": table, "copy": copy, "mean_rank": ranks,
               "geo_rel_to_flatgru": rel, "wins_nmse32": wins, "n_runs": len(runs)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    _markdown(summary, out_dir / "summary.md")
    _figures(summary, by, out_dir)
    return summary


def _fmt(v):
    if v is None:
        return "—"
    if v["mean"] is None:
        return "div"
    s = f"{v['mean']:.3f}"
    if v["n"] > 1:
        s += f"±{v['std']:.3f}"
    if v.get("diverged"):
        s += f" ({v['diverged']} div)"
    return s


def _markdown(S: dict, path: Path) -> None:
    L = [f"# Wide world-model benchmark ({S['n_runs']} runs)\n"]
    L.append("## Mean rank across datasets (1 = best)\n")
    lm = [m for m in S["models"] if m not in REFERENCE]
    L.append("| metric | " + " | ".join(lm) + " |")
    L.append("|---|" + "---|" * len(lm))
    for key, _, lab in METRICS:
        rk = S["mean_rank"].get(key, {})
        if rk:
            L.append(f"| {lab} | " + " | ".join(f"{rk[m]:.2f}" if m in rk else "—" for m in lm) + " |")
    L.append("\n## Geometric-mean error relative to Flat-GRU (<1 = better)\n")
    L.append("| metric | " + " | ".join(S["models"]) + " |")
    L.append("|---|" + "---|" * len(S["models"]))
    for key, _, lab in METRICS:
        rl = S["geo_rel_to_flatgru"].get(key, {})
        if rl:
            L.append(f"| {lab} | " + " | ".join(f"{rl[m]:.3f}" if m in rl else "—" for m in S["models"]) + " |")
    for key, low, lab in METRICS:
        L.append(f"\n## {lab} (`{key}`, {'lower' if low else 'higher'} is better)\n")
        cols = S["models"] + (["copy-last"] if key in ("nmse@8", "nmse@32") else [])
        L.append("| dataset | " + " | ".join(cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for ds, row in S["table"][key].items():
            cells = [_fmt(row.get(m)) for m in S["models"]]
            if key in ("nmse@8", "nmse@32"):
                cells.append(f"{S['copy'].get(ds, {}).get(key.replace('nmse', 'copy'), float('nan')):.3f}")
            L.append(f"| {ds} ({TIER.get(ds, 'B')}) | " + " | ".join(cells) + " |")
    path.write_text("\n".join(L) + "\n")


def _figures(S: dict, by: dict, out_dir: Path) -> None:
    models, datasets = S["models"], S["datasets"]
    # 1. heatmap: log10(nmse@32 / best) per dataset
    M = np.full((len(datasets), len(models)), np.nan)
    for i, ds in enumerate(datasets):
        row = S["table"]["nmse@32"].get(ds, {})
        vals = {m: row[m]["mean"] for m in row if row[m]["mean"] is not None}
        if vals:
            best = min(vals.values())
            for j, m in enumerate(models):
                if m in vals:
                    M[i, j] = vals[m] / best
    fig, ax = plt.subplots(figsize=(1.3 * len(models) + 3, 0.5 * len(datasets) + 2), dpi=140)
    im = ax.imshow(np.log10(M), cmap="RdYlGn_r", vmin=0, vmax=np.log10(3), aspect="auto")
    for i in range(len(datasets)):
        for j in range(len(models)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_yticks(range(len(datasets)), datasets)
    ax.set_title("Open-loop error at 32 blind steps, relative to the best model per dataset (1.00 = best)")
    fig.colorbar(im, ax=ax, label="log10(ratio)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_heatmap_nmse32.png")
    plt.close(fig)
    # 2. mean rank per metric
    keys = [k for k, _, _ in METRICS if S["mean_rank"].get(k)]
    models = [m for m in models if m not in REFERENCE]
    fig, ax = plt.subplots(figsize=(13, 4.5), dpi=140)
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        ax.bar(np.arange(len(keys)) + j * w - 0.4 + w / 2, [S["mean_rank"][k].get(m, np.nan) for k in keys], w, color=COLORS[m], label=m)
    ax.set_xticks(range(len(keys)), [dict((k, l) for k, _, l in METRICS)[k] for k in keys], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("mean rank across datasets (lower = better)")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_mean_ranks.png")
    plt.close(fig)
    # 3. open-loop error curves per dataset
    n = len(datasets)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), dpi=120, squeeze=False)
    for i, ds in enumerate(datasets):
        ax = axes[i // cols, i % cols]
        for m in models:
            cs = [np.array(r["curve"]) for r in by[(ds, m)] if "curve" in r]
            if cs:
                c = np.mean(cs, 0)
                ax.plot(np.arange(1, len(c) + 1), c, color=COLORS[m], lw=1.5, label=m)
        cc = [r["copy_curve"] for m in models for r in by[(ds, m)] if "copy_curve" in r]
        if cc:
            ax.plot(np.arange(1, len(cc[0]) + 1), cc[0], color="k", ls=":", lw=1, label="copy-last")
        ax.axvline(32, color="#94a3b8", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("blind step")
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Open-loop NMSE vs blind horizon (dashed = training blind length)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_curves.png")
    plt.close(fig)
