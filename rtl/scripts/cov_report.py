"""Summarize a Verilator coverage file (build/cov/merged.dat) by source file and coverage type, and list the uncovered
line, branch and FSM points of the design (src/). Toggle points are summarized per signal (a signal counts as
uncovered if any of its bits never toggled both ways).

  python3 scripts/cov_report.py [build/cov/merged.dat] [--out build/cov/report.md]
"""
from __future__ import annotations

import argparse
import collections
import re

ap = argparse.ArgumentParser()
ap.add_argument("dat", nargs="?", default="build/cov/merged.dat")
ap.add_argument("--out", default="build/cov/report.md")
args = ap.parse_args()

pts = collections.defaultdict(lambda: [0, "", "", "", ""])   # key -> [count, file, line, type, comment]
for ln in open(args.dat, encoding="latin-1"):
    if not ln.startswith("C '"):
        continue
    body, cnt = ln[3:].rsplit("' ", 1)
    kv = dict(p.split("\x02", 1) for p in body.split("\x01") if "\x02" in p)
    f = kv.get("f", "")
    if not f.startswith("src/"):
        continue
    typ = kv.get("page", "").split("/")[0].replace("v_", "")
    # merge instances: a point is identified by file, line, column, type and comment
    key = (f, kv.get("l", ""), kv.get("n", ""), typ, kv.get("o", ""))
    p = pts[key]
    p[0] += int(cnt)
    p[1:] = [f, kv.get("l", ""), typ, kv.get("o", "")]

tot = collections.defaultdict(lambda: [0, 0])
miss = collections.defaultdict(list)
for key, (c, f, l, typ, o) in pts.items():
    t = tot[(f, typ)]
    t[0] += 1
    t[1] += c > 0
    if c == 0:
        miss[(f, typ)].append((int(l or 0), o))

files = sorted({f for f, _ in tot})
types = ["line", "branch", "fsm_state", "fsm_arc", "toggle"]
types += sorted({t for _, t in tot} - set(types))
out = ["| file | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
gt = collections.defaultdict(lambda: [0, 0])
for f in files:
    row = []
    for t in types:
        n, h = tot.get((f, t), (0, 0))
        gt[t][0] += n
        gt[t][1] += h
        row.append(f"{100 * h / n:.1f}% ({n - h})" if n else "-")
    out.append(f"| {f} | " + " | ".join(row) + " |")
out.append("| **total** | " + " | ".join(f"**{100 * gt[t][1] / gt[t][0]:.1f}%** ({gt[t][0] - gt[t][1]})"
                                           if gt[t][0] else "-" for t in types) + " |")
out.append("\n(percent covered, uncovered points in parentheses)\n")
for f in files:
    for t in types:
        if t == "toggle" or not miss.get((f, t)):
            continue
        out.append(f"### {f} {t}: {len(miss[(f, t)])} uncovered")
        for l, o in sorted(miss[(f, t)]):
            out.append(f"- line {l}: {o}")
        out.append("")
for f in files:
    sig = collections.Counter()
    for l, o in miss.get((f, "toggle"), []):
        sig[re.sub(r"\[\d+\]|:(0->1|1->0)", "", o)] += 1
    if sig:
        out.append(f"### {f} toggle: {len(sig)} signals with untoggled bits")
        out.append(", ".join(f"{s} ({n})" for s, n in sorted(sig.items())))
        out.append("")
open(args.out, "w").write("\n".join(out) + "\n")
print("\n".join(out[: len(files) + 4]))
