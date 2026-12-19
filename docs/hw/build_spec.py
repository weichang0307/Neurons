#!/usr/bin/env python3
"""Render wm_chip_design_spec.md to a standalone HTML page (and optionally a PDF).

    pip install markdown            # once
    python3 docs/hw/build_spec.py   # writes docs/hw/wm_chip_design_spec.html (+ .pdf if Chrome is found)
    python3 docs/hw/build_spec.py v3   # the v3 spec: wm_chip_v3_spec.html (+ .pdf); "hw" = v3 hardware design report

The HTML loads the diagrams from img/ by relative path, so keep it next to the img/ folder.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).parent

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#121314);--ink:light-dark(#16181b,#e8e9eb);
--mute:light-dark(#5b6068,#a3a8b0);--rule:light-dark(#dfe1e4,#2c2f33);--acc:#ff4f00;--code:light-dark(#f4f5f6,#1c1e21)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 Geist,Inter,system-ui,sans-serif;overflow-x:clip}
header{border-bottom:3px solid var(--acc);padding:40px 20px 24px}
header div,main,nav div{max-width:1000px;margin:0 auto}
header h1{font-size:clamp(32px,5vw,48px);line-height:1.05;margin:0 0 8px;font-weight:600}
header p{margin:0;color:var(--mute);font-size:18px}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--rule);z-index:2}
nav div{display:flex;gap:18px;overflow-x:auto;padding:10px 20px;font-size:14px;white-space:nowrap}
nav a{color:var(--mute);text-decoration:none;flex:none}nav a:hover{color:var(--acc)}
main{padding:8px 20px 80px}
h2{font-size:28px;line-height:1.15;margin:56px 0 12px;padding-top:12px;border-top:1px solid var(--rule)}
h3{font-size:19px;margin:32px 0 8px}
a{color:light-dark(#c23c00,#ff7a3d)}
table{border-collapse:collapse;width:100%;margin:12px 0 20px;font-size:14.5px;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--rule);padding:6px 10px;text-align:left;vertical-align:top}
th{font-weight:600;border-bottom:2px solid var(--ink)}
code{font:13.5px/1.5 "Geist Mono",ui-monospace,monospace;background:var(--code);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
pre{background:var(--code);padding:14px 16px;border-radius:6px;overflow-x:auto}pre code{background:none;padding:0}
img{display:block;max-width:100%;height:auto;margin:16px auto;background:#fff;border:1px solid var(--rule);border-radius:8px;padding:8px}
html{scroll-padding-top:56px}hr{display:none}
@media print{nav{display:none}hr{display:none}header{padding-top:0}h2{break-after:avoid}h3{break-after:avoid}img,table,pre{break-inside:avoid}
body{font-size:11pt}table{display:table;font-size:9.5pt}a{color:inherit}}
"""

SEARCH = ("Hardware design specification for a learning world-model accelerator chip: a 65 nm ASIC macro with an "
          "AXI4-Lite interface, a 16x8 MAC array, on-chip training and an MPPI planner. A long technical document "
          "with block diagrams, register maps, bit-exact arithmetic rules and a verification plan.")


LIST = re.compile(r"^\s*([-*]|\d+\.)\s")


def fix_lists(md: str) -> str:
    """Python-Markdown needs a blank line before a list that follows a paragraph (GitHub doesn't)."""
    out, fence = [], False
    for line in md.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and LIST.match(line) and out and out[-1].strip() and not LIST.match(out[-1]) \
                and not out[-1].startswith(("|", "    ", "   ")):
            out.append("")
        out.append(line)
    return "\n".join(out) + "\n"


DOCS = {
    "v2": ("wm_chip_design_spec", "WM-chip v2: hardware design specification",
           "A learning world-model accelerator macro, 65 nm, 200 MHz", SEARCH),
    "v3": ("wm_chip_v3_spec", "WM-chip v3: specification",
           "World-model inference and training co-processor with shared dual-port SRAM, 40 nm, 200 MHz",
           "Hardware specification for a world-model co-processor chip: GRU world model inference, on-chip training "
           "with BPTT and AdamW, replay refresh, shared dual-port SRAM, AXI4-Lite registers, number formats, "
           "memory layout and verification plan, with block diagrams."),
    "hw": ("wm_chip_v3_hw_design", "WM-chip v3: hardware design report",
           "How the core is built, one decision at a time",
           "Hardware design report for a world-model co-processor: decision log, MAC engine workload in three modes, "
           "multiplier count analysis with memory bandwidth and deadline tables, and the next design steps."),
}


def main():
    stem, title, subtitle, search = DOCS[sys.argv[1] if len(sys.argv) > 1 else "v2"]
    SRC, HTML, PDF = (HERE / f"{stem}{ext}" for ext in (".md", ".html", ".pdf"))
    md = fix_lists(SRC.read_text())
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    # the first h1 and the metadata table go into the header
    body = re.sub(r"<h1[^>]*>.*?</h1>\s*<p><strong>(.*?)</strong></p>", "", body, count=1, flags=re.S)
    links = "".join(f'<a href="#{i}">{t}</a>' for i, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body))
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta name="claude:search" content="{search}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header><div><h1>{title}</h1><p>{subtitle}</p></div></header>
<nav><div>{links}</div></nav>
<main>{body}</main>
</body></html>
"""
    HTML.write_text(html)
    print("wrote", HTML)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={PDF}", HTML.resolve().as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("wrote", PDF)


if __name__ == "__main__":
    main()
