#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS1_quicklook_examples.py
===========================
Figure S1: example PMPL quick-look images, one day from each regime.

The operational quick-look GIFs carry their own axes, titles and colour-bar
numerals, but they are drawn in palette index 0 -- which is also the colour the
transparent index (255) resolves to under `Image.convert("RGB")`. The analysis
pipeline therefore sees black-on-black and no text at all. Here we read the
palette directly, slice the three data panels out by pixel coordinates and
redraw them with proper axes.

Image geometry (826 x 1169 GIF, verified across several dates):

    data columns   x = 98..687        -> 0..24 UT
    panel tops     y = 91, 446, 780
    panel height   273 px             -> 13..0 km
    colour bars    x = 708..742, y = 168..363 / 522..717 / 857..1052

Colour-bar ranges, read off the numerals in the images:

    panel 1  total attenuated backscatter   0 .. 0.10 /km/sr
    panel 2  depolarization ratio, SNR > 3  0.0 .. 0.5
    panel 3  depolarization ratio, SNR > 10 0.0 .. 0.5

Usage
-----
  python src/figS1_quicklook_examples.py \
      --source <QUICKLOOK_ROOT> \
      --out    outputs/figures/figureS1_quicklook_examples.png
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X0, X1 = 98, 688
TOPS = [91, 446, 780]
PH = 273
CB_X = (708, 743)
CB_ROWS = [(168, 364), (522, 718), (857, 1053)]
ALT_TOP = 13.0

DAYS = [("20190323", "Regime 1 (deep)", "23 March 2019"),
        ("20210929", "Regime 2 (shallow)", "29 September 2021")]
ROWS = ["Total attenuated backscatter\n(km$^{-1}$ sr$^{-1}$)", "Depolarization ratio\n(SNR > 3)",
        "Depolarization ratio\n(SNR > 10)"]
CB_TICKS = [([0.0, 0.05, 0.10], ["0", "0.05", "0.10"], ""),
            ([0.0, 0.25, 0.50], ["0", "0.25", "0.50"], ""),
            ([0.0, 0.25, 0.50], ["0", "0.25", "0.50"], "")]


def panels(source: str, date: str):
    hits = glob.glob(f"{source}/*/bsr/v3_bsr_{date}.gif") or \
           glob.glob(f"{source}/v3_bsr_{date}.gif")
    if not hits:
        raise FileNotFoundError(f"quick-look image for {date} not found under {source}")
    im = Image.open(hits[0])
    a = np.asarray(im.convert("RGB"))          # transparent -> black, as in the pipeline
    return ([a[t:t + PH, X0:X1] for t in TOPS],
            [a[r0:r1, CB_X[0]:CB_X[1]] for r0, r1 in CB_ROWS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="root holding <year>/bsr/v3_bsr_*.gif")
    ap.add_argument("--out", default="outputs/figures/figureS1_quicklook_examples.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "Lato", "font.size": 8, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})

    data = {d: panels(args.source, d) for d, _, _ in DAYS}

    fig = plt.figure(figsize=(6.7, 5.3), dpi=args.dpi)
    L, R, B, T = 0.115, 0.878, 0.075, 0.915
    wgap, hgap = 0.075, 0.055
    pw = (R - L - wgap) / 2
    ph = (T - B - 2 * hgap) / 3
    letters = "abcdef"

    for j, (date, regime, nice) in enumerate(DAYS):
        ps, cbs = data[date]
        for i in range(3):
            y0 = T - (i + 1) * ph - i * hgap
            ax = fig.add_axes([L + j * (pw + wgap), y0, pw, ph])
            ax.imshow(ps[i], extent=[0, 24, 0, ALT_TOP], aspect="auto", interpolation="nearest")
            ax.set_xlim(0, 24); ax.set_ylim(0, ALT_TOP)
            ax.set_xticks([0, 6, 12, 18, 24]); ax.set_yticks([0, 3, 6, 9, 12])
            if i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Time (UT)", labelpad=2)
            if j == 1:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("Altitude (km)", labelpad=2)
            ax.text(0.015, 0.97, f"({letters[i * 2 + j]})", transform=ax.transAxes,
                    va="top", ha="left", color="white", fontsize=8, weight="bold")
            if i == 0:
                ax.set_title(f"{regime}\n{nice}", fontsize=8.5, pad=4)

            if j == 1:  # one labelled colour bar per row
                vals, labs, unit = CB_TICKS[i]
                vmax = vals[-1]
                cax = fig.add_axes([L + j * (pw + wgap) + pw + 0.014, y0 + 0.10 * ph,
                                    0.013, 0.80 * ph])
                cax.imshow(cbs[i], aspect="auto", interpolation="nearest",
                           extent=[0, 1, 0, vmax])
                cax.set_xticks([])
                cax.set_ylim(0, vmax)
                cax.yaxis.tick_right()
                cax.set_yticks(vals); cax.set_yticklabels(labs, fontsize=7)
                cax.tick_params(axis="y", length=2, pad=1.5)
                for s in cax.spines.values():
                    s.set_linewidth(0.5)

    for i, lab in enumerate(ROWS):
        y = T - (i + 0.5) * ph - i * hgap
        fig.text(0.012, y, lab, rotation=90, va="center", ha="left", fontsize=8.5)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
