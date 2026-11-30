#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig1_workflow.py
================
Figure 1: overall workflow of the analysis (schematic; no data needed).

  python src/fig1_workflow.py --out outputs/figures/figure1.png
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

EDGE = "#1A1A1A"
FACE = "#FFFFFF"
FACE_ALT = "#F2F2EF"
TS, BS = 8.6, 7.8          # title / body font size

LEFT, RIGHT, FULL = (2, 47), (53, 98), (2, 98)
GAP = 5.0                  # vertical space for an arrow


class Canvas:
    def __init__(self, ax):
        self.ax = ax
        self.y = 0.0        # running cursor, measured downwards from 0

    def box(self, span, h, title, lines=(), face=FACE, ytop=None, align="center"):
        """title may be a str or a list of bold lines; lines are body lines.

        A line starting with "- " is drawn as a bullet and a line starting with
        "  " is its hanging continuation; both are left aligned.
        """
        x0, x1 = span
        yt = self.y if ytop is None else ytop
        self.ax.add_patch(FancyBboxPatch((x0, yt - h), x1 - x0, h,
                                         boxstyle="round,pad=0,rounding_size=1.2",
                                         linewidth=1.0, edgecolor=EDGE, facecolor=face,
                                         mutation_aspect=1))
        cx = (x0 + x1) / 2
        tlines = [title] if isinstance(title, str) else list(title)
        TH, LH = 3.7, 3.0                      # title / body line pitch
        block = len(tlines) * TH + len(lines) * LH
        y = yt - (h - block) / 2 - TH * 0.62   # first baseline
        for t in tlines:
            self.ax.text(cx, y, t, ha="center", va="center",
                         fontsize=TS, weight="bold", color=EDGE)
            y -= TH
        y -= (LH - TH) * 0.5
        for ln in lines:
            if ln.startswith("- ") or ln.startswith("  "):
                txt = ("\u2022  " + ln[2:]) if ln.startswith("- ") else ("    " + ln[2:])
                self.ax.text(x0 + 2.6, y, txt, ha="left", va="center",
                             fontsize=BS - 0.3, color=EDGE)
            else:
                self.ax.text(cx, y, ln, ha="center", va="center",
                             fontsize=BS - 0.1, color=EDGE)
            y -= LH
        return yt - h

    def arrow(self, x, y0, y1):
        self.ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                          mutation_scale=11, linewidth=1.1,
                                          color=EDGE, shrinkA=0, shrinkB=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/figures/figure1.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    plt.rcParams["font.family"] = "Lato"
    fig = plt.figure(figsize=(4.72, 6.50), dpi=args.dpi)   # 120 x 165 mm
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    c = Canvas(ax)

    cxL, cxR, cxF = sum(LEFT) / 2, sum(RIGHT) / 2, sum(FULL) / 2

    # --- 2.1 -------------------------------------------------------------
    c.y = 0.0
    y = c.box(FULL, 10, "2.1  PMPL observations", ["Syowa Station, 2016–2022"])

    # split into the two streams
    y_split = y - 2.6
    ax.plot([cxF, cxF], [y, y_split], color=EDGE, lw=1.1, solid_capstyle="butt")
    ax.plot([cxL, cxR], [y_split, y_split], color=EDGE, lw=1.1, solid_capstyle="butt")
    c.arrow(cxL, y_split, y_split - 2.4)
    c.arrow(cxR, y_split, y_split - 2.4)
    y_row = y_split - 2.4

    # --- left stream: AEL identification, event detection ----------------
    yL = c.box(LEFT, 21, ["2.2  Identification of", "aerosol-enhanced layers"],
               ["- backscatter ratio > 1.55,",
                "  standard deviation < 0.1",
                "- cross-polarized SNR > 10",
                "- depolarization ratio \u2264 0.3"], ytop=y_row)

    c.arrow(cxL, yL, yL - GAP + 1.4)
    yL2 = c.box(LEFT, 19, ["2.3  Detection of", "aerosol events"],
                ["daily aerosol index $a(t)$",
                 "monthly robust $z$ scores",
                 "315 event days \u2192 254 events"], ytop=yL - GAP + 1.4)

    # --- right stream: the operational images ----------------------------
    yR = c.box(RIGHT, 21, "PMPL quick-look images", ytop=y_row, face=FACE_ALT,
               lines=["operational product, produced",
                      "independently of 2.2 and 2.3",
                      "three panels,",
                      "0–24 UT, 0–13 km"])

    # --- the join --------------------------------------------------------
    y_join = min(yL2, yR) - 6.2
    ax.plot([cxR, cxR], [yR, y_join], color=EDGE, lw=1.1)
    ax.plot([cxL, cxL], [yL2, y_join], color=EDGE, lw=1.1)
    ax.plot([cxL, cxR], [y_join, y_join], color=EDGE, lw=1.1)
    ax.text(cxF, y_join + 1.5, "joined by the dates of the 254 events",
            ha="center", va="bottom", fontsize=BS - 0.6, style="italic", color=EDGE)
    c.arrow(cxF, y_join, y_join - 3.2)

    # --- the shared chain -------------------------------------------------
    c.y = y_join - 3.2
    y = c.box(FULL, 11, "2.4  Image feature extraction",
              ["ResNet50 pre-trained on ImageNet, no fine-tuning"])
    c.arrow(cxF, y, y - GAP); c.y = y - GAP
    y = c.box(FULL, 8, "Standardization")
    c.arrow(cxF, y, y - GAP); c.y = y - GAP
    y = c.box(FULL, 11, "Principal component analysis",
              ["95% cumulative explained variance (192 components)"])
    c.arrow(cxF, y, y - GAP); c.y = y - GAP
    y = c.box(FULL, 11, "2.5  Clustering", ["$k$-means, $k$ = 2"])

    # regimes
    y_s = y - 2.6
    ax.plot([cxF, cxF], [y, y_s], color=EDGE, lw=1.1)
    ax.plot([cxL, cxR], [y_s, y_s], color=EDGE, lw=1.1)
    c.arrow(cxL, y_s, y_s - 2.4); c.arrow(cxR, y_s, y_s - 2.4)
    yA = c.box(LEFT, 9, "Regime 1", ["deep, 183 events"], ytop=y_s - 2.4)
    yB = c.box(RIGHT, 9, "Regime 2", ["shallow, 71 events"], ytop=y_s - 2.4)

    y_m = yA - 2.6
    ax.plot([cxL, cxL], [yA, y_m], color=EDGE, lw=1.1)
    ax.plot([cxR, cxR], [yB, y_m], color=EDGE, lw=1.1)
    ax.plot([cxL, cxR], [y_m, y_m], color=EDGE, lw=1.1)
    c.arrow(cxF, y_m, y_m - 3.2)

    c.y = y_m - 3.2
    y = c.box(FULL, 13, "2.6  Synoptic analysis",
              ["ERA5 500-hPa geopotential height anomalies,", "composite difference and permutation test"])
    c.arrow(cxF, y, y - GAP); c.y = y - GAP
    y = c.box(FULL, 8, "Interpretation of vertical-structure regimes")

    ax.set_xlim(0, 100); ax.set_ylim(y - 2, 2)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print(f"wrote {out}  (content height {abs(y):.1f} units)")


if __name__ == "__main__":
    main()
