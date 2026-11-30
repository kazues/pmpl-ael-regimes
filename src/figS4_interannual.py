#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS4_interannual.py
====================
Figure S4: interannual variation of the detected aerosol events.

(a) number of events per year by regime, with the number of days with
    observations in each year; (b) the regime 2 fraction per year with a
    normal-approximation 95% interval. The chi-square test of the year x regime
    table (Sect. 3.1) is printed.

  python src/figS4_interannual.py --input-dir <AEL_DIR> \
      --table outputs/tables/Table_S2_event_catalogue.csv
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2 = "#E8820C", "#1F6FB4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory holding atn_aerosol_*")
    ap.add_argument("--table", default="outputs/tables/Table_S2_event_catalogue.csv")
    ap.add_argument("--out", default="outputs/figures/figureS4_interannual.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    t = pd.read_csv(args.table)
    t["year"] = pd.to_datetime(t["peak_date"]).dt.year
    years = np.arange(t["year"].min(), t["year"].max() + 1)
    r1 = np.array([((t.year == y) & (t.regime == 1)).sum() for y in years])
    r2 = np.array([((t.year == y) & (t.regime == 2)).sum() for y in years])
    obs = []
    for y in years:
        d = pd.read_csv(f"{args.input_dir}/atn_aerosol_{y}", sep=r"\s+", header=None, usecols=[0])[0]
        obs.append(int((d.astype(float) // 1).nunique()))
    obs = np.array(obs)
    tot = r1 + r2
    frac = 100 * r2 / tot
    half = 100 * 1.96 * np.sqrt((r2 / tot) * (1 - r2 / tot) / tot)
    overall = 100 * r2.sum() / tot.sum()
    for y, a, b, o in zip(years, r1, r2, obs):
        print(f"{y}: regime1 {a:2d}  regime2 {b:2d}  total {a+b:2d}  observation days {o}")
    try:
        from scipy import stats
        chi2, p, dof, _ = stats.chi2_contingency(np.c_[r1, r2])
        print(f"year x regime: chi2 = {chi2:.2f}, p = {p:.3f}, dof = {dof}")
    except ImportError:
        print("(scipy not available: chi-square test skipped)")

    plt.rcParams.update({"font.family": "Lato", "font.size": 9,
                         "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=args.dpi)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.17, top=0.86, wspace=0.28)
    x = np.arange(len(years))

    a = axes[0]
    a.bar(x, r1, 0.7, color=C1, edgecolor="#1A1A1A", lw=0.5, label="Regime 1 (deep)")
    a.bar(x, r2, 0.7, bottom=r1, color=C2, edgecolor="#1A1A1A", lw=0.5,
          label="Regime 2 (shallow)")
    for xi, n, o in zip(x, tot, obs):
        a.text(xi, n + 0.8, f"{o} d", ha="center", va="bottom", fontsize=6.8, color="#5A6672")
    a.set_xticks(x); a.set_xticklabels(years)
    a.set_ylim(0, max(tot) * 1.32)
    a.set_ylabel("Number of events")
    a.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=1)
    a.set_title("(a)  Events per year", fontsize=10, weight="bold", loc="left", pad=6)

    b = axes[1]
    b.axhline(overall, color="#5A6672", ls="--", lw=1.0, label=f"Overall ({overall:.0f}%)")
    b.errorbar(x, frac, yerr=half, color=C2, lw=1.2, marker="o", ms=4, capsize=0, elinewidth=1.0)
    b.set_xticks(x); b.set_xticklabels(years)
    b.set_ylabel("Regime 2 fraction (%)")
    b.set_ylim(0, 70)
    b.legend(frameon=False, fontsize=7.6, loc="upper right")
    b.set_title("(b)  Regime 2 fraction", fontsize=10, weight="bold", loc="left", pad=6)

    for ax in axes:
        ax.grid(True, ls=":", lw=0.5, color="#D4D4D4"); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
