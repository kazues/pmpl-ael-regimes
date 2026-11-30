#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS3_seasonality_duration.py
=============================
Figure S3: seasonality and duration of the detected aerosol events by regime.

(a) monthly occurrence by regime, (b) the regime 2 fraction by month with a
normal-approximation 95% interval, (c) the distribution of event duration.

  python src/figS3_seasonality_duration.py \
      --by-day   outputs/layer_depth/layer_depth_by_day.csv \
      --episodes outputs/detection/aerosol_only_episodes_qabs08.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2 = "#E8820C", "#1F6FB4"          # regime 1 (deep), regime 2 (shallow)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-day", default="outputs/layer_depth/layer_depth_by_day.csv")
    ap.add_argument("--episodes", default="outputs/detection/aerosol_only_episodes_qabs08.csv")
    ap.add_argument("--out", default="outputs/figures/figureS3_seasonality_duration.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    per = pd.read_csv(args.by_day)
    per["date"] = pd.to_datetime(per["date"].astype(str), format="%Y%m%d")
    per["month"] = per["date"].dt.month
    n1 = (per["cluster"] == 1).sum()
    n2 = (per["cluster"] == 0).sum()

    cnt = (per.pivot_table(index="month", columns="cluster", values="date", aggfunc="size")
              .reindex(range(1, 13)).fillna(0).astype(int))
    r2, r1 = cnt[0].to_numpy(), cnt[1].to_numpy()
    tot = r1 + r2
    frac = 100.0 * r2 / tot
    half = 100.0 * 1.96 * np.sqrt((r2 / tot) * (1 - r2 / tot) / tot)
    overall = 100.0 * n2 / (n1 + n2)
    print("monthly regime1:", r1.tolist())
    print("monthly regime2:", r2.tolist())
    print(f"overall regime 2 fraction: {overall:.1f}%")

    epi = pd.read_csv(args.episodes)
    epi["peak_date"] = pd.to_datetime(epi["peak_date"])
    epi = epi.merge(per[["date", "cluster"]], left_on="peak_date", right_on="date", how="inner")
    dmax = int(epi["duration_days"].max())
    days = np.arange(1, dmax + 1)
    d1 = np.array([(epi.loc[epi["cluster"] == 1, "duration_days"] == d).sum() for d in days]) / n1
    d2 = np.array([(epi.loc[epi["cluster"] == 0, "duration_days"] == d).sum() for d in days]) / n2
    print("duration counts regime1:", (d1 * n1).astype(int).tolist(),
          " regime2:", (d2 * n2).astype(int).tolist())

    plt.rcParams.update({"font.family": "Lato", "font.size": 9,
                         "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                         "ytick.major.width": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(10.43, 3.13), dpi=args.dpi)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.215, top=0.865, wspace=0.26)
    x = np.arange(12)

    # (a) monthly occurrence
    a = axes[0]
    a.bar(x, r1, 0.78, color=C1, edgecolor="#1A1A1A", lw=0.5,
          label="Regime 1 (deep)")
    a.bar(x, r2, 0.78, bottom=r1, color=C2, edgecolor="#1A1A1A", lw=0.5,
          label="Regime 2 (shallow)")
    a.set_xticks(x); a.set_xticklabels(MONTHS, rotation=45, ha="right")
    a.set_ylabel("Number of events")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title("(a)  Monthly occurrence", fontsize=10, weight="bold", loc="left", pad=6)

    # (b) regime 2 fraction
    b = axes[1]
    b.axhline(overall, color="#5A6672", ls="--", lw=1.0,
              label=f"Overall ({overall:.0f}%)")
    b.errorbar(x, frac, yerr=half, color=C2, lw=1.2, marker="o", ms=4,
               capsize=0, elinewidth=1.0)
    b.set_xticks(x); b.set_xticklabels(MONTHS, rotation=45, ha="right")
    b.set_ylabel("Regime 2 fraction (%)")
    b.legend(frameon=False, fontsize=8, loc="upper right")
    b.set_title("(b)  Regime 2 fraction", fontsize=10, weight="bold", loc="left", pad=6)

    # (c) episode duration
    c = axes[2]
    c.bar(days - 0.19, d1, 0.36, color=C1, edgecolor="#1A1A1A", lw=0.5,
          label=f"Regime 1 ($n$ = {n1})")
    c.bar(days + 0.19, d2, 0.36, color=C2, edgecolor="#1A1A1A", lw=0.5,
          label=f"Regime 2 ($n$ = {n2})")
    c.set_xticks(days); c.set_xlabel("Episode duration (days)")
    c.set_ylabel("Relative frequency")
    c.legend(frameon=False, fontsize=8, loc="upper right")
    c.set_title("(c)  Episode duration", fontsize=10, weight="bold", loc="left", pad=6)

    for ax in axes:
        ax.grid(True, ls=":", lw=0.5, color="#D4D4D4")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
