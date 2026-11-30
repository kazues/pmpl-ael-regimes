#!/usr/bin/env python3
"""
fig2_monthly.py
===============
Figure 2: monthly number of aerosol events by regime (stacked bars, by the
peak day of each event), with the regime 2 percentage above each bar and the
polar night (June-August) shaded.

  python src/fig2_monthly.py --by-day outputs/layer_depth/layer_depth_by_day.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

C1, C2 = "#E8820C", "#1F6FB4"          # regime 1 (deep), regime 2 (shallow)
INK = "#1A1A1A"
MONTHS = list("JFMAMJJASOND")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-day", default="outputs/layer_depth/layer_depth_by_day.csv")
    ap.add_argument("--out", default="outputs/figures/figure2.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    plt.rcParams["font.family"] = "Lato"
    per = pd.read_csv(args.by_day)
    per["date"] = pd.to_datetime(per["date"].astype(str), format="%Y%m%d")
    per["month"] = per["date"].dt.month
    cnt = (per.pivot_table(index="month", columns="cluster", values="date", aggfunc="size")
              .reindex(range(1, 13)).fillna(0).astype(int))
    r2, r1 = cnt[0].to_numpy(), cnt[1].to_numpy()
    tot = r1 + r2
    pct = np.rint(100.0 * r2 / tot).astype(int)
    print("regime1:", r1.tolist()); print("regime2:", r2.tolist()); print("pct:", pct.tolist())

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    x = np.arange(12)
    ax.axvspan(4.5, 7.5, color="#EDEDED", zorder=0, lw=0)
    ax.text(6, 32.6, "Polar night\n(June–August)", ha="center", va="center",
            fontsize=8.5, style="italic", color="#444444", zorder=3)
    ax.bar(x, r1, 0.62, color=C1, zorder=2)
    ax.bar(x, r2, 0.62, bottom=r1, color=C2, zorder=2)
    for xi, t, p in zip(x, tot, pct):
        ax.text(xi, t + 0.5, f"{p}%", ha="center", va="bottom", fontsize=8.5,
                weight="bold", color=C2)
    ax.set_xticks(x, MONTHS)
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(0, 35)
    ax.set_xlabel("Month", fontsize=10, weight="bold")
    ax.set_ylabel("Number of events", fontsize=10, weight="bold")
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(color=C1, label="Regime 1 (deep)"),
                       Patch(color=C2, label="Regime 2 (shallow)")],
              loc="upper right", frameon=False, fontsize=9)
    fig.text(0.12, 0.015, "Numbers above the bars denote the monthly proportion (%) of "
             "regime 2 (shallow) in the total events.", fontsize=8.5, color="#14284B")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
