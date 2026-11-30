#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig3_vertical_structure.py
==========================
Figure 3: vertical characteristics of the two regimes.

(a) vertical distribution of the aerosol-enhanced ranges of each regime, with
    the pooled 90th-percentile altitude; (b) violin and box plots of the
    layer-top altitude of each event.

  python src/fig3_vertical_structure.py \
      --input-dir <AEL_DIR> --by-day outputs/layer_depth/layer_depth_by_day.csv
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2 = "#E8820C", "#1F6FB4"          # regime 1 (deep), regime 2 (shallow)
F1, F2 = "#FBE3C7", "#CFE0F2"
BIN = 0.15                              # 5 range gates
ALT_MAX = 3.7


def read_aerosol(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, :3]
    df.columns = ["doy_frac", "alt_km", "aerosol"]
    year = int(path.name.split("_")[-1])
    dt = pd.Timestamp(year, 1, 1) + pd.to_timedelta(df["doy_frac"] - 1, unit="D")
    df["date"] = pd.to_datetime(dt).dt.normalize()
    return df[["date", "alt_km"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory holding atn_aerosol_*")
    ap.add_argument("--by-day", default="outputs/layer_depth/layer_depth_by_day.csv")
    ap.add_argument("--out", default="outputs/figures/figure3.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    per = pd.read_csv(args.by_day)
    per["date"] = pd.to_datetime(per["date"].astype(str), format="%Y%m%d")

    raw = pd.concat([read_aerosol(Path(f))
                     for f in sorted(glob.glob(f"{args.input_dir}/atn_aerosol_*"))],
                    ignore_index=True)
    raw = raw.merge(per[["date", "cluster"]], on="date", how="inner")

    plt.rcParams.update({"font.family": "Lato", "font.size": 7.2,
                         "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                         "ytick.major.width": 0.7, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5})
    fig = plt.figure(figsize=(5.4, 2.55), dpi=args.dpi)
    axa = fig.add_axes([0.075, 0.215, 0.385, 0.590])
    axb = fig.add_axes([0.625, 0.215, 0.345, 0.590])

    # --- (a) vertical distribution ---------------------------------------
    edges = np.arange(0.18, ALT_MAX + BIN, BIN)
    mid = 0.5 * (edges[:-1] + edges[1:])
    for cl, col, fc, lab in ((1, C1, F1, "Regime 1 (deep)"),
                             (0, C2, F2, "Regime 2 (shallow)")):
        a = raw.loc[raw["cluster"] == cl, "alt_km"].to_numpy()
        d, _ = np.histogram(a, bins=edges, density=True)
        n = int((per["cluster"] == cl).sum())
        axa.fill_betweenx(mid, 0, d, color=fc, zorder=1)
        axa.plot(d, mid, color=col, lw=1.4, zorder=3,
                 label=f"{lab}   ($n$ = {n} events)")
        q90 = np.percentile(a, 90)
        axa.axhline(q90, color=col, ls=":", lw=1.1, zorder=2)
        axa.text(0.985, q90 + 0.06, f"{q90:.1f} km", color=col,
                 transform=axa.get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=6.8)
        print(f"regime {'1 (deep)' if cl else '2 (shallow)'}: "
              f"n_events={n}  n_ranges={len(a)}  pooled q90={q90:.2f} km")

    axa.set_ylim(0, ALT_MAX); axa.set_xlim(0, None)
    axa.set_xlabel("Fraction of aerosol ranges per km", labelpad=2)
    axa.set_ylabel("Altitude (km a.g.l.)", labelpad=2)
    axa.legend(frameon=False, fontsize=6.2, loc="upper right",
               handlelength=1.3, borderaxespad=0.1, labelspacing=0.35)
    axa.text(0.0, 1.21, "(a)  Vertical distribution of aerosol layers",
             transform=axa.transAxes, fontsize=7.8, weight="bold")
    axa.text(0.985, 0.56, "dotted = 90th percentile", transform=axa.transAxes,
             ha="right", fontsize=6.2, color="#5A6672")

    # --- (b) layer top per event -----------------------------------------
    groups, cols, faces, labels = [], [], [], []
    for cl, col, fc, lab in ((0, C2, F2, "Regime 2\n(shallow)"),
                             (1, C1, F1, "Regime 1\n(deep)")):
        v = per.loc[per["cluster"] == cl, "layer_top_km"].to_numpy()
        groups.append(v); cols.append(col); faces.append(fc)
        labels.append(f"{lab}\n{v.mean():.2f} $\\pm$ {v.std(ddof=1):.2f} km")
        print(f"cluster {cl}: layer top {v.mean():.3f} +/- {v.std(ddof=1):.3f} km")

    vp = axb.violinplot(groups, positions=[1, 2], widths=0.78,
                        showmeans=False, showextrema=False, showmedians=False)
    for body, col, fc in zip(vp["bodies"], cols, faces):
        body.set_facecolor(fc); body.set_edgecolor(col)
        body.set_linewidth(1.1); body.set_alpha(1.0)
    bp = axb.boxplot(groups, positions=[1, 2], widths=0.22, patch_artist=True,
                     medianprops=dict(color="white", lw=1.3),
                     whiskerprops=dict(color="#1A1A1A", lw=0.9),
                     capprops=dict(color="#1A1A1A", lw=0.9), showfliers=False)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col); patch.set_edgecolor(col)

    axb.set_xlim(0.45, 2.55); axb.set_ylim(0, 4.5)
    axb.set_xticks([1, 2]); axb.set_xticklabels(labels, fontsize=6.4)
    for t, col in zip(axb.get_xticklabels(), cols):
        t.set_color(col)
    axb.tick_params(axis="x", length=0, pad=3)
    axb.set_ylabel("Layer-top altitude (km a.g.l.)", labelpad=2)
    axb.text(0.0, 1.21, "(b)  Distribution of event layer-top altitude",
             transform=axb.transAxes, fontsize=7.8, weight="bold")
    axb.text(0.0, 1.145,
             "Higher altitude:  Mann–Whitney $U$, $p$ = 7.4 × 10$^{-6}$\n"
             "Greater variability:  Brown–Forsythe, $p$ = 1.1 × 10$^{-4}$",
             transform=axb.transAxes, ha="left", va="top", fontsize=6.4)

    for ax in (axa, axb):
        ax.spines[["top", "right"]].set_visible(False)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
