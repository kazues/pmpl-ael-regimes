#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_layer_depth_stats.py
=======================
Vertical extent of the aerosol-enhanced ranges of each regime, computed from
the AEL files (atn_aerosol_YYYY), not from the quick-look images (Sect. 3.2,
Fig. 3). Writes layer_depth_by_day.csv, which most later scripts read.

Definitions:

  layer top of an event  the 90th percentile of the altitudes of the AEL
                         ranges on the peak day of the event
                         (--top-quantile changes the 0.90)
  pooled percentile      the 90th percentile of the altitudes of all AEL
                         ranges of a regime, every range weighted equally

Tests reported (all two-sided unless --alternative says otherwise):

  Mann-Whitney U       difference in the *location* of the layer top.
  Levene (Brown-Forsythe, centred on the median)
                       difference in the *spread* of the layer top.
                       Bartlett is printed for reference only (assumes normality).
  Kolmogorov-Smirnov   difference in the whole distribution, for completeness.

("gates" in column names = range bins; the paper calls them "ranges".)

Usage
-----
  python src/09_layer_depth_stats.py \
      --input-dir <AEL_DIR> \
      --clusters  outputs/clustering/cluster_assignments_by_date.csv \
      --out-dir   outputs/layer_depth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_aerosol(path: Path) -> pd.DataFrame:
    """Same reader as src/01_detect_events.py, keeping the altitude column."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns: {path}")
    df = df.iloc[:, :4].copy()
    df.columns = ["doy_frac", "alt_km", "aerosol", "depol"]
    year = int(path.name.split("_")[-1])
    dt = pd.Timestamp(year, 1, 1) + pd.to_timedelta(df["doy_frac"] - 1, unit="D")
    df["date"] = pd.to_datetime(dt).dt.normalize()
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True,
                    help="directory holding atn_aerosol_YYYY")
    ap.add_argument("--pattern", default="atn_aerosol_*")
    ap.add_argument("--clusters", type=Path, required=True,
                    help="cluster_assignments_by_date.csv (columns date, cluster)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/layer_depth"))
    ap.add_argument("--top-quantile", type=float, default=0.90,
                    help="quantile defining the per-day layer top (default 0.90)")
    ap.add_argument("--alternative", default="two-sided",
                    choices=["two-sided", "less", "greater"],
                    help="alternative for the Mann-Whitney test (default two-sided)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        raise FileNotFoundError(f"No input files: {args.input_dir / args.pattern}")
    raw = pd.concat([read_aerosol(f) for f in files], ignore_index=True)
    raw["dkey"] = raw["date"].dt.strftime("%Y%m%d")

    clusters = pd.read_csv(args.clusters, dtype={"date": str})
    if "date" not in clusters.columns:
        clusters = clusters.rename(columns={clusters.columns[0]: "date"})
    clusters["date"] = clusters["date"].str.extract(r"(\d{8})")[0]
    mapping = dict(zip(clusters["date"], clusters["cluster"]))

    gates = raw[raw["dkey"].isin(mapping)].copy()
    gates["cluster"] = gates["dkey"].map(mapping)
    n_dates = gates["dkey"].nunique()
    if n_dates != len(mapping):
        missing = sorted(set(mapping) - set(gates["dkey"]))
        print(f"WARNING: {len(missing)} of {len(mapping)} cluster dates have no gates "
              f"in {args.pattern}: {missing[:10]}{' ...' if len(missing) > 10 else ''}")

    # ---- per-day layer top -------------------------------------------------
    q = args.top_quantile
    per_day = (gates.groupby(["dkey", "cluster"])
               .agg(n_gates=("alt_km", "size"),
                    layer_top_km=("alt_km", lambda s: s.quantile(q)),
                    median_alt_km=("alt_km", "median"),
                    max_alt_km=("alt_km", "max"),
                    mean_atb=("aerosol", "mean"))
               .reset_index()
               .rename(columns={"dkey": "date"}))
    per_day.to_csv(args.out_dir / "layer_depth_by_day.csv", index=False, encoding="utf-8")

    labels = sorted(per_day["cluster"].unique())
    rows = []
    for c in labels:
        g = gates.loc[gates["cluster"] == c, "alt_km"].to_numpy()
        t = per_day.loc[per_day["cluster"] == c, "layer_top_km"].to_numpy()
        rows.append({
            "cluster": int(c),
            "n_days": int(len(t)),
            "n_gates": int(len(g)),
            f"pooled_q{int(q*100)}_km": float(np.percentile(g, q * 100)),
            "pooled_median_km": float(np.median(g)),
            "layer_top_mean_km": float(t.mean()),
            "layer_top_sd_km": float(t.std(ddof=1)),
            "layer_top_median_km": float(np.median(t)),
            "layer_top_iqr_km": float(np.percentile(t, 75) - np.percentile(t, 25)),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "layer_depth_summary.csv", index=False, encoding="utf-8")

    # ---- hypothesis tests --------------------------------------------------
    if len(labels) != 2:
        raise SystemExit(f"Expected two clusters, found {labels}")
    a = per_day.loc[per_day["cluster"] == labels[0], "layer_top_km"].to_numpy()
    b = per_day.loc[per_day["cluster"] == labels[1], "layer_top_km"].to_numpy()

    u_two = stats.mannwhitneyu(a, b, alternative="two-sided")
    u_req = stats.mannwhitneyu(a, b, alternative=args.alternative)
    lev_med = stats.levene(a, b, center="median")     # Brown-Forsythe, robust
    lev_mean = stats.levene(a, b, center="mean")      # classical Levene
    bart = stats.bartlett(a, b)                       # reference only
    ks = stats.ks_2samp(a, b)

    tests = pd.DataFrame([
        {"quantity": "per-day layer top, location", "test": "Mann-Whitney U (two-sided)",
         "statistic": float(u_two.statistic), "p_value": float(u_two.pvalue),
         "n1": len(a), "n2": len(b)},
        {"quantity": "per-day layer top, location",
         "test": f"Mann-Whitney U ({args.alternative})",
         "statistic": float(u_req.statistic), "p_value": float(u_req.pvalue),
         "n1": len(a), "n2": len(b)},
        {"quantity": "per-day layer top, spread",
         "test": "Levene (Brown-Forsythe, centre = median)",
         "statistic": float(lev_med.statistic), "p_value": float(lev_med.pvalue),
         "n1": len(a), "n2": len(b)},
        {"quantity": "per-day layer top, spread", "test": "Levene (centre = mean)",
         "statistic": float(lev_mean.statistic), "p_value": float(lev_mean.pvalue),
         "n1": len(a), "n2": len(b)},
        {"quantity": "per-day layer top, spread",
         "test": "Bartlett (assumes normality -- reference only)",
         "statistic": float(bart.statistic), "p_value": float(bart.pvalue),
         "n1": len(a), "n2": len(b)},
        {"quantity": "per-day layer top, whole distribution",
         "test": "two-sample Kolmogorov-Smirnov",
         "statistic": float(ks.statistic), "p_value": float(ks.pvalue),
         "n1": len(a), "n2": len(b)},
    ])
    tests.to_csv(args.out_dir / "layer_depth_tests.csv", index=False, encoding="utf-8")

    # ---- figure ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    bins = np.arange(0, 5.01, 0.06)
    for c, col in zip(labels, ["C1", "C0"]):
        g = gates.loc[gates["cluster"] == c, "alt_km"]
        axes[0].hist(g, bins=bins, orientation="horizontal", histtype="step",
                     density=True, color=col, label=f"cluster {c} (n={len(g)} gates)")
        axes[0].axhline(np.percentile(g, q * 100), color=col, ls="--", lw=1)
    axes[0].set_ylim(0, 4)
    axes[0].set_ylabel("altitude [km]")
    axes[0].set_xlabel("normalised frequency of aerosol gates")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"vertical distribution (dashed: pooled {int(q*100)}th percentile)",
                      fontsize=10)

    axes[1].boxplot([a, b], tick_labels=[f"cluster {labels[0]}", f"cluster {labels[1]}"],
                    showmeans=True)
    for i, v in enumerate((a, b), start=1):
        axes[1].scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.04, len(v)),
                        v, s=8, alpha=0.35, color="0.4", zorder=0)
    axes[1].set_ylabel(f"per-day layer top ({int(q*100)}th percentile) [km]")
    axes[1].set_title(f"Mann-Whitney p = {u_two.pvalue:.2g} (two-sided)\n"
                      f"Levene p = {lev_med.pvalue:.2g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out_dir / "layer_depth.png", dpi=220)
    plt.close(fig)

    # ---- report ------------------------------------------------------------
    meta = {"n_dates_used": int(n_dates), "top_quantile": q,
            "summary": summary.to_dict(orient="records"),
            "tests": tests.to_dict(orient="records")}
    (args.out_dir / "layer_depth.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(summary.to_string(index=False))
    print()
    print(tests.to_string(index=False))
    print()
    s0, s1 = summary.iloc[0], summary.iloc[1]
    print("--- sentence for Section 3.2 (names the tests) ------------------------")
    print(
        f"Ninety per cent of the aerosol-classified range gates lie below "
        f"{s0[f'pooled_q{int(q*100)}_km']:.2f} km for cluster {int(s0['cluster'])} but below "
        f"{s1[f'pooled_q{int(q*100)}_km']:.2f} km for cluster {int(s1['cluster'])}, and the "
        f"layer top of an individual day, defined as the {int(q*100)}th percentile of the gate "
        f"altitudes observed that day, is {s0['layer_top_mean_km']:.2f} +- "
        f"{s0['layer_top_sd_km']:.2f} km against {s1['layer_top_mean_km']:.2f} +- "
        f"{s1['layer_top_sd_km']:.2f} km. The classes differ in depth (two-sided Mann-Whitney "
        f"U test, U = {u_two.statistic:.0f}, p = {u_two.pvalue:.1g}) and in the day-to-day "
        f"spread of that depth (Levene's test centred on the median, W = "
        f"{lev_med.statistic:.1f}, p = {lev_med.pvalue:.1g})."
    )


if __name__ == "__main__":
    main()
