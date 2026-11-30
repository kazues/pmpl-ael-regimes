#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_regime_statistics.py
=======================
Statistical comparisons of the two regimes quoted in Sects. 3.1-3.2 and in
Tables S3, S4 and S7.

  Table S3   monthly distribution of the events by regime; chi-square tests of
             season x regime and month x regime; Mann-Whitney U test of the
             event duration
  Sect. 3.2  layer-top contrast for single-day events only; seasonal-composition
             checks (percentile rank within season, Mann-Whitney U; absolute
             deviation from the season-and-regime median, Brown-Forsythe)
  Table S4   layer top of the two regimes within each season
  Table S7   layer-top comparison restricted to days with at least 5, 10 or 20
             aerosol-enhanced ranges

Regime 1 (deep) = cluster 1 and regime 2 (shallow) = cluster 0 of the published
clustering. Seasons are taken from the peak day of each event (DJF, MAM, JJA,
SON). "Brown-Forsythe" is Levene's test centred on the median.

Inputs
  --by-day    layer_depth_by_day.csv from 09_layer_depth_stats.py
              (columns date, cluster, n_gates, layer_top_km, ...)
  --episodes  aerosol_only_episodes_qabs08.csv from 01_detect_events.py

Usage
-----
  python src/10_regime_statistics.py \\
      --by-day   outputs/layer_depth/layer_depth_by_day.csv \\
      --episodes outputs/detection/aerosol_only_episodes_qabs08.csv \\
      --out-dir  outputs/tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASONS = ["DJF", "MAM", "JJA", "SON"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def compare(a: pd.Series, b: pd.Series) -> dict:
    """Two-sided Mann-Whitney U (location) and Brown-Forsythe (spread).
    a = regime 1, b = regime 2. U is reported for regime 2, as in the paper."""
    mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    bf = stats.levene(a, b, center="median")
    return {"n_regime1": len(a), "n_regime2": len(b),
            "regime1_mean_km": a.mean(), "regime1_sd_km": a.std(ddof=1),
            "regime2_mean_km": b.mean(), "regime2_sd_km": b.std(ddof=1),
            "mannwhitney_U": mw.statistic, "mannwhitney_p": mw.pvalue,
            "brown_forsythe_W": bf.statistic, "brown_forsythe_p": bf.pvalue}


def fmt(r: dict) -> str:
    return (f"n = {r['n_regime1']} / {r['n_regime2']};  "
            f"{r['regime1_mean_km']:.2f} +/- {r['regime1_sd_km']:.2f} vs "
            f"{r['regime2_mean_km']:.2f} +/- {r['regime2_sd_km']:.2f} km;  "
            f"MWU U = {r['mannwhitney_U']:.1f}, p = {r['mannwhitney_p']:.2g};  "
            f"BF W = {r['brown_forsythe_W']:.2f}, p = {r['brown_forsythe_p']:.2g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-day", type=Path, default=Path("outputs/layer_depth/layer_depth_by_day.csv"))
    ap.add_argument("--episodes", type=Path,
                    default=Path("outputs/detection/aerosol_only_episodes_qabs08.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/tables"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.by_day, dtype={"date": str})
    ep = pd.read_csv(args.episodes)
    ep["date"] = pd.to_datetime(ep["peak_date"]).dt.strftime("%Y%m%d")
    d = d.merge(ep[["date", "duration_days"]], on="date", how="left")
    if d["duration_days"].isna().any():
        raise SystemExit("some classified dates are not peak dates of the episode table")
    d["regime"] = np.where(d["cluster"] == 1, 1, 2)
    d["month"] = d["date"].str[4:6].astype(int)
    d["season"] = d["month"].map(SEASON)
    r1, r2 = d[d.regime == 1], d[d.regime == 2]
    lines: list[str] = []

    # ---------------------------------------------------------- Table S3
    month = pd.crosstab(d["month"], d["regime"]).reindex(range(1, 13), fill_value=0)
    t3 = pd.DataFrame({"month": MONTHS, "regime1": month[1].values, "regime2": month[2].values})
    t3["total"] = t3.regime1 + t3.regime2
    t3["regime2_fraction_pct"] = (100 * t3.regime2 / t3.total).round(0).astype(int)
    t3.to_csv(args.out_dir / "table_s3_monthly_by_regime.csv", index=False)
    season = pd.crosstab(d["season"], d["regime"]).reindex(SEASONS)
    chi_s = stats.chi2_contingency(season)
    chi_m = stats.chi2_contingency(month)
    dur = stats.mannwhitneyu(r1.duration_days, r2.duration_days, alternative="two-sided")
    lines += ["Table S3",
              t3.to_string(index=False),
              "season x regime (regime 1 / 2): " + ", ".join(
                  f"{s} {season.loc[s, 1]}/{season.loc[s, 2]}" for s in SEASONS),
              f"  chi2 = {chi_s[0]:.2f}, p = {chi_s[1]:.3f}, dof = {chi_s[2]}",
              f"month x regime: chi2 = {chi_m[0]:.2f}, p = {chi_m[1]:.3f}, dof = {chi_m[2]}",
              f"mean duration: regime 1 {r1.duration_days.mean():.2f}, regime 2 "
              f"{r2.duration_days.mean():.2f} days; MWU p = {dur.pvalue:.3f}", ""]

    # ---------------------------------------------------------- Sect. 3.2
    allc = compare(r1.layer_top_km, r2.layer_top_km)
    one = d[d.duration_days == 1]
    single = compare(one[one.regime == 1].layer_top_km, one[one.regime == 2].layer_top_km)
    d["pct_rank"] = (d.groupby("season")["layer_top_km"].rank()
                     / d.groupby("season")["layer_top_km"].transform("size"))
    p_rank = stats.mannwhitneyu(d[d.regime == 1].pct_rank, d[d.regime == 2].pct_rank,
                                alternative="two-sided").pvalue
    d["abs_dev"] = (d["layer_top_km"]
                    - d.groupby(["season", "regime"])["layer_top_km"].transform("median")).abs()
    # Brown-Forsythe = one-way ANOVA on absolute deviations from the group median;
    # here the median is that of each season-and-regime group.
    p_dev = stats.f_oneway(d[d.regime == 1].abs_dev, d[d.regime == 2].abs_dev).pvalue
    lines += ["Sect. 3.2",
              "all events      : " + fmt(allc),
              "single-day only : " + fmt(single),
              f"percentile rank within season, MWU p = {p_rank:.2g}",
              f"abs. deviation from season-and-regime median, Brown-Forsythe p = {p_dev:.2g}", ""]

    # ---------------------------------------------------------- Table S4
    rows = []
    for s in SEASONS:
        x = d[d.season == s]
        rows.append({"season": s, **compare(x[x.regime == 1].layer_top_km,
                                             x[x.regime == 2].layer_top_km)})
    t4 = pd.DataFrame(rows)
    t4.to_csv(args.out_dir / "table_s4_layer_top_by_season.csv", index=False)
    lines += ["Table S4"] + [f"{r['season']}: " + fmt(r) for r in rows] + [""]

    # ---------------------------------------------------------- Table S7
    rows = []
    for nmin in (1, 5, 10, 20):
        x = d[d.n_gates >= nmin]
        rows.append({"min_ranges": nmin, **compare(x[x.regime == 1].layer_top_km,
                                                   x[x.regime == 2].layer_top_km)})
    t7 = pd.DataFrame(rows)
    t7.to_csv(args.out_dir / "table_s7_min_ranges.csv", index=False)
    lines += ["Table S7 (min_ranges = 1 is 'all days')"] + \
             [f">= {r['min_ranges']:2d}: " + fmt(r) for r in rows]
    lines += [f"days with < 10 ranges: regime 1 {100 * (r1.n_gates < 10).mean():.1f}%, "
              f"regime 2 {100 * (r2.n_gates < 10).mean():.1f}%; "
              f"total {(d.n_gates < 10).sum()}, single range {(d.n_gates == 1).sum()}"]

    text = "\n".join(lines)
    (args.out_dir / "regime_statistics.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
