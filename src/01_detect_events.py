#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_detect_events.py
===================
Detection of aerosol events from the PMPL aerosol-enhanced-layer (AEL) files
(Sect. 2.3 and Text S1 of the paper).

- daily aerosol index a(t): mean attenuated backscatter of the AEL ranges of day t
- day-to-day difference da(t) = a(t) - a(t-1)
- robust z scores (median / MAD) within each calendar month of each year
- OR rule: (a) positive difference spike  Z(da) > z_diff, da > 0 and |da| >= the
  q_abs quantile of |da| of that year;  (b) level anomaly  Z(a) > k_level
- event days separated by at most --max-gap days are merged into episodes (events)
- per-year grid search of (z_diff, k_level, q_abs) over 48 sets (Table S1)

The published analysis uses (z_diff, k_level, q_abs) = (1.6, 1.8, 0.7), which is
what the per-year search selects in every year; pass these values explicitly.
The command-line defaults (1.8, 2.0, 0.8) are the stricter setting of the
sensitivity test in Text S1. The "qabs08" in the output file names is historical
and does not reflect the q_abs actually used.

Input: one whitespace-separated file per year, atn_aerosol_YYYY, with columns
fractional day of year, altitude [km], attenuated backscatter, depolarization
ratio (only the AEL ranges are listed).

Usage
-----
  python src/01_detect_events.py --input-dir <AEL_DIR> --output-dir outputs/detection \
      --z-diff 1.6 --k-level 1.8 --q-abs 0.7
"""
from __future__ import annotations

import argparse
import calendar
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_aerosol(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns: {path}")
    df = df.iloc[:, :4].copy()
    df.columns = ["doy_frac", "alt_km", "aerosol", "extra"]
    year = int(path.name.split("_")[-1])
    dt = pd.Timestamp(year, 1, 1) + pd.to_timedelta(df["doy_frac"] - 1, unit="D")
    df["date"] = pd.to_datetime(dt).dt.normalize()
    df["year"] = year
    return df[["year", "date", "aerosol"]]


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def robust_z_series(x: pd.Series) -> pd.Series:
    values = x.to_numpy(dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(np.nan, index=x.index, dtype=float)
    return 0.6745 * (x - median) / mad


def prepare_daily(files: list[Path]) -> pd.DataFrame:
    raw = pd.concat([read_aerosol(f) for f in files], ignore_index=True)
    daily = raw.groupby(["year", "date"], as_index=False)["aerosol"].mean()
    daily = daily.sort_values(["year", "date"]).reset_index(drop=True)
    daily["month"] = daily["date"].dt.month
    daily["doy"] = daily["date"].dt.dayofyear
    daily["season"] = daily["month"].map(season_from_month)
    return daily


def detect_events(base_df: pd.DataFrame, z_diff: float, k_level: float, q_abs: float) -> pd.DataFrame:
    df = base_df.copy()
    df["diff"] = df.groupby("year")["aerosol"].diff()
    df["rZ_diff"] = df.groupby(["year", "month"], group_keys=False)["diff"].apply(robust_z_series)
    df["rZ_level"] = df.groupby(["year", "month"], group_keys=False)["aerosol"].apply(robust_z_series)

    thresholds = (
        df.groupby("year")["diff"]
        .apply(lambda s: np.nanquantile(np.abs(s.dropna()), q_abs) if s.notna().any() else np.nan)
        .to_dict()
    )
    df["abs_floor"] = df["year"].map(thresholds)

    cond_diff = (
        (df["rZ_diff"].abs() > z_diff)
        & (df["diff"] > 0)
        & (df["diff"].abs() >= df["abs_floor"])
    )
    cond_level = df["rZ_level"] > k_level
    df["is_event"] = (cond_diff | cond_level) & df["aerosol"].notna()
    df["event_type"] = np.select(
        [cond_diff & cond_level, cond_diff, cond_level],
        ["both", "diff_spike", "level_anom"],
        default="none",
    )
    return df


def merge_episodes(events: pd.DataFrame, max_gap_days: int = 1) -> pd.DataFrame:
    columns = ["year", "start", "end", "duration_days", "events", "peak_date",
               "peak_aerosol", "max_rZ_diff", "max_rZ_level", "sum_diff", "types"]
    if events.empty:
        return pd.DataFrame(columns=columns)

    records: list[dict] = []
    for year, group in events.sort_values("date").groupby("year"):
        group = group.reset_index(drop=True)
        start_idx = 0
        while start_idx < len(group):
            end_idx = start_idx
            while end_idx + 1 < len(group):
                gap = (group.loc[end_idx + 1, "date"] - group.loc[end_idx, "date"]).days
                if gap <= max_gap_days:
                    end_idx += 1
                else:
                    break
            segment = group.iloc[start_idx:end_idx + 1]
            peak = segment.loc[segment["aerosol"].idxmax()]
            start = segment["date"].min()
            end = segment["date"].max()
            records.append({
                "year": year,
                "start": start,
                "end": end,
                "duration_days": (end - start).days + 1,
                "events": len(segment),
                "peak_date": peak["date"],
                "peak_aerosol": peak["aerosol"],
                "max_rZ_diff": segment["rZ_diff"].max(),
                "max_rZ_level": segment["rZ_level"].max(),
                "sum_diff": segment["diff"].sum(),
                "types": ",".join(sorted(segment["event_type"].unique())),
            })
            start_idx = end_idx + 1
    return pd.DataFrame(records, columns=columns)


def score_single_year(detected: pd.DataFrame) -> tuple[float, dict]:
    events = detected[detected["is_event"]]
    total = len(events)
    total_norm = np.clip((total - 5) / 95, 0, 1)
    coverage = events["season"].nunique() / 4 if total else 0.0
    winter = float((events["season"] == "JJA").any()) if total else 0.0
    harmonic = 2 * total_norm * coverage / (total_norm + coverage) if total_norm and coverage else 0.0
    return harmonic + 0.2 * winter, {"events": total, "season_cov": coverage, "winter": winter}


def save_plot(daily: pd.DataFrame, events: pd.DataFrame, path: Path, title: str) -> None:
    plt.figure(figsize=(12, 6))
    for year, segment in daily.groupby("year"):
        plt.plot(segment["date"], segment["aerosol"], alpha=0.6, label=str(year))
    plt.scatter(events["date"], events["aerosol"], s=20, label="Events")
    positive = daily.loc[daily["aerosol"] > 0, "aerosol"]
    if not positive.empty:
        plt.yscale("log")
    plt.xlabel("Date")
    plt.ylabel("Aerosol")
    plt.title(title)
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("."))
    parser.add_argument("--pattern", default="atn_aerosol_*")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--z-diff", type=float, default=1.8)
    parser.add_argument("--k-level", type=float, default=2.0)
    parser.add_argument("--q-abs", type=float, default=0.8)
    parser.add_argument("--max-gap", type=int, default=1)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        raise FileNotFoundError(f"No input files: {args.input_dir / args.pattern}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    daily = prepare_daily(files)
    detected = detect_events(daily, args.z_diff, args.k_level, args.q_abs)
    events = detected[detected["is_event"]].copy()
    episodes = merge_episodes(events, args.max_gap)

    events.to_csv(args.output_dir / "aerosol_only_events_qabs08.csv", index=False)
    episodes.to_csv(args.output_dir / "aerosol_only_episodes_qabs08.csv", index=False)
    save_plot(daily, events, args.output_dir / "aerosol_only_events_qabs08_timeseries.png",
              "Aerosol-only Events (q_abs=0.8)")

    grid = product([1.6, 1.8, 2.0, 2.2], [1.8, 2.0, 2.2, 2.5], [0.7, 0.8, 0.9])
    search_rows = []
    best_events = []
    best_episodes = []
    for year, year_df in daily.groupby("year"):
        candidates = []
        for z_diff, k_level, q_abs in grid:
            det = detect_events(year_df, z_diff, k_level, q_abs)
            score, parts = score_single_year(det)
            candidates.append({"year": year, "z_diff": z_diff, "k_level": k_level,
                               "q_abs": q_abs, "score": score, **parts})
        # recreate product iterator for next year
        grid = product([1.6, 1.8, 2.0, 2.2], [1.8, 2.0, 2.2, 2.5], [0.7, 0.8, 0.9])
        candidate_df = pd.DataFrame(candidates).sort_values("score", ascending=False).reset_index(drop=True)
        candidate_df["rank"] = np.arange(1, len(candidate_df) + 1)
        search_rows.append(candidate_df)
        best = candidate_df.iloc[0]
        det = detect_events(year_df, best.z_diff, best.k_level, best.q_abs)
        ev = det[det["is_event"]].copy()
        best_events.append(ev)
        best_episodes.append(merge_episodes(ev, args.max_gap))

    search = pd.concat(search_rows, ignore_index=True)
    yearly_events = pd.concat(best_events, ignore_index=True)
    yearly_episodes = pd.concat(best_episodes, ignore_index=True)
    search.to_csv(args.output_dir / "aerosol_only_per_year_param_search_qabs08.csv", index=False)
    yearly_events.to_csv(args.output_dir / "aerosol_only_best_events_by_year_qabs08.csv", index=False)
    yearly_episodes.to_csv(args.output_dir / "aerosol_only_best_episodes_by_year_qabs08.csv", index=False)
    save_plot(daily, yearly_events,
              args.output_dir / "aerosol_only_events_peryear_timeseries_qabs08.png",
              "Aerosol Events: Per-year Optimization")


if __name__ == "__main__":
    main()
