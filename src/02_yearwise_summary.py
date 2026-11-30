#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_yearwise_summary.py
======================
Year-wise summary of the per-year parameter search written by 01_detect_events.py
(Table S1: best parameter set, score, event days, episodes, season coverage and
polar-night detection for each year), plus overall episode statistics.

  python src/02_yearwise_summary.py --input-dir outputs/detection --output-dir outputs/summary
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=Path("outputs"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/summary"))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    search = pd.read_csv(a.input_dir / "aerosol_only_per_year_param_search_qabs08.csv")
    events = pd.read_csv(a.input_dir / "aerosol_only_best_events_by_year_qabs08.csv", parse_dates=["date"])
    episodes = pd.read_csv(a.input_dir / "aerosol_only_best_episodes_by_year_qabs08.csv",
                           parse_dates=["start", "end", "peak_date"])

    best = search.sort_values(["year", "score"], ascending=[True, False]).groupby("year", as_index=False).first()
    counts = events.groupby("year").size().rename("events").reset_index()
    jja = events.assign(JJA_hit=events["season"].eq("JJA")).groupby("year")["JJA_hit"].any().reset_index()
    summary = best.merge(counts, on="year", how="left", suffixes=("_search", ""))
    summary = summary.merge(jja, on="year", how="left")
    n_episodes = episodes.groupby(episodes["peak_date"].dt.year).size().rename("episodes")
    summary = summary.merge(n_episodes, left_on="year", right_index=True, how="left")
    summary.to_csv(a.output_dir / "aerosol_only_yearwise_best_params_summary.csv", index=False)

    stats = pd.DataFrame([{
        "episodes_total": len(episodes),
        "duration_mean": episodes["duration_days"].mean(),
        "duration_median": episodes["duration_days"].median(),
        "duration_max": episodes["duration_days"].max(),
        "peak_aerosol_max": episodes["peak_aerosol"].max(),
    }])
    stats.to_csv(a.output_dir / "aerosol_only_episode_stats.csv", index=False)

    plt.figure(figsize=(10, 6))
    yc = events.groupby("year").size()
    plt.bar(yc.index.astype(str), yc.values)
    plt.xlabel("Year"); plt.ylabel("Events"); plt.title("Per-year Event Counts")
    plt.tight_layout(); plt.savefig(a.output_dir / "plot_per_year_event_counts.png", dpi=300); plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(episodes["duration_days"].dropna(), bins=15)
    plt.xlabel("Duration (days)"); plt.ylabel("Frequency"); plt.title("Episode Duration")
    plt.tight_layout(); plt.savefig(a.output_dir / "plot_episode_duration_hist.png", dpi=300); plt.close()

    plt.figure(figsize=(8, 6))
    sc = events["season"].value_counts().reindex(["DJF", "MAM", "JJA", "SON"]).fillna(0)
    plt.bar(sc.index, sc.values)
    plt.xlabel("Season"); plt.ylabel("Events"); plt.title("Seasonal Event Frequency")
    plt.tight_layout(); plt.savefig(a.output_dir / "plot_seasonal_event_counts.png", dpi=300); plt.close()

    top10 = episodes.nlargest(10, "peak_aerosol")
    top10.to_csv(a.output_dir / "aerosol_top10_peak_episodes.csv", index=False)


if __name__ == "__main__":
    main()
