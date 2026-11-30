#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_table_s2_catalogue.py
========================
Table S2: catalogue of the detected aerosol events.

One row per event (episode), in chronological order, with the episode columns
from 01_detect_events.py, the regime from 05_cluster_images.py, and the layer
geometry on the peak day (the day whose quick-look image was classified):

  n_ranges         number of ranges flagged as aerosol-enhanced on the peak day
  layer_bottom_km  lowest such range (180 m is the lowest altitude analysed)
  layer_top_km     90th percentile of those altitudes (the quantity in Fig. 3b)

Regime 1 (deep) = cluster 1, regime 2 (shallow) = cluster 0.

  python src/11_table_s2_catalogue.py --input-dir <AEL_DIR> \\
      --episodes outputs/detection/aerosol_only_episodes_qabs08.csv \\
      --clusters outputs/clustering/cluster_assignments_by_date.csv \\
      --by-day   outputs/layer_depth/layer_depth_by_day.csv
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path

import pandas as pd

LOWEST_RANGE_KM = 0.18          # incomplete overlap below this altitude


def read_aerosol(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, :3]
    df.columns = ["doy_frac", "alt_km", "aerosol"]
    year = int(path.name.split("_")[-1])
    dt = pd.Timestamp(year, 1, 1) + pd.to_timedelta(df["doy_frac"] - 1, unit="D")
    df["date"] = pd.to_datetime(dt).dt.normalize()
    return df[["date", "alt_km"]]


def base_catalogue(episodes: Path, clusters: Path) -> pd.DataFrame:
    ep = pd.read_csv(episodes).sort_values("start").reset_index(drop=True)
    cl = pd.read_csv(clusters, dtype={"date": str})
    regime = dict(zip(cl["date"], cl["cluster"].map({0: 2, 1: 1})))
    key = pd.to_datetime(ep["peak_date"]).dt.strftime("%Y%m%d")
    t = pd.DataFrame({
        "event_id": [f"E{i + 1:03d}" for i in range(len(ep))],
        "start_date": ep["start"],
        "end_date": ep["end"],
        "duration_days": ep["duration_days"],
        "n_event_days": ep["events"],
        "peak_date": ep["peak_date"],
        "peak_aerosol_index": ep["peak_aerosol"].map(lambda v: float(f"{v:.7g}")),
        "max_robust_z_diff": ep["max_rZ_diff"].round(3),
        "max_robust_z_level": ep["max_rZ_level"].round(3),
        "detection_criterion": ep["types"],
        "regime": key.map(regime),
    })
    if t["regime"].isna().any():
        raise SystemExit(f"{int(t['regime'].isna().sum())} peak dates have no cluster label")
    t["regime"] = t["regime"].astype(int)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory holding atn_aerosol_*")
    ap.add_argument("--episodes", default="outputs/detection/aerosol_only_episodes_qabs08.csv")
    ap.add_argument("--clusters", default="outputs/clustering/cluster_assignments_by_date.csv")
    ap.add_argument("--by-day", default="outputs/layer_depth/layer_depth_by_day.csv")
    ap.add_argument("--out", default="outputs/tables/Table_S2_event_catalogue.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t = base_catalogue(Path(args.episodes), Path(args.clusters))
    t["peak_date"] = pd.to_datetime(t["peak_date"])

    per = pd.read_csv(args.by_day)
    per["date"] = pd.to_datetime(per["date"].astype(str), format="%Y%m%d")

    raw = pd.concat([read_aerosol(Path(f))
                     for f in sorted(glob.glob(f"{args.input_dir}/atn_aerosol_*"))],
                    ignore_index=True)
    bottom = (raw.groupby("date")["alt_km"].min()
                 .rename("layer_bottom_km").reset_index())

    m = t.merge(per[["date", "cluster", "n_gates", "layer_top_km"]],
                left_on="peak_date", right_on="date", how="left")
    m = m.merge(bottom, left_on="peak_date", right_on="date", how="left",
                suffixes=("", "_b"))

    assert m["layer_top_km"].notna().all(), "some events did not join"
    mismatch = int((m["cluster"].map({0: 2, 1: 1}) != m["regime"]).sum())
    print(f"joined {len(m)}/{len(t)} events, regime mismatches: {mismatch}")
    assert mismatch == 0

    m = m.rename(columns={"n_gates": "n_ranges"})
    m["layer_bottom_km"] = m["layer_bottom_km"].round(3)
    m["layer_top_km"] = m["layer_top_km"].round(3)

    cols = [c for c in t.columns if c != "regime"]
    new = cols + ["n_ranges", "layer_bottom_km", "layer_top_km", "regime"]
    m["peak_date"] = m["peak_date"].dt.strftime("%Y-%m-%d")
    m[new].to_csv(out, index=False)
    print(f"wrote {out}  ({len(m)} events, {len(new)} columns)")

    low = m["layer_bottom_km"] <= LOWEST_RANGE_KM + 1e-9
    print("\nevents whose layer reaches the lowest range analysed:\n"
          + m.assign(low=low).groupby("regime")["low"].agg(["sum", "count"]).to_string())
    for r in (1, 2):
        s = m.loc[m["regime"] == r]
        print(f"regime {r}: layer bottom {s['layer_bottom_km'].mean():.3f} "
              f"+/- {s['layer_bottom_km'].std(ddof=1):.3f} km, "
              f"n_ranges median {s['n_ranges'].median():.0f}")


if __name__ == "__main__":
    main()
