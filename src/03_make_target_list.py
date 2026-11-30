#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_make_target_list.py
======================
Turn an episode table from 01_detect_events.py into the date list that the
clustering step expects.

One date per episode is emitted, by default the day on which the daily aerosol
index reaches its maximum within the episode. That is the choice made for the
published analysis: all 254 classified dates match the `peak_date` column,
not `start` (223/254) and not `end` (237/254).

Dates are written as YYYYMMDD because the clustering scripts locate images by
searching filenames for an 8-digit token.

Usage
-----
  python src/03_make_target_list.py \
      --episodes outputs/detection/aerosol_only_episodes_qabs08.csv \
      --out      outputs/detection/target_list.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--column", default="peak_date", choices=["peak_date", "start", "end"])
    args = ap.parse_args()

    df = pd.read_csv(args.episodes)
    if args.column not in df.columns:
        raise SystemExit(f"Column '{args.column}' not in {args.episodes}. "
                         f"Available: {list(df.columns)}")

    dates = pd.to_datetime(df[args.column]).dt.strftime("%Y%m%d").sort_values().unique()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(dates) + "\n", encoding="utf-8")

    print(f"{len(df)} episodes -> {len(dates)} unique dates ({args.column})")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
