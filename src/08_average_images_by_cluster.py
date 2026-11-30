#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_average_images_by_cluster.py
================================
Compute per-cluster mean (and standard-deviation) images from the clustering
outputs of 05_cluster_images.py (Sect. 2.5).

Inputs:
  - cluster_assignments_by_date.csv   # columns: date, cluster, ...
  - date_file_map_used.csv            # columns: date, mod1, mod2, ... (image file paths)

Outputs (under --out_dir):
  - averages/avg_cluster_<id>__<mod>.png       # per-cluster, per-modality mean image
  - (optional) stddevs/std_cluster_<id>__<mod>.png  # per-cluster, per-modality stddev visualization
  - cluster_summary.csv                        # counts per cluster & modality

Usage example:
  python src/08_average_images_by_cluster.py \
    --csv_assign outputs/clustering/cluster_assignments_by_date.csv \
    --csv_map    outputs/clustering/date_file_map_used.csv \
    --out_dir    outputs/clustering/averages \
    --modalities mod1 \
    --size 512 \
    --fit       # pad to square, preserving aspect ratio (else: stretch)
    --std
"""
import argparse, os, sys
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

def parse_modalities(s: str) -> List[str]:
    return [t.strip() for t in s.split(",") if t.strip()]

def load_and_merge(csv_assign: Path, csv_map: Path, mods: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    df_a = pd.read_csv(csv_assign)
    df_m = pd.read_csv(csv_map)
    if "date" not in df_a.columns or "date" not in df_m.columns:
        raise SystemExit("Both CSVs must contain a 'date' column.")
    mod_cols = [c for c in df_m.columns if c.startswith("mod")]
    if mods:
        for m in mods:
            if m not in df_m.columns:
                raise SystemExit(f"Requested modality '{m}' not found. Available: {mod_cols}")
        mod_cols = mods
    if not mod_cols:
        raise SystemExit("No modality columns (mod1, mod2, ...) found in date_file_map_used.csv.")
    df = pd.merge(df_a[["date","cluster"]], df_m[["date"]+mod_cols], on="date", how="inner")
    if df.empty:
        raise SystemExit("No rows after merge. Check that 'date' values match between the two CSVs.")
    return df, mod_cols

def load_image_standardized(path: Path, size: int, fit: bool) -> np.ndarray:
    """Load image, convert to RGB, resize to size x size (fit: keep aspect with padding). Return float32 [0,1]."""
    try:
        im = Image.open(path)
        # use first frame if GIF/multi-frame
        if getattr(im, "is_animated", False):
            im.seek(0)
        im = im.convert("RGB")
        if fit:
            im = ImageOps.contain(im, (size, size))  # preserve aspect, fit into box
            # pad to exact square
            bg = Image.new("RGB", (size, size), (0,0,0))
            x = (size - im.width)//2
            y = (size - im.height)//2
            bg.paste(im, (x,y))
            im = bg
        else:
            im = im.resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return arr
    except Exception:
        return None

def save_image(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr*255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def colorize_std(std_arr: np.ndarray) -> np.ndarray:
    """Map per-pixel std (0..~) to grayscale 0..1 robustly using 98th percentile for upper clip."""
    # std_arr expected in [0..1] scale roughly; still normalize robustly
    finite = np.isfinite(std_arr)
    if not np.any(finite):
        return np.zeros_like(std_arr, dtype=np.float32)
    upper = np.percentile(std_arr[finite], 98.0)
    if upper <= 1e-6:
        upper = 1.0
    norm = np.clip(std_arr / upper, 0, 1).astype(np.float32)
    rgb = np.stack([norm, norm, norm], axis=-1)
    return rgb

def compute_averages(df: pd.DataFrame, mod_cols: List[str], out_dir: Path, size: int, fit: bool, do_std: bool) -> pd.DataFrame:
    records = []
    clusters = sorted(df["cluster"].unique().tolist())
    for cl in clusters:
        sub = df[df["cluster"]==cl]
        for mod in mod_cols:
            paths = [p for p in sub[mod].astype(str).tolist() if p and p != "nan"]
            # load all images for this (cluster, modality)
            acc = None
            acc_sq = None
            n = 0
            for p in paths:
                img = load_image_standardized(Path(p), size=size, fit=fit)
                if img is None:
                    continue
                if acc is None:
                    acc = np.zeros_like(img, dtype=np.float32)
                    if do_std:
                        acc_sq = np.zeros_like(img, dtype=np.float32)
                acc += img
                if do_std:
                    acc_sq += img*img
                n += 1
            if n == 0:
                continue
            mean_img = acc / max(n, 1)
            avg_path = out_dir / "averages" / f"avg_cluster_{cl:02d}__{mod}.png"
            save_image(mean_img, avg_path)

            if do_std:
                var = np.maximum(acc_sq / n - mean_img*mean_img, 0.0)
                std = np.sqrt(var)
                std_rgb = colorize_std(std.mean(axis=2))  # collapse channels to single std map
                std_path = out_dir / "stddevs" / f"std_cluster_{cl:02d}__{mod}.png"
                save_image(std_rgb, std_path)

            records.append({
                "cluster": int(cl),
                "modality": mod,
                "count": int(n),
                "avg_path": str(avg_path)
            })
    out_df = pd.DataFrame.from_records(records).sort_values(["cluster","modality"])
    out_df.to_csv(out_dir / "cluster_summary.csv", index=False, encoding="utf-8")
    return out_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_assign", required=True, help="Path to cluster_assignments_by_date.csv")
    ap.add_argument("--csv_map", required=True, help="Path to date_file_map_used.csv")
    ap.add_argument("--out_dir", required=True, help="Output directory for averages")
    ap.add_argument("--modalities", default=None, help="Comma-separated list like 'mod1,mod2' (default: all mod*)")
    ap.add_argument("--size", type=int, default=512, help="Resize to NxN pixels (default: 512)")
    ap.add_argument("--fit", action="store_true", help="Preserve aspect ratio and pad to square instead of stretching")
    ap.add_argument("--std", action="store_true", help="Also export per-pixel stddev visualization")
    args = ap.parse_args()

    df, mod_cols = load_and_merge(Path(args.csv_assign), Path(args.csv_map),
                                  parse_modalities(args.modalities) if args.modalities else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_averages(df, mod_cols, out_dir, size=args.size, fit=args.fit, do_std=args.std)
    print("Wrote:", out_dir / "cluster_summary.csv")
    print(summary.head())

if __name__ == "__main__":
    main()
