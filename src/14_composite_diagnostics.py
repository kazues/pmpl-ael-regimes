#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_composite_diagnostics.py
===========================
Read the composite fields written by 13_composite_significance_test.py and print
the numbers needed to describe them correctly in the text.

The point of this script is to keep the description in Section 3.3 tied to the
actual fields rather than to an impression of the figure. In particular it
answers: which cluster carries the larger anomaly, where the extremes are, and
what the field looks like at and around Syowa.

Usage
-----
  python src/14_composite_diagnostics.py --dir outputs/significance
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

SYOWA_LAT, SYOWA_LON = -69.00, 39.58


def describe(da: xr.DataArray, name: str) -> None:
    v = da.values
    lat = da["lat"].values
    lon = da["lon"].values

    j, i = np.unravel_index(np.nanargmin(v), v.shape)
    k, l = np.unravel_index(np.nanargmax(v), v.shape)

    # area-weighted RMS amplitude, a scale-free measure of "how disturbed"
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(v)
    rms = float(np.sqrt(np.nansum(w * v**2) / np.nansum(w)))

    at_syowa = float(da.sel(lat=SYOWA_LAT, lon=SYOWA_LON, method="nearest").values)

    print(f"--- {name}")
    print(f"    minimum        : {v[j, i]:+7.1f} m at {abs(lat[j]):.1f}S, {lon[i]:.1f}E")
    print(f"    maximum        : {v[k, l]:+7.1f} m at {abs(lat[k]):.1f}S, {lon[l]:.1f}E")
    print(f"    area-wtd RMS   : {rms:7.1f} m")
    print(f"    at Syowa       : {at_syowa:+7.1f} m")


def gradient_at_syowa(da: xr.DataArray, name: str, half_width: float = 5.0) -> None:
    """Meridional Z500 difference across Syowa, a crude measure of the local gradient."""
    north = float(da.sel(lat=SYOWA_LAT + half_width, lon=SYOWA_LON, method="nearest").values)
    south = float(da.sel(lat=SYOWA_LAT - half_width, lon=SYOWA_LON, method="nearest").values)
    print(f"    dZ/dy at Syowa : {north - south:+7.1f} m over {2*half_width:.0f} deg lat  ({name})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/significance")
    args = ap.parse_args()
    d = Path(args.dir)

    c0 = xr.open_dataarray(d / "composite_cluster0.nc")
    c1 = xr.open_dataarray(d / "composite_cluster1.nc")
    dd = xr.open_dataset(d / "composite_diff.nc")

    n0 = c0.attrs.get("n_days", "?")
    n1 = c1.attrs.get("n_days", "?")

    print("=" * 68)
    print("Composite anomaly fields (Z500, m)")
    print("=" * 68)
    describe(c0, f"Cluster 0 (n={n0})")
    gradient_at_syowa(c0, "cluster 0")
    print()
    describe(c1, f"Cluster 1 (n={n1})")
    gradient_at_syowa(c1, "cluster 1")
    print()
    describe(dd["diff"], "Difference (cluster 1 - cluster 0)")
    print()

    # Which cluster dominates the difference?
    print("=" * 68)
    print("Contribution to the difference at its negative core")
    print("=" * 68)
    v = dd["diff"].values
    j, i = np.unravel_index(np.nanargmin(v), v.shape)
    lat_c = float(dd["lat"].values[j])
    lon_c = float(dd["lon"].values[i])
    a0 = float(c0.sel(lat=lat_c, lon=lon_c).values)
    a1 = float(c1.sel(lat=lat_c, lon=lon_c).values)
    print(f"core at {abs(lat_c):.1f}S, {lon_c:.1f}E")
    print(f"    cluster 0 : {a0:+7.1f} m")
    print(f"    cluster 1 : {a1:+7.1f} m")
    print(f"    difference: {a1 - a0:+7.1f} m")
    driver = "cluster 0 (positive/ridge)" if abs(a0) > abs(a1) else "cluster 1 (negative/trough)"
    print(f"    dominated by: {driver}")
    print()

    # Significant region
    sig = dd["significant"].values.astype(bool)
    if sig.any():
        lat2, lon2 = np.meshgrid(dd["lat"].values, dd["lon"].values, indexing="ij")
        print("=" * 68)
        print("Significant grid points (FDR q = 0.05)")
        print("=" * 68)
        print(f"    count          : {int(sig.sum())} of {sig.size} ({100*sig.mean():.2f}%)")
        print(f"    latitude range : {abs(lat2[sig]).max():.1f}S .. {abs(lat2[sig]).min():.1f}S")
        print(f"    longitude range: {lon2[sig].min():.1f}E .. {lon2[sig].max():.1f}E")
        pos = sig & (v > 0)
        neg = sig & (v < 0)
        # Either sign class can be empty -- a run in which the whole significant
        # region has one sign is a real and interesting outcome, not an error.
        if neg.any():
            print(f"    negative sign  : {int(neg.sum())} points, min {v[neg].min():+.1f} m")
        else:
            print(f"    negative sign  : 0 points")
        if pos.any():
            print(f"    positive sign  : {int(pos.sum())} points, max {v[pos].max():+.1f} m")
        else:
            print(f"    positive sign  : 0 points")


if __name__ == "__main__":
    main()
