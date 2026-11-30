#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_composite_significance_test.py
=================================
ERA5 500 hPa geopotential height composites for the two regimes (Sect. 2.6,
Text S3, Fig. 4),
with an episode-block permutation test and Benjamini-Hochberg FDR control.

Why a permutation test (and not a plain t-test)?
------------------------------------------------
1. Composite days are NOT independent: detected aerosol events form episodes of
   up to 5 consecutive days, so daily Z500 fields are strongly autocorrelated.
   Permuting *episodes* (blocks) instead of days preserves that autocorrelation
   under the null hypothesis.
2. Z500 anomalies are spatially correlated, so testing thousands of grid points
   at alpha=0.05 yields many false positives. We therefore control the false
   discovery rate (Benjamini & Hochberg 1995) as recommended by Wilks (2016)
   for field significance in the atmospheric sciences.

Outputs
-------
  <out>/composite_cluster0.nc / composite_cluster1.nc / composite_diff.nc
  <out>/z500_composite_quicklook.png  quick-look 3-panel figure (Fig. 4 itself: src/fig4_composites.py)
  <out>/significance_summary.csv    grid-point statistics
  <out>/manuscript_snippet.txt      numbers + a ready-to-edit methods sentence

Usage
-----
  python src/13_composite_significance_test.py \
      --era5_glob "<ERA5_DIR>/reanalysis-era5-pressure-levels_*.nc" \
      --clusters  outputs/clustering/cluster_assignments_by_date.csv \
      --out       outputs/significance

  # optional
      --hour 12               # UTC hour used for the daily composite (default 12)
      --level 500             # pressure level in hPa (default 500)
      --lat_max -40           # northern edge of the domain (default -40)
      --n_perm 10000          # permutation iterations (default 10000)
      --fdr 0.05              # FDR level q (default 0.05)
      --anomaly seasonal      # 'seasonal' (default), 'none'
                              #   seasonal: subtract the day-of-year climatology
                              #             computed from the full ERA5 record

Requirements
------------
  numpy, pandas, xarray, netCDF4, scipy, matplotlib   (cartopy optional)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

G0 = 9.80665  # m s-2, standard gravity used to convert geopotential -> height


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def open_era5(era5_glob: str, level: float, hour: int, lat_max: float) -> xr.DataArray:
    """Open ERA5 pressure-level files and return Z500 [m] on a daily time axis."""
    files = sorted(Path().glob(era5_glob)) if not Path(era5_glob).is_absolute() \
        else sorted(Path(era5_glob).parent.glob(Path(era5_glob).name))
    if not files:
        raise SystemExit(f"No files matched: {era5_glob}")
    try:
        ds = xr.open_mfdataset([str(f) for f in files], combine="by_coords", parallel=False)
    except ImportError:
        # dask is not installed -- fall back to eager loading and concatenation
        print("[note] dask not available; loading files eagerly.", file=sys.stderr)
        parts = [xr.open_dataset(str(f)) for f in files]
        if len(parts) == 1:
            ds = parts[0]
        else:
            tdim = next((d for d in ("valid_time", "time") if d in parts[0].dims), "time")
            ds = xr.concat(parts, dim=tdim).sortby(tdim)

    # --- variable name: ERA5 uses 'z' (geopotential, m2 s-2)
    varname = next((v for v in ("z", "geopotential", "z500", "gh") if v in ds), None)
    if varname is None:
        raise SystemExit(f"No geopotential variable found. Available: {list(ds.data_vars)}")
    da = ds[varname]

    # --- dimension names differ between CDS API versions
    rename = {}
    for cand, std in (("valid_time", "time"), ("latitude", "lat"), ("longitude", "lon"),
                      ("pressure_level", "level"), ("isobaricInhPa", "level")):
        if cand in da.dims or cand in da.coords:
            rename[cand] = std
    da = da.rename(rename)

    # --- select the pressure level
    if "level" in da.dims:
        da = da.sel(level=level, method="nearest").drop_vars("level", errors="ignore")

    # --- select the analysis hour, then collapse to daily
    da = da.sel(time=da["time"].dt.hour == hour)
    da = da.assign_coords(time=da["time"].dt.floor("D"))

    # --- geopotential -> geopotential height
    if da.attrs.get("units", "").replace(" ", "") in ("m2s-2", "m**2s**-2", "m2/s2"):
        da = da / G0
    elif float(np.nanmax(np.abs(da.isel(time=0).values))) > 1.0e4:
        # units attribute missing but magnitude says geopotential
        da = da / G0
    da.attrs["units"] = "m"
    da.name = "z500"

    # --- restrict to the Southern Hemisphere domain
    lat = da["lat"]
    da = da.sel(lat=lat[lat <= lat_max]) if float(lat[0]) > float(lat[-1]) else da.sel(lat=slice(None, lat_max))

    return da.load()


def read_clusters(path: str) -> pd.DataFrame:
    """Read the k-means assignment table -> DataFrame[date(datetime64), cluster(int)]."""
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "day", "yyyymmdd")), df.columns[0])
    clus_col = next((c for c in df.columns if "cluster" in c.lower()), None)
    if clus_col is None:
        raise SystemExit(f"No cluster column found in {path}. Columns: {list(df.columns)}")

    dates = df[date_col].astype(str).str.extract(r"(\d{8})")[0]
    out = pd.DataFrame({"date": pd.to_datetime(dates, format="%Y%m%d"),
                        "cluster": df[clus_col].astype(int)}).dropna()
    return out.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------
# Episode blocking
# --------------------------------------------------------------------------
def assign_episodes(dates: pd.Series, gap_days: int = 1) -> np.ndarray:
    """
    Group dates into episodes. A new episode starts when the gap from the
    previous date exceeds `gap_days`. Matches the episode definition used in
    the event-detection step (consecutive / adjacent event days are merged).
    """
    d = pd.to_datetime(pd.Series(dates).values)
    gaps = np.diff(d.values).astype("timedelta64[D]").astype(int)
    return np.concatenate([[0], np.cumsum(gaps > gap_days)])


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def permutation_test(field: np.ndarray, labels: np.ndarray, episodes: np.ndarray,
                     n_perm: int, seed: int = 42):
    """
    Episode-block permutation test of the composite difference (c1 - c0).

    field    : (n_days, n_lat, n_lon)
    labels   : (n_days,) values in {0, 1}
    episodes : (n_days,) episode id -- labels are permuted at the episode level

    Returns (diff_obs, p_two_sided).
    """
    rng = np.random.default_rng(seed)

    m1 = labels == 1
    m0 = labels == 0
    diff_obs = field[m1].mean(axis=0) - field[m0].mean(axis=0)

    # one label per episode (episodes are internally homogeneous by construction;
    # if not, the majority label is used and a warning is printed)
    ep_ids = np.unique(episodes)
    ep_labels = np.empty(ep_ids.size, dtype=int)
    ep_sizes = np.empty(ep_ids.size, dtype=int)
    mixed = 0
    for i, e in enumerate(ep_ids):
        sel = episodes == e
        vals = labels[sel]
        ep_sizes[i] = sel.sum()
        ep_labels[i] = np.bincount(vals).argmax()
        if len(np.unique(vals)) > 1:
            mixed += 1
    if mixed:
        print(f"[note] {mixed}/{ep_ids.size} episodes contain both clusters; "
              f"the majority label was used for permutation.", file=sys.stderr)

    # pre-compute per-episode sums so each permutation is a cheap weighted mean
    ep_sum = np.stack([field[episodes == e].sum(axis=0) for e in ep_ids])  # (n_ep, lat, lon)

    count = np.zeros(field.shape[1:], dtype=np.int64)
    a = np.abs(diff_obs)
    for _ in range(n_perm):
        perm = rng.permutation(ep_labels)
        w1 = perm == 1
        n1 = ep_sizes[w1].sum()
        n0 = ep_sizes[~w1].sum()
        if n1 == 0 or n0 == 0:
            continue
        d = ep_sum[w1].sum(axis=0) / n1 - ep_sum[~w1].sum(axis=0) / n0
        count += (np.abs(d) >= a)

    p = (count + 1.0) / (n_perm + 1.0)  # add-one correction, never exactly 0
    return diff_obs, p


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, float]:
    """Return (boolean mask of rejected nulls, p-value threshold) at FDR level q."""
    flat = p.ravel()
    n = flat.size
    order = np.argsort(flat)
    sorted_p = flat[order]
    thresh_line = q * np.arange(1, n + 1) / n
    below = sorted_p <= thresh_line
    if not below.any():
        return np.zeros_like(p, dtype=bool), 0.0
    p_crit = sorted_p[np.max(np.nonzero(below)[0])]
    return (p <= p_crit), float(p_crit)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_composites(c0, c1, diff, sig_mask, out_png: Path, anomaly_mode: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        proj = ccrs.SouthPolarStereo(central_longitude=40.0)
        has_cartopy = True
    except Exception:
        proj = None
        has_cartopy = False
        print("[note] cartopy not available -- falling back to a plain lat/lon plot.", file=sys.stderr)

    lon = c0["lon"].values
    lat = c0["lat"].values
    LON, LAT = np.meshgrid(lon, lat)

    fig = plt.figure(figsize=(15, 5.6))
    kw = {"projection": proj} if has_cartopy else {}
    axes = [fig.add_subplot(1, 3, i + 1, **kw) for i in range(3)]

    lab = "anomaly" if anomaly_mode == "seasonal" else ""

    # panels (a) and (b) share a colour scale so that they can be compared directly
    vc = float(np.nanpercentile(np.abs(np.concatenate([c0.values.ravel(), c1.values.ravel()])), 99))
    lim_comp = (-vc, vc) if anomaly_mode == "seasonal" else \
               (float(min(c0.values.min(), c1.values.min())), float(max(c0.values.max(), c1.values.max())))
    cmap_comp = "RdBu_r" if anomaly_mode == "seasonal" else "viridis"

    vd = float(np.nanpercentile(np.abs(diff.values), 99))
    panels = [
        (c0.values,   f"(a) Cluster 0 composite (n={c0.attrs['n_days']})", cmap_comp, lim_comp, False),
        (c1.values,   f"(b) Cluster 1 composite (n={c1.attrs['n_days']})", cmap_comp, lim_comp, False),
        (diff.values, "(c) Cluster 1 - Cluster 0",                         "RdBu_r",  (-vd, vd), True),
    ]

    for ax, (data, title, cmap, lim, is_diff) in zip(axes, panels):
        tkw = {"transform": ccrs.PlateCarree()} if has_cartopy else {}
        m = ax.pcolormesh(LON, LAT, data, cmap=cmap, vmin=lim[0], vmax=lim[1],
                          shading="auto", **tkw)
        levels = np.linspace(lim[0], lim[1], 11)
        ax.contour(LON, LAT, data, levels=levels, colors="k", linewidths=0.4, **tkw)

        if is_diff and sig_mask is not None:
            ys, xs = np.nonzero(sig_mask)
            ax.scatter(LON[ys, xs], LAT[ys, xs], s=2.5, c="k", alpha=0.8,
                       marker=".", linewidths=0, zorder=5, **tkw)

        if has_cartopy:
            ax.coastlines(linewidth=0.5)
            ax.add_feature(cfeature.LAND, facecolor="none", edgecolor="0.4", linewidth=0.4)
            ax.set_extent([-180, 180, -90, float(lat.max())], ccrs.PlateCarree())
            ax.gridlines(linewidth=0.3, color="0.6")
        else:
            ax.set_xlabel("Longitude", labelpad=2)
            ax.set_ylabel("Latitude")

        # Syowa Station
        ax.plot(39.58, -69.00, marker="*", ms=13, mfc="red", mec="k", mew=0.6,
                **({"transform": ccrs.PlateCarree()} if has_cartopy else {}))
        ax.set_title(title, fontsize=10)
        fig.colorbar(m, ax=ax, orientation="horizontal", pad=0.12, shrink=0.85,
                     label=f"Z500 {lab} (m)".replace("  ", " "))

    fig.suptitle("ERA5 500 hPa geopotential height composites for PMPL aerosol-event clusters\n"
                 "(stippling: significant at FDR q = 0.05, episode-block permutation test)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--era5_glob", required=True, help="glob pattern for ERA5 pressure-level netCDF files")
    ap.add_argument("--clusters", required=True, help="cluster_assignments_by_date.csv")
    ap.add_argument("--out", default="./out_significance")
    ap.add_argument("--hour", type=int, default=12)
    ap.add_argument("--level", type=float, default=500.0)
    ap.add_argument("--lat_max", type=float, default=-40.0)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--anomaly", choices=["seasonal", "none"], default="seasonal")
    ap.add_argument("--gap_days", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------
    print("[1/6] reading ERA5 ...")
    z = open_era5(args.era5_glob, args.level, args.hour, args.lat_max)
    print(f"      Z500: {dict(z.sizes)}  {str(z.time.values[0])[:10]} .. {str(z.time.values[-1])[:10]}")

    if args.anomaly == "seasonal":
        clim = z.groupby("time.dayofyear").mean("time")
        z = z.groupby("time.dayofyear") - clim
        z = z.drop_vars("dayofyear", errors="ignore")
        print("      subtracted the day-of-year climatology (full ERA5 record)")

    print("[2/6] reading cluster assignments ...")
    cl = read_clusters(args.clusters)
    have = pd.to_datetime(z["time"].values)
    cl = cl[cl["date"].isin(have)].reset_index(drop=True)
    if cl.empty:
        raise SystemExit("No overlap between the cluster dates and the ERA5 time axis.")
    n_by = cl["cluster"].value_counts().sort_index()
    print(f"      {len(cl)} event days matched -- " +
          ", ".join(f"cluster{k}: {v}" for k, v in n_by.items()))

    labels = cl["cluster"].values
    if set(np.unique(labels)) != {0, 1}:
        raise SystemExit(f"Expected exactly two clusters (0/1), found {sorted(set(labels))}.")

    episodes = assign_episodes(cl["date"], gap_days=args.gap_days)
    print(f"      grouped into {len(np.unique(episodes))} episodes "
          f"(mean length {len(cl)/len(np.unique(episodes)):.2f} days)")

    field = z.sel(time=cl["date"].values).values  # (n_days, lat, lon)

    # ---- test ------------------------------------------------------------
    print(f"[3/6] permutation test ({args.n_perm} iterations, episode blocks) ...")
    diff, p = permutation_test(field, labels, episodes, args.n_perm, seed=args.seed)

    print(f"[4/6] Benjamini-Hochberg FDR at q = {args.fdr} ...")
    sig, p_crit = benjamini_hochberg(p, q=args.fdr)
    frac = 100.0 * sig.mean()
    print(f"      p_crit = {p_crit:.4g}; {sig.sum()} of {sig.size} grid points "
          f"significant ({frac:.1f}% of the domain)")

    # Welch t-test, reported for reference only (assumes independent days)
    from scipy import stats
    t_stat, p_t = stats.ttest_ind(field[labels == 1], field[labels == 0],
                                  axis=0, equal_var=False)
    frac_t = 100.0 * (p_t < 0.05).mean()

    # ---- outputs ---------------------------------------------------------
    print("[5/6] writing fields ...")
    coords = {"lat": z["lat"].values, "lon": z["lon"].values}
    c0 = xr.DataArray(field[labels == 0].mean(axis=0), coords=coords, dims=("lat", "lon"), name="z500")
    c1 = xr.DataArray(field[labels == 1].mean(axis=0), coords=coords, dims=("lat", "lon"), name="z500")
    dd = xr.DataArray(diff, coords=coords, dims=("lat", "lon"), name="z500_diff")
    pv = xr.DataArray(p, coords=coords, dims=("lat", "lon"), name="p_value")
    sg = xr.DataArray(sig.astype("i1"), coords=coords, dims=("lat", "lon"), name="significant")
    c0.attrs["n_days"] = int((labels == 0).sum())
    c1.attrs["n_days"] = int((labels == 1).sum())

    c0.to_netcdf(out / "composite_cluster0.nc")
    c1.to_netcdf(out / "composite_cluster1.nc")
    xr.Dataset({"diff": dd, "p_value": pv, "significant": sg}).to_netcdf(out / "composite_diff.nc")

    # minimum of the difference field (the cyclonic core) and its significance
    j, i = np.unravel_index(np.nanargmin(diff), diff.shape)
    lat_min, lon_min, d_min, p_min = coords["lat"][j], coords["lon"][i], diff[j, i], p[j, i]

    pd.DataFrame([{
        "n_days_total": len(cl),
        "n_days_cluster0": int((labels == 0).sum()),
        "n_days_cluster1": int((labels == 1).sum()),
        "n_episodes": int(len(np.unique(episodes))),
        "n_permutations": args.n_perm,
        "fdr_q": args.fdr,
        "p_critical": p_crit,
        "n_gridpoints": int(sig.size),
        "n_significant": int(sig.sum()),
        "pct_domain_significant": frac,
        "pct_significant_welch_uncorrected": frac_t,
        "diff_min_m": float(d_min),
        "diff_min_lat": float(lat_min),
        "diff_min_lon": float(lon_min),
        "diff_min_p": float(p_min),
        "diff_max_m": float(np.nanmax(diff)),
        "anomaly_mode": args.anomaly,
    }]).to_csv(out / "significance_summary.csv", index=False)

    print("[6/6] plotting ...")
    plot_composites(c0, c1, dd, sig, out / "z500_composite_quicklook.png", args.anomaly)

    snippet = f"""\
--- numbers for the manuscript -------------------------------------------
composite days      : {len(cl)} ({int((labels==0).sum())} in cluster 0, {int((labels==1).sum())} in cluster 1)
episodes (blocks)   : {len(np.unique(episodes))}
permutations        : {args.n_perm}
FDR level q         : {args.fdr}   -> p_crit = {p_crit:.4g}
significant area    : {frac:.1f}% of the domain ({int(sig.sum())}/{int(sig.size)} grid points)
                      (uncorrected Welch t-test would give {frac_t:.1f}%, i.e. inflated)
difference minimum  : {d_min:+.1f} m at {abs(lat_min):.2f}S, {lon_min:.2f}E (p = {p_min:.4g})
difference maximum  : {np.nanmax(diff):+.1f} m

--- draft methods sentence (edit before use) ------------------------------
The statistical significance of the composite difference was assessed with a
permutation test in which cluster labels were shuffled at the level of event
episodes ({len(np.unique(episodes))} blocks) rather than individual days, so that the temporal
autocorrelation within multi-day episodes is retained under the null hypothesis.
Using {args.n_perm} permutations, two-sided p-values were obtained at each
grid point and the false discovery rate was controlled at q = {args.fdr} following
Benjamini and Hochberg (1995) as recommended by Wilks (2016). Hatching in
Fig. 4c marks grid points that pass this test.

--- references to add -----------------------------------------------------
Benjamini, Y., and Y. Hochberg, 1995: Controlling the false discovery rate: a
  practical and powerful approach to multiple testing. J. R. Stat. Soc. B, 57,
  289-300.
Wilks, D. S., 2016: "The stippling shows statistically significant grid points":
  How research results are routinely overstated and overinterpreted, and what to
  do about it. Bull. Amer. Meteor. Soc., 97, 2263-2273.
"""
    (out / "manuscript_snippet.txt").write_text(snippet, encoding="utf-8")
    print("\n" + snippet)
    print(f"All outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
