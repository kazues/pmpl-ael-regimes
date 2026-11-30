#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig4_composites.py
==================
Figure 4: ERA5 500-hPa geopotential height composite anomalies for the two
regimes and their difference, with the grid points that
pass the event-block permutation test hatched.

Everything is read from the archived output of
`src/13_composite_significance_test.py`, so the figure and the numbers quoted in the
text come from the same files:

    composite_cluster0.nc   cluster 0 = regime 2 (shallow, n = 71)
    composite_cluster1.nc   cluster 1 = regime 1 (deep,   n = 183)
    composite_diff.nc       diff (= cluster 1 - cluster 0), p_value, significant

Panel order follows the published caption: (a) regime 2, (b) regime 1,
(c) regime 1 - regime 2.

Coastlines come from cartopy when its Natural Earth data is available and from
basemap otherwise, so the script runs on a machine without network access.

Usage
-----
  python src/fig4_composites.py --dir outputs/significance \
      --out outputs/figures/figure4.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYOWA_LAT, SYOWA_LON = -69.00, 39.58
# The two backends disagree on which end of the central meridian is drawn
# upward, so the rotation that puts Syowa at the top of the map differs between
# them. Both values were checked by rendering the station marker and looking at
# where it landed; do not "simplify" them into one.
LON_0_CARTOPY = SYOWA_LON            # cartopy: central meridian points up
LON_0_BASEMAP = SYOWA_LON + 180.0    # basemap: central meridian points down
INK_TEXT = "#1A1A1A"
INK_MUTED = "#6B6B6B"
INK_COAST = "#3A3A3A"
INK_GRID = "#6F6F6F"


# --------------------------------------------------------------------------
# map backend
# --------------------------------------------------------------------------
def make_axes(fig, gs_slot, backend):
    """Return (ax, project) where project(lon2d, lat2d) -> (x, y) in axes data
    coordinates, and the axes already carries coastlines and gridlines."""
    if backend == "cartopy":
        import cartopy.crs as ccrs
        import matplotlib.path as mpath
        ax = fig.add_subplot(gs_slot, projection=ccrs.SouthPolarStereo(central_longitude=LON_0_CARTOPY))
        ax.set_extent([-180, 180, -90, -40], ccrs.PlateCarree())
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.set_boundary(mpath.Path(np.c_[0.5 + 0.5 * np.cos(theta),
                                         0.5 + 0.5 * np.sin(theta)]),
                        transform=ax.transAxes)
        ax.coastlines(resolution="110m", lw=0.45, color=INK_COAST)
        gl = ax.gridlines(lw=0.35, color=INK_GRID, alpha=0.75, linestyle=(0, (1, 2)),
                          xlocs=range(-180, 181, 30), ylocs=range(-80, -39, 10))
        gl.n_steps = 180
        pc = ccrs.PlateCarree()

        # Readable, labelled latitude/longitude lines.
        lab = dict(transform=pc, fontsize=5.2, color=INK_GRID,
                   ha="center", va="center", zorder=6,
                   bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.6))
        for la in (-50, -60, -70, -80):
            ax.text(LON_0_CARTOPY + 180.0, la, f"{abs(la)}\u00b0S", **lab)
        for lo, t in ((0, "0\u00b0"), (60, "60\u00b0E"), (120, "120\u00b0E"),
                      (180, "180\u00b0"), (-120, "120\u00b0W"), (-60, "60\u00b0W")):
            ax.text(lo, -43.0, t, **lab)
        return ax, (lambda lo, la: (lo, la)), {"transform": pc}

    from mpl_toolkits.basemap import Basemap
    ax = fig.add_subplot(gs_slot)
    m = Basemap(projection="spstere", boundinglat=-40, lon_0=LON_0_BASEMAP, round=True, ax=ax)
    m.drawcoastlines(linewidth=0.45, color=INK_COAST)
    # Readable latitude/longitude lines.
    m.drawparallels(range(-80, -39, 10), linewidth=0.35, color=INK_GRID,
                    dashes=[1, 2], labels=[0, 0, 0, 0])
    m.drawmeridians(range(-180, 181, 30), linewidth=0.35, color=INK_GRID,
                    dashes=[1, 2], labels=[0, 0, 0, 0])
    lab = dict(fontsize=5.2, color=INK_GRID, ha="center", va="center", zorder=6,
               bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.6))
    for la in (-50, -60, -70, -80):
        x, y = m(LON_0_BASEMAP, la)
        ax.text(x, y, f"{abs(la)}\u00b0S", **lab)
    for lo, t in ((0, "0\u00b0"), (60, "60\u00b0E"), (120, "120\u00b0E"),
                  (180, "180\u00b0"), (-120, "120\u00b0W"), (-60, "60\u00b0W")):
        x, y = m(lo, -43.0)
        ax.text(x, y, t, **lab)
    return ax, m, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True,
                    help="directory holding composite_cluster0/1.nc and composite_diff.nc")
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/figure4.png"))
    ap.add_argument("--backend", default="auto", choices=["auto", "cartopy", "basemap"])
    ap.add_argument("--dpi", type=int, default=400)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    c0 = xr.open_dataarray(args.dir / "composite_cluster0.nc")   # regime 2, shallow
    c1 = xr.open_dataarray(args.dir / "composite_cluster1.nc")   # regime 1, deep
    dd = xr.open_dataset(args.dir / "composite_diff.nc")
    diff = dd["diff"]
    sig = dd["significant"].astype(bool)

    lat = np.asarray(c0["lat"]); lon = np.asarray(c0["lon"])
    order = np.argsort(lat)
    lat = lat[order]
    fields = [np.asarray(c0)[order], np.asarray(c1)[order], np.asarray(diff)[order]]
    sigm = np.asarray(sig)[order]

    # close the seam so no white wedge appears at 180 deg
    lon_c = np.append(lon, lon[0] + 360.0)
    fields = [np.concatenate([f, f[:, :1]], axis=1) for f in fields]
    sigm = np.concatenate([sigm, sigm[:, :1]], axis=1)
    lon2d, lat2d = np.meshgrid(lon_c, lat)

    backend = args.backend
    if backend == "auto":
        backend = "cartopy"
        try:
            import cartopy.io.shapereader as shpreader
            shpreader.natural_earth(resolution="110m", category="physical", name="coastline")
        except Exception:
            backend = "basemap"
            print("[note] cartopy Natural Earth data unavailable; using basemap for coastlines")

    # Panels (a) and (b) share a scale because they are read against each other;
    # (c) gets its own because the difference is larger than either composite.
    lim_ab = 5 * np.ceil(max(np.nanmax(np.abs(fields[0])), np.nanmax(np.abs(fields[1]))) / 5)
    lim_c = 5 * np.ceil(np.nanmax(np.abs(fields[2])) / 5)

    plt.rcParams.update({
        "font.size": 8, "text.color": INK_TEXT, "axes.labelcolor": INK_TEXT,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
        "hatch.linewidth": 0.4, "hatch.color": "#1A1A1A",
    })
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, wspace=0.06, left=0.012, right=0.988,
                          top=0.86, bottom=0.20)

    titles = ["(a) Regime 2 (shallow, $n$ = 71)",
              "(b) Regime 1 (deep, $n$ = 183)",
              "(c) Regime 1 $-$ regime 2"]

    for k, (field, title) in enumerate(zip(fields, titles)):
        ax, m, kw = make_axes(fig, gs[0, k], backend)
        lim = lim_c if k == 2 else lim_ab
        if backend == "cartopy":
            X, Y = lon2d, lat2d
        else:
            X, Y = m(lon2d, lat2d)

        levels_f = np.arange(-lim, lim + 2.5, 2.5)
        cf = ax.contourf(X, Y, field, levels=levels_f, cmap="RdBu_r",
                         extend="neither", **kw)
        lines = np.arange(-lim, lim + 10, 10)
        ax.contour(X, Y, field, levels=lines[lines > 0], colors=INK_COAST,
                   linewidths=0.35, **kw)
        ax.contour(X, Y, field, levels=lines[lines < 0], colors=INK_COAST,
                   linewidths=0.35, linestyles="dashed", **kw)

        if k == 2:
            ax.contourf(X, Y, sigm.astype(float), levels=[0.5, 1.5],
                        colors="none", hatches=["/////"], zorder=4, **kw)

        if backend == "cartopy":
            ax.plot(SYOWA_LON, SYOWA_LAT, marker="*", ms=9, color="#D40000",
                    mec="white", mew=0.6, zorder=6, **kw)
        else:
            sx, sy = m(SYOWA_LON, SYOWA_LAT)
            ax.plot(sx, sy, marker="*", ms=9, color="#D40000", mec="white",
                    mew=0.6, zorder=6)

        ax.set_title(title, fontsize=8, pad=5)
        cax = ax.inset_axes([0.10, -0.14, 0.80, 0.045])
        step = 30 if k == 2 else 25
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal",
                          ticks=np.arange(-step * (lim // step), lim + 1, step))
        cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
        cb.outline.set_linewidth(0.5)
        cb.set_label("Z500 anomaly (m)", fontsize=7, labelpad=1.5)

    fig.savefig(args.out, dpi=args.dpi)
    fig.savefig(args.out.with_suffix(".pdf"))
    plt.close(fig)

    n_sig = int(sigm[:, :-1].sum())
    d = fields[2][:, :-1]; s = sigm[:, :-1]
    i = np.unravel_index(np.nanargmin(d), d.shape)
    j = np.unravel_index(np.nanargmax(d), d.shape)
    print(f"backend            : {backend}")
    print(f"colour limits      : (a),(b) +-{lim_ab:.0f} m ; (c) +-{lim_c:.0f} m")
    print(f"significant points : {n_sig} of {s.size} ({100*n_sig/s.size:.2f}%), "
          f"negative {int((d[s]<0).sum())} / positive {int((d[s]>0).sum())}")
    print(f"difference minimum : {d[i]:+.1f} m at {lat[i[0]]:.1f}, {lon[i[1]]:.1f}  "
          f"significant={bool(s[i])}")
    print(f"difference maximum : {d[j]:+.1f} m at {lat[j[0]]:.1f}, {lon[j[1]]:.1f}  "
          f"significant={bool(s[j])}")
    print(f"wrote {args.out} and {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
