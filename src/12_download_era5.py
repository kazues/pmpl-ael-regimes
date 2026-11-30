#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ERA5 Auto Downloader (CDS API)
# --------------------------------
# Features: Single-levels & Pressure-levels, monthly chunking, resume, parallel, region subset, retries.
# Requirements: pip install cdsapi
# ~/.cdsapirc:
#   url: https://cds.climate.copernicus.eu/api
#   key: <uid>:<api-key>

import argparse, calendar, time
from datetime import datetime
from pathlib import Path
from typing import List
import cdsapi

def month_range(start, end):
    y, m = start.year, start.month
    while True:
        current = datetime(y, m, 1)
        if current > end: break
        yield y, m
        m = 1 if m==12 else m+1
        y = y+1 if m==1 else y

def month_days(y, m):
    return list(range(1, calendar.monthrange(y, m)[1] + 1))

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True); return p

def hours_list(hourly=True, times=None):
    """Analysis times to request.

    `times` overrides everything: pass e.g. --times 12 or --times 00:00 12:00.
    Otherwise 24 hourly steps, or 00/06/12/18 UTC when --sixhourly is given.
    """
    if times:
        return [t if ":" in t else f"{int(t):02d}:00" for t in times]
    return [f"{h:02d}:00" for h in range(24)] if hourly else ["00:00","06:00","12:00","18:00"]

def retry(fn, tries=5, base=5):
    for i in range(tries):
        try: return fn()
        except Exception as e:
            wait = base*(2**i)
            print(f"[WARN] attempt {i+1}/{tries} failed: {e}; sleeping {wait}s"); time.sleep(wait)
    raise RuntimeError("Exceeded retries.")

def build_req_single(vars_list, y, m, area, grid, times):
    req = {"product_type":"reanalysis","variable":vars_list,"year":f"{y:04d}","month":f"{m:02d}",
           "day":[f"{d:02d}" for d in month_days(y,m)],"time":times,"format":"netcdf"}
    if area: req["area"] = [float(a) for a in area]
    if grid is not None: req["grid"] = [float(grid), float(grid)]
    return req

def build_req_pressure(vars_list, levels, y, m, area, grid, times):
    req = {"product_type":"reanalysis","variable":vars_list,"pressure_level":[str(lv) for lv in levels],
           "year":f"{y:04d}","month":f"{m:02d}","day":[f"{d:02d}" for d in month_days(y,m)],
           "time":times,"format":"netcdf"}
    if area: req["area"] = [float(a) for a in area]
    if grid is not None: req["grid"] = [float(grid), float(grid)]
    return req

def loop(dataset, build_fn, outdir: Path, start, end, area, grid, vars_list, levels=None, threads=2, hourly=True, overwrite=False, times=None):
    c = cdsapi.Client(); ensure_dir(outdir)
    tl = hours_list(hourly, times)
    print(f"[INFO] analysis times: {', '.join(tl)}")
    jobs = []
    for y, m in month_range(start, end):
        ym = f"{y:04d}{m:02d}"; fn = outdir / f"{dataset}_{ym}.nc"
        if fn.exists() and not overwrite: print(f"[SKIP] {fn}"); continue
        req = build_fn(vars_list, y, m, area, grid, tl) if levels is None else build_fn(vars_list, levels, y, m, area, grid, tl)
        def job(path=fn, req=req): print(f"[REQ] {dataset} {path.name}"); return retry(lambda: c.retrieve(dataset, req, str(path)))
        jobs.append(job)
    if not jobs: print("[OK] nothing to download."); return
    if threads<=1:
        for jb in jobs: jb()
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for f in as_completed([ex.submit(jb) for jb in jobs]): _ = f.result()
    print("[DONE] Downloads complete.")

def parse_args():
    p = argparse.ArgumentParser(description="ERA5 Auto Downloader (CDS API)")
    sub = p.add_subparsers(dest="mode", required=True)
    ps = sub.add_parser("single"); ps.add_argument("--start", required=True); ps.add_argument("--end", required=True)
    ps.add_argument("--vars", nargs="+", default=["u10","v10","msl","tp","t2m","d2m"])
    ps.add_argument("--area", nargs=4, type=float, default=None, metavar=("N","W","S","E"))
    ps.add_argument("--grid", type=float, default=0.25); ps.add_argument("--hourly", action="store_true")
    ps.add_argument("--sixhourly", action="store_true")
    ps.add_argument("--times", nargs="+", default=None, metavar="HH",
                    help="analysis times, e.g. --times 12  or  --times 00:00 12:00 (overrides --hourly/--sixhourly)")
    ps.add_argument("--threads", type=int, default=2)
    ps.add_argument("--out", type=Path, required=True); ps.add_argument("--overwrite", action="store_true")
    pp = sub.add_parser("pressure"); pp.add_argument("--start", required=True); pp.add_argument("--end", required=True)
    pp.add_argument("--vars", nargs="+", required=True); pp.add_argument("--levels", nargs="+", type=int, required=True)
    pp.add_argument("--area", nargs=4, type=float, default=None, metavar=("N","W","S","E"))
    pp.add_argument("--grid", type=float, default=0.25); pp.add_argument("--hourly", action="store_true")
    pp.add_argument("--sixhourly", action="store_true")
    pp.add_argument("--times", nargs="+", default=None, metavar="HH",
                    help="analysis times, e.g. --times 12  or  --times 00:00 12:00 (overrides --hourly/--sixhourly)")
    pp.add_argument("--threads", type=int, default=2)
    pp.add_argument("--out", type=Path, required=True); pp.add_argument("--overwrite", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    start = datetime.fromisoformat(args.start); end = datetime.fromisoformat(args.end)
    hourly = not args.sixhourly
    ensure_dir(args.out)
    if args.mode=="single":
        loop("reanalysis-era5-single-levels", build_req_single, args.out, start, end, args.area, args.grid, args.vars,
             levels=None, threads=args.threads, hourly=hourly, overwrite=args.overwrite, times=args.times)
    elif args.mode=="pressure":
        loop("reanalysis-era5-pressure-levels", build_req_pressure, args.out, start, end, args.area, args.grid, args.vars,
             levels=args.levels, threads=args.threads, hourly=hourly, overwrite=args.overwrite, times=args.times)

if __name__ == "__main__":
    main()
