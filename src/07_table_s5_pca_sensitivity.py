#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_table_s5_pca_sensitivity.py
==============================
Table S5: sensitivity of the clustering to the number of retained principal
components.

First rerun 05_cluster_images.py with --pca_var 0.50, 0.70, 0.80, 0.90 and 0.95,
everything else unchanged, each into its own output directory. This script then
reads, for each run, metrics.json (number of retained components),
k_diagnostics.csv (silhouette and cluster sizes for every k) and labels_by_k.csv,
and reports

  - the k that maximizes the silhouette coefficient among the partitions whose
    smallest cluster holds at least --min-size events (5 in the paper), and the
    unconstrained silhouette maximum for comparison;
  - the cluster sizes at that k (larger / smaller);
  - the silhouette coefficient at k = 2, 3 and 7;
  - the adjusted Rand index of the k = 2 partition against the reference
    partition (the published cluster_assignments_by_date.csv).

  python src/07_table_s5_pca_sensitivity.py \\
      --runs outputs/cluster_pca0.50 outputs/cluster_pca0.70 outputs/cluster_pca0.80 \\
             outputs/cluster_pca0.90 outputs/clustering \\
      --reference outputs/clustering/cluster_assignments_by_date.csv \\
      --out outputs/tables/table_s5_pca_sensitivity.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True,
                    help="output directories of 05_cluster_images.py")
    ap.add_argument("--reference", type=Path, required=True,
                    help="cluster_assignments_by_date.csv of the published run")
    ap.add_argument("--min-size", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("outputs/tables/table_s5_pca_sensitivity.csv"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.reference, dtype={"date": str})[["date", "cluster"]]
    rows = []
    for run in args.runs:
        meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        diag = pd.read_csv(run / "k_diagnostics.csv")
        diag["min_size"] = diag["cluster_sizes"].astype(str).map(
            lambda s: min(int(n) for n in s.split(",")))
        ok = diag[diag["min_size"] >= args.min_size]
        best = ok.loc[ok["silhouette"].idxmax()]
        free = diag.loc[diag["silhouette"].idxmax()]
        sizes = sorted((int(n) for n in str(best["cluster_sizes"]).split(",")), reverse=True)
        sil = dict(zip(diag["k"], diag["silhouette"]))

        lab = pd.read_csv(run / "labels_by_k.csv", dtype={"date": str})[["date", "k2"]]
        m = ref.merge(lab, on="date", how="inner")
        if len(m) != len(ref):
            raise SystemExit(f"{run}: {len(m)} of {len(ref)} reference dates found")
        rows.append({
            "run": str(run),
            "variance_target": meta["pca"]["variance_target"],
            "components": meta["pca"]["n_components_kept"],
            "k": int(best["k"]),
            "sizes": " / ".join(str(n) for n in sizes),
            "k_without_size_condition": int(free["k"]),
            "sil_k2": sil.get(2), "sil_k3": sil.get(3), "sil_k7": sil.get(7),
            "ARI_k2_vs_reference": adjusted_rand_score(m["cluster"], m["k2"]),
        })
    t = pd.DataFrame(rows).sort_values("variance_target")
    t.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(t.to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
