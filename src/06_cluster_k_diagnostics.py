#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_cluster_k_diagnostics.py
===========================
Figure S2 and Table S6: internal-validation indices of the k-means clustering
against k, and the relation between the selected k = 2 partition and the k = 7
partition (does k = 7 refine k = 2, or cut across it?).

Reads `labels_by_k.csv` (and, for the figure, `k_diagnostics.csv` in the same
directory) written by 05_cluster_images.py; no feature extraction is rerun.

Outputs (into --out, default: alongside the input)
  k<A>_vs_k<B>_contingency.csv   rows = clusters at k=A, cols = clusters at k=B
  k<A>_vs_k<B>_summary.md        contingency table, purity, ARI/NMI, coarsening
  k_diagnostics.png              silhouette / DB / CH / inertia against k (Fig. S2)

Usage
-----
  python src/06_cluster_k_diagnostics.py \
      --labels outputs/clustering/labels_by_k.csv --a 2 --b 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, adjusted_mutual_info_score,
                             normalized_mutual_info_score)


def contingency(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    ca, cb = sorted(set(a)), sorted(set(b))
    m = pd.DataFrame(0, index=[f"k{len(ca)}_c{i}" for i in ca],
                     columns=[f"k{len(cb)}_c{j}" for j in cb], dtype=int)
    for i in ca:
        for j in cb:
            m.iloc[ca.index(i), cb.index(j)] = int(np.sum((a == i) & (b == j)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, type=Path,
                    help="labels_by_k.csv from the clustering script")
    ap.add_argument("--a", type=int, default=2, help="the selected k (default 2)")
    ap.add_argument("--b", type=int, default=7, help="the k to compare against (default 7)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or args.labels.parent
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.labels)
    for k in (args.a, args.b):
        if f"k{k}" not in df.columns:
            raise SystemExit(f"column k{k} not in {args.labels}. "
                             f"Available: {[c for c in df.columns if c.startswith('k')]}")

    a = df[f"k{args.a}"].to_numpy()
    b = df[f"k{args.b}"].to_numpy()

    tab = contingency(a, b)
    tab.to_csv(out / f"k{args.a}_vs_k{args.b}_contingency.csv", encoding="utf-8")

    # Does the finer partition refine the coarser one? For each cluster of the finer
    # partition, the fraction of its members that fall in its majority coarse cluster.
    fine, coarse = (b, a) if args.b > args.a else (a, b)
    n_fine, n_coarse = len(set(fine)), len(set(coarse))
    rows = []
    for j in sorted(set(fine)):
        mask = fine == j
        counts = np.bincount(coarse[mask], minlength=max(coarse) + 1)
        rows.append({"fine_cluster": int(j), "n": int(mask.sum()),
                     "majority_coarse_cluster": int(np.argmax(counts)),
                     "purity": float(counts.max() / mask.sum()),
                     "split": ",".join(str(int(c)) for c in counts)})
    purity = pd.DataFrame(rows)
    overall_purity = float((purity["purity"] * purity["n"]).sum() / purity["n"].sum())
    is_refinement = bool((purity["purity"] == 1.0).all())

    ari = adjusted_rand_score(a, b)
    # Coarsen the finer partition to the coarser one by majority vote and compare.
    to_coarse = dict(zip(purity["fine_cluster"], purity["majority_coarse_cluster"]))
    coarsened = np.array([to_coarse[int(v)] for v in fine])
    agreement = float((coarsened == coarse).mean())
    ari_coarse = adjusted_rand_score(coarse, coarsened)
    ami = adjusted_mutual_info_score(a, b)
    nmi = normalized_mutual_info_score(a, b)

    lines = [
        f"# k = {args.a} against k = {args.b}",
        "",
        f"n = {len(df)} episodes.",
        "",
        "## Contingency table",
        "",
        tab.to_markdown(),
        "",
        "## Does the finer partition refine the coarser one?",
        "",
        purity.to_markdown(index=False),
        "",
        f"- weighted purity of the {n_fine} fine clusters against the {n_coarse} coarse "
        f"clusters: **{overall_purity:.3f}**",
        f"- strict refinement (every fine cluster wholly inside one coarse cluster): "
        f"**{'yes' if is_refinement else 'no'}**",
        "",
        "## Agreement measures",
        "",
        f"- adjusted Rand index: {ari:.3f}",
        f"- adjusted mutual information: {ami:.3f}",
        f"- normalized mutual information: {nmi:.3f}",
        f"- agreement after coarsening the finer partition by majority vote: "
        f"{agreement * 100:.1f}% (adjusted Rand index {ari_coarse:.3f})",
        "",
        "## Reading",
        "",
        ("The k = {b} solution subdivides the k = {a} solution: it adds detail inside the two "
         "classes rather than redrawing the boundary between them, so the two-class result is "
         "not an artefact of stopping at k = {a}.").format(a=args.a, b=args.b)
        if overall_purity > 0.9 else
        ("The k = {b} solution cuts across the k = {a} boundary (weighted purity "
         "{p:.2f}), so the two partitions are not nested and the choice of k does change which "
         "episodes are grouped together. This needs to be stated.").format(
            a=args.a, b=args.b, p=overall_purity),
        "",
    ]
    (out / f"k{args.a}_vs_k{args.b}_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Optional: one combined diagnostics figure for the supplement.
    diag = args.labels.parent / "k_diagnostics.csv"
    if diag.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = pd.read_csv(diag)
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
        for ax, col, lab in zip(axes.ravel(),
                                ["silhouette", "davies_bouldin", "calinski_harabasz", "inertia"],
                                ["silhouette (higher better)", "Davies-Bouldin (lower better)",
                                 "Calinski-Harabasz (higher better)", "inertia"]):
            ax.plot(d["k"], d[col], marker="o", ms=4)
            ax.set_ylabel(lab, fontsize=9)
            ax.grid(True, ls="--", lw=0.5)
            for k in (args.a, args.b):
                ax.axvline(k, color="C3" if k == args.a else "C1", ls="--", lw=1)
        for ax in axes[1]:
            ax.set_xlabel("k")
        fig.suptitle(f"cluster-number diagnostics (red: k={args.a}, orange: k={args.b})")
        fig.tight_layout()
        fig.savefig(out / "k_diagnostics.png", dpi=220)
        plt.close(fig)

    print(f"n = {len(df)};  ARI = {ari:.3f}  AMI = {ami:.3f}  NMI = {nmi:.3f}")
    print(f"after coarsening by majority vote: agreement {agreement * 100:.1f}%, "
          f"ARI {ari_coarse:.3f}")
    print(f"weighted purity of k={max(args.a, args.b)} within k={min(args.a, args.b)}: "
          f"{overall_purity:.3f}  (strict refinement: {is_refinement})")
    print(tab.to_string())
    print(f"wrote {out}/k{args.a}_vs_k{args.b}_summary.md")


if __name__ == "__main__":
    main()
