#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_cluster_images.py
====================
Image features and k-means clustering of the PMPL quick-look images
(Sects. 2.4-2.5, Text S2).

ResNet50 pre-trained on ImageNet (no fine-tuning) -> 2048-dimensional global
average-pooled features -> standardization -> PCA retaining --pca_var of the
variance (0.95: 192 components) -> k-means for k = k_min..k_max; k is chosen by
the maximum silhouette coefficient.

The script can fuse several image types ("modalities", one per entry of the
comma-separated --input_dirs). The paper uses ONE modality, the quick-look
images; do not list several directories and do not pass --recursive over a tree
that also holds other image types with the same date token (see
04_stage_quicklook_images.py).

Published run (reproduces 254 events, k = 2, 71 / 183):

  python src/05_cluster_images.py \
      --input_dirs outputs/bsr_staged \
      --list_file  outputs/detection/target_list.txt \
      --out_dir    outputs/clustering \
      --backbone resnet50 --algo kmeans --k_min 2 --k_max 15 --seed 42

Outputs: cluster_assignments_by_date.csv (cluster 0 = regime 2 shallow,
cluster 1 = regime 1 deep in the published run), labels_by_k.csv,
k_diagnostics.csv, pca_explained_variance.csv, metrics.json and diagnostic plots.

Weights and image pre-processing are torchvision's ResNet50_Weights.DEFAULT and
its transforms() (resize, centre crop to 224 x 224, ImageNet normalization);
the library versions used are written to metrics.json.
"""
import argparse, re, json, csv
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models

import matplotlib.pyplot as plt
import sklearn
import torchvision
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

IMG_EXTS={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".gif"}
FIND_8DIG=re.compile(r"(\d{8})")

def read_list(path: Path, list_col: Optional[str]=None) -> List[str]:
    if not path.exists():
        raise SystemExit(f"List file not found: {path}")
    rows: List[str] = []
    if path.suffix.lower()==".csv":
        with open(path, "r", encoding="utf-8-sig") as f:
            reader=csv.DictReader(f)
            if reader.fieldnames is None:
                raise SystemExit("CSV must have a header row")
            col=list_col or reader.fieldnames[0]
            for row in reader:
                v=str(row.get(col, "")).strip()
                if v: rows.append(v)
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            for ln in f:
                ln = ln.replace("\ufeff", "").strip()
                if ln: rows.append(ln)
    return rows

def list_images(root: Path, recursive: bool):
    if recursive:
        return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])
    return sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

def extract_date_token(name: str):
    m=FIND_8DIG.search(name)
    return m.group(1) if m else None

def create_backbone(name:str):
    name=name.lower()
    if name=='resnet18':
        w=models.ResNet18_Weights.DEFAULT; m=models.resnet18(weights=w); dim=m.fc.in_features; m.fc=nn.Identity(); tf=w.transforms(); return m.eval(), tf, dim
    if name=='resnet50':
        w=models.ResNet50_Weights.DEFAULT; m=models.resnet50(weights=w); dim=m.fc.in_features; m.fc=nn.Identity(); tf=w.transforms(); return m.eval(), tf, dim
    if name=='mobilenet_v3_large':
        w=models.MobileNet_V3_Large_Weights.DEFAULT; m=models.mobilenet_v3_large(weights=w); 
        dim=getattr(m.classifier[0],'in_features', getattr(m.classifier[-1],'in_features', 960))
        m.classifier=nn.Identity(); tf=w.transforms(); return m.eval(), tf, dim
    if name=='efficientnet_b0':
        w=models.EfficientNet_B0_Weights.DEFAULT; m=models.efficientnet_b0(weights=w); dim=m.classifier[1].in_features; m.classifier=nn.Identity(); tf=w.transforms(); return m.eval(), tf, dim
    raise ValueError(f"Unknown backbone: {name}")

@torch.inference_mode()
def embed_image(path: Path, model: nn.Module, tfm, device:str) -> np.ndarray:
    im=Image.open(path).convert("RGB")
    x=tfm(im).unsqueeze(0).to(device)
    z=model(x)
    if isinstance(z,(list,tuple)): z=z[0]
    return z.flatten().detach().cpu().numpy().astype(np.float64)

def plot_curve(out_dir: Path, ks, values, ylabel, title, fname):
    plt.figure(); plt.plot(ks, values, marker="o")
    plt.xlabel("k"); plt.ylabel(ylabel); plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout(); plt.savefig(out_dir/fname); plt.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input_dirs", required=True, help="Comma-separated image roots for each modality (e.g., /path/bsr,/path/era5)")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--list_file", required=True, help="TXT or CSV with target dates or filenames")
    ap.add_argument("--list_col", default=None)
    ap.add_argument("--out_dir", default="./out_multi")
    ap.add_argument("--backbone", default="resnet50", choices=["resnet18","resnet50","mobilenet_v3_large","efficientnet_b0"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fusion", default="concat", choices=["concat","mean"], help="How to fuse per-modality embeddings for a date")
    ap.add_argument("--require_all", action="store_true", help="Keep only dates that exist in ALL modalities")
    ap.add_argument("--pca_var", type=float, default=0.95,
                    help="fraction of variance retained by the PCA (default 0.95, as published)")
    ap.add_argument("--k_min", type=int, default=2); ap.add_argument("--k_max", type=int, default=15)
    ap.add_argument("--algo", default="minibatch", choices=["kmeans","minibatch"])
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()

    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    roots=[Path(p.strip()) for p in args.input_dirs.split(",") if p.strip()]
    for r in roots:
        if not r.exists(): raise SystemExit(f"Input root not found: {r}")

    raw_entries=read_list(Path(args.list_file), args.list_col)
    target_dates=set()
    for e in raw_entries:
        for m in FIND_8DIG.findall(e):
            target_dates.add(m)
    target_dates=sorted(target_dates)
    if not target_dates:
        raise SystemExit("No 8-digit dates found in the list (after normalization).")

    # Index files per modality
    per_mod_maps=[]
    for r in roots:
        files=list_images(r, recursive=args.recursive)
        dmap={}
        for p in files:
            token=extract_date_token(p.name)
            if token:
                dmap.setdefault(token, []).append(p)
        per_mod_maps.append(dmap)

    # Build date-file table
    rows=[]; missing_dates=[]; partially_missing=[]
    for dt in target_dates:
        present=[dt in m for m in per_mod_maps]
        if args.require_all and not all(present):
            missing_dates.append(dt); continue
        if not any(present):
            missing_dates.append(dt); continue
        if not all(present):
            partially_missing.append(dt)
        files=[(per_mod_maps[i].get(dt,[None])[0]) for i in range(len(per_mod_maps))]
        rows.append({"date": dt, **{f"mod{i+1}": (str(f) if f else "") for i,f in enumerate(files)}})
    df_map=pd.DataFrame(rows)
    df_map.to_csv(out/"date_file_map.csv", index=False, encoding="utf-8")

    with open(out/"missing_dates.txt","w",encoding="utf-8") as f:
        for dt in missing_dates: f.write(dt + "\n")
    with open(out/"partially_missing_dates.txt","w",encoding="utf-8") as f:
        for dt in partially_missing: f.write(dt + "\n")

    if df_map.empty:
        raise SystemExit("No dates to process after applying availability/require_all. See missing_dates.txt.")

    # Model
    model, tfm, embed_dim = create_backbone(args.backbone)
    device=args.device; model.to(device).eval()
    n_mod = len(roots)

    # Embeddings: make equal-length vectors
    emb_list=[]; keep_idx=[]
    for idx, row in df_map.iterrows():
        per_mod_vecs=[]
        for i in range(n_mod):
            fp=row.get(f"mod{i+1}","")
            if fp:
                try:
                    z=embed_image(Path(fp), model, tfm, device)
                except Exception:
                    z=None
            else:
                z=None
            per_mod_vecs.append(z)

        valid=[v for v in per_mod_vecs if v is not None]
        if len(valid)==0:  # nothing available
            continue

        if args.fusion=="concat":
            # Zero-fill for missing modalities to keep fixed length = n_mod * embed_dim
            concat_parts=[]
            for i in range(n_mod):
                v = per_mod_vecs[i]
                if v is None:
                    concat_parts.append(np.zeros((embed_dim,), dtype=np.float64))
                else:
                    # If dimension slightly mismatched (shouldn't for same backbone), pad/crop.
                    if v.shape[0] < embed_dim:
                        v = np.pad(v, (0, embed_dim - v.shape[0]))
                    elif v.shape[0] > embed_dim:
                        v = v[:embed_dim]
                    concat_parts.append(v.astype(np.float64, copy=False))
            fused = np.concatenate(concat_parts, axis=0)
        else:
            # mean fusion: pad to max length among present (normally equal), then average
            L=max(v.shape[0] for v in valid)
            vv=[(np.pad(v, (0,L-v.shape[0])) if v.shape[0]<L else v) for v in valid]
            fused=np.mean(np.stack(vv,axis=0), axis=0).astype(np.float64, copy=False)

        emb_list.append(fused); keep_idx.append(idx)

    if len(emb_list)==0:
        raise SystemExit("Failed to compute any embeddings. Check files/permissions.")

    X=np.vstack(emb_list)
    df_used=df_map.iloc[keep_idx].reset_index(drop=True)
    df_used.to_csv(out/"date_file_map_used.csv", index=False, encoding="utf-8")

    # Standardize & PCA
    # NOTE: this call is deliberately left exactly as published so that the result stays
    # bit-identical. Everything below it only *records* what the PCA did.
    scaler=StandardScaler(); Xs=scaler.fit_transform(X)
    pca=PCA(n_components=args.pca_var, svd_solver="full", random_state=args.seed); Xp=pca.fit_transform(Xs)

    # --- PCA diagnostics ---------------------------------------------------
    # How many components the variance criterion actually kept. With fewer samples than
    # features the rank -- and therefore the number of components -- is capped at
    # min(n_samples, n_features) - 1 after centring, which a referee will ask about.
    n_samples, n_features = Xs.shape
    n_comp = int(pca.n_components_)
    var_kept = float(pca.explained_variance_ratio_.sum())

    # Full spectrum, for the scree plot and for reporting where other cut-offs would fall.
    # Fitted separately so that the published `pca` object above is untouched.
    pca_full = PCA(n_components=None, svd_solver="full", random_state=args.seed).fit(Xs)
    evr_full = pca_full.explained_variance_ratio_
    cum_full = np.cumsum(evr_full)
    thresholds = {f"n_components_for_{int(t*100)}pct":
                  int(np.searchsorted(cum_full, t, side="right") + 1)
                  for t in (0.80, 0.90, 0.95, 0.99)}

    pd.DataFrame({
        "component": np.arange(1, len(evr_full) + 1),
        "explained_variance_ratio": evr_full,
        "cumulative_ratio": cum_full,
        "retained": np.arange(1, len(evr_full) + 1) <= n_comp,
    }).to_csv(out/"pca_explained_variance.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(np.arange(1, len(evr_full) + 1), evr_full * 100, width=1.0,
           color="0.7", label="individual")
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, len(evr_full) + 1), cum_full * 100, color="C0", lw=1.5,
             label="cumulative")
    ax2.axhline(args.pca_var * 100, color="C3", ls="--", lw=1)
    ax2.axvline(n_comp, color="C3", ls="--", lw=1)
    ax2.annotate(f"{n_comp} PCs for {args.pca_var*100:.0f}%",
                 xy=(n_comp, args.pca_var * 100), xytext=(8, -14),
                 textcoords="offset points", color="C3", fontsize=9)
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance [%]")
    ax2.set_ylabel("cumulative explained variance [%]")
    ax2.set_ylim(0, 101)
    ax.set_title(f"PCA of {n_features}-d features, n = {n_samples}")
    fig.tight_layout(); fig.savefig(out/"pca_scree.png", dpi=220); plt.close(fig)

    pca_info = {
        "n_samples": int(n_samples),
        "n_features_in": int(n_features),
        "max_possible_components": int(min(n_samples - 1, n_features)),
        "variance_target": float(args.pca_var),
        "n_components_kept": n_comp,
        "variance_actually_retained": var_kept,
        "first_component_ratio": float(evr_full[0]),
        **thresholds,
    }
    print(f"[PCA] {n_features}-d features, n = {n_samples}; "
          f"kept {n_comp} components for {var_kept*100:.2f}% of the variance "
          f"(target {args.pca_var*100:.0f}%; rank limit {pca_info['max_possible_components']})")

    # K sweep
    ks=list(range(args.k_min, args.k_max+1))
    inertias=[]; sils=[]; dbs=[]; chs=[]
    labels_by_k={}   # keep every partition so k can be compared afterwards (e.g. k=2 vs k=7)
    for k in ks:
        km=MiniBatchKMeans(n_clusters=k, random_state=args.seed, batch_size=min(512, max(64, len(Xp)//4))) if args.algo=="minibatch"            else KMeans(n_clusters=k, n_init=10, random_state=args.seed)
        km.fit(Xp); inertias.append(float(km.inertia_)); labels=km.predict(Xp)
        labels_by_k[k]=labels.astype(int)
        try: sils.append(float(silhouette_score(Xp, labels)))
        except Exception: sils.append(float("nan"))
        try: dbs.append(float(davies_bouldin_score(Xp, labels)))
        except Exception: dbs.append(float("nan"))
        try: chs.append(float(calinski_harabasz_score(Xp, labels)))
        except Exception: chs.append(float("nan"))

    # Every partition of the sweep, so that the relation between two values of k
    # (e.g. the selected k = 2 against k = 7) can be examined without rerunning.
    labels_df=pd.DataFrame({"date": df_used["date"].to_numpy()})
    for k in ks:
        labels_df[f"k{k}"]=labels_by_k[k]
    labels_df.to_csv(out/"labels_by_k.csv", index=False, encoding="utf-8")

    # One tidy table of the k diagnostics, ready to become a supplementary figure.
    pd.DataFrame({"k":ks,"inertia":inertias,"silhouette":sils,
                  "davies_bouldin":dbs,"calinski_harabasz":chs,
                  "cluster_sizes":[",".join(str(int(n)) for n in
                                            np.bincount(labels_by_k[k], minlength=k)) for k in ks]
                  }).to_csv(out/"k_diagnostics.csv", index=False, encoding="utf-8")

    # Plots
    def plot_curve(out_dir, ks, values, ylabel, title, name):
        plt.figure(); plt.plot(ks, values, marker="o"); plt.xlabel("k"); plt.ylabel(ylabel); plt.title(title)
        plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout(); plt.savefig(Path(out_dir)/name); plt.close()
    plot_curve(out, ks, inertias, "Inertia", "Elbow (Inertia)", "elbow_inertia.png")
    plot_curve(out, ks, sils, "Silhouette (higher=better)", "Silhouette vs k", "silhouette.png")
    plot_curve(out, ks, dbs, "Davies-Bouldin (lower=better)", "Davies-Bouldin vs k", "davies_bouldin.png")
    plot_curve(out, ks, chs, "Calinski-Harabasz (higher=better)", "Calinski-Harabasz vs k", "calinski_harabasz.png")

    # Choose k
    if np.all(np.isnan(np.array(sils))):
        y=(np.array(inertias)-np.min(inertias))/(np.max(inertias)-np.min(inertias)+1e-9); d2=np.diff(y, n=2); k_star=ks[int(np.argmin(d2))+1] if len(d2)>0 else ks[0]
    else:
        k_star=ks[int(np.nanargmax(np.array(sils)))]

    km=MiniBatchKMeans(n_clusters=k_star, random_state=args.seed, batch_size=min(512, max(64, len(Xp)//4))) if args.algo=="minibatch"        else KMeans(n_clusters=k_star, n_init=10, random_state=args.seed)
    final_labels=km.fit_predict(Xp)

    out_df=df_used.copy(); out_df["cluster"]=final_labels
    out_df.to_csv(out/"cluster_assignments_by_date.csv", index=False, encoding="utf-8")

    # 2D PCA viz
    pca2=PCA(n_components=2, random_state=args.seed); X2=pca2.fit_transform(Xs)
    plt.figure(); plt.scatter(X2[:,0], X2[:,1], c=final_labels)
    for i, dt in enumerate(out_df["date"]):
        if i % max(1, len(out_df)//60)==0:
            plt.annotate(dt, (X2[i,0], X2[i,1]), fontsize=6)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("PCA(2D) of fused embeddings by date")
    plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout(); plt.savefig(out/"pca2_scatter.png", dpi=220); plt.close()

    # Metrics
    sizes=out_df["cluster"].value_counts().sort_index()
    metrics={"k_candidates":ks,"inertia":inertias,"silhouette":sils,"davies_bouldin":dbs,"calinski_harabasz":chs,"chosen_k":int(k_star),
             "fusion":args.fusion,"require_all":bool(args.require_all),"modalities":len(roots),"embed_dim":int(embed_dim),
             "pca":pca_info,
             "n_dates":int(len(out_df)),
             "cluster_sizes":{str(c):int(n) for c,n in sizes.items()},
             "input_dirs":[str(r) for r in roots],
             "recursive":bool(args.recursive),
             "list_file":str(args.list_file),
             "backbone":args.backbone,"algo":args.algo,"seed":int(args.seed),
             "versions":{"torch":torch.__version__,"torchvision":torchvision.__version__,
                         "sklearn":sklearn.__version__,"numpy":np.__version__}}
    with open(out/"metrics.json","w",encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))

    print(f"Processed dates: {len(out_df)}; modalities={len(roots)}; chosen k = {k_star}")
    print(f"Cluster sizes: {dict(sizes)}")
    print(f"PCA components kept: {pca_info['n_components_kept']} "
          f"({pca_info['variance_actually_retained']*100:.2f}% of variance)")
    print(f"Wrote: {out/'cluster_assignments_by_date.csv'}")
    print(f"Wrote: {out/'pca_explained_variance.csv'}, {out/'pca_scree.png'}, {out/'metrics.json'}")

if __name__=='__main__':
    main()
