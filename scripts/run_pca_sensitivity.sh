#!/usr/bin/env bash
# Table S5: rerun the clustering with 50-95% retained variance, then summarize.
# Run scripts/run_pipeline.sh first (it writes outputs/detection and outputs/bsr_staged).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-outputs}"
runs=()
for v in 0.50 0.70 0.80 0.90; do
  python src/05_cluster_images.py --input_dirs "$OUT/bsr_staged" \
      --list_file "$OUT/detection/target_list.txt" --out_dir "$OUT/cluster_pca$v" \
      --backbone resnet50 --algo kmeans --k_min 2 --k_max 15 --seed 42 --pca_var "$v"
  runs+=("$OUT/cluster_pca$v")
done
python src/07_table_s5_pca_sensitivity.py --runs "${runs[@]}" "$OUT/clustering" \
    --reference "$OUT/clustering/cluster_assignments_by_date.csv" \
    --out "$OUT/tables/table_s5_pca_sensitivity.csv"
