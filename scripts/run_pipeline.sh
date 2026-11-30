#!/usr/bin/env bash
# Run the whole analysis of the paper, in order.
#
#   bash scripts/run_pipeline.sh                          # published setting 1.6 / 1.8 / 0.7 -> outputs/
#   bash scripts/run_pipeline.sh 1.8 2.0 0.8 outputs/strict   # stricter setting of Text S1
#
# Paths are read from config.sh (copy config.example.sh) or from the environment:
#   AEL_DIR, QUICKLOOK_ROOT, ERA5_GLOB   (and optionally N_PERM)
# ERA5 must be downloaded beforehand with src/12_download_era5.py (see README).
# The clustering step needs PyTorch; a GPU is helpful but not required.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f config.sh ]] && source config.sh

Z_DIFF="${1:-1.6}"; K_LEVEL="${2:-1.8}"; Q_ABS="${3:-0.7}"; OUT="${4:-outputs}"
: "${AEL_DIR:?set AEL_DIR (directory holding atn_aerosol_YYYY)}"
: "${QUICKLOOK_ROOT:?set QUICKLOOK_ROOT (root of the quick-look images)}"
: "${ERA5_GLOB:?set ERA5_GLOB (ERA5 500-hPa netCDF files)}"
N_PERM="${N_PERM:-10000}"
mkdir -p "$OUT"
echo "thresholds z_diff=$Z_DIFF k_level=$K_LEVEL q_abs=$Q_ABS -> $OUT"

echo "[1] event detection and per-year parameter search (Sect. 2.3, Text S1, Table S1)"
python src/01_detect_events.py --input-dir "$AEL_DIR" --output-dir "$OUT/detection" \
    --z-diff "$Z_DIFF" --k-level "$K_LEVEL" --q-abs "$Q_ABS"
python src/02_yearwise_summary.py --input-dir "$OUT/detection" --output-dir "$OUT/summary"

echo "[2] one date per event (peak day) and staging of the quick-look images"
python src/03_make_target_list.py --episodes "$OUT/detection/aerosol_only_episodes_qabs08.csv" \
    --out "$OUT/detection/target_list.txt"
python src/04_stage_quicklook_images.py --source "$QUICKLOOK_ROOT" \
    --dates "$OUT/detection/target_list.txt" --out "$OUT/bsr_staged"

echo "[3] ResNet50 features, PCA, k-means (Sects. 2.4-2.5, Text S2)"
python src/05_cluster_images.py --input_dirs "$OUT/bsr_staged" \
    --list_file "$OUT/detection/target_list.txt" --out_dir "$OUT/clustering" \
    --backbone resnet50 --algo kmeans --k_min 2 --k_max 15 --seed 42
python src/06_cluster_k_diagnostics.py --labels "$OUT/clustering/labels_by_k.csv" --a 2 --b 7
python src/08_average_images_by_cluster.py --csv_assign "$OUT/clustering/cluster_assignments_by_date.csv" \
    --csv_map "$OUT/clustering/date_file_map_used.csv" --out_dir "$OUT/clustering/averages" \
    --modalities mod1 --std

echo "[4] layer heights and regime statistics (Sect. 3.2, Tables S2-S4, S7)"
python src/09_layer_depth_stats.py --input-dir "$AEL_DIR" \
    --clusters "$OUT/clustering/cluster_assignments_by_date.csv" --out-dir "$OUT/layer_depth"
python src/10_regime_statistics.py --by-day "$OUT/layer_depth/layer_depth_by_day.csv" \
    --episodes "$OUT/detection/aerosol_only_episodes_qabs08.csv" --out-dir "$OUT/tables"
python src/11_table_s2_catalogue.py --input-dir "$AEL_DIR" \
    --episodes "$OUT/detection/aerosol_only_episodes_qabs08.csv" \
    --clusters "$OUT/clustering/cluster_assignments_by_date.csv" \
    --by-day "$OUT/layer_depth/layer_depth_by_day.csv" \
    --out "$OUT/tables/Table_S2_event_catalogue.csv"

echo "[5] ERA5 composites and event-block permutation test (Sect. 2.6, Text S3)"
python src/13_composite_significance_test.py --era5_glob "$ERA5_GLOB" \
    --clusters "$OUT/clustering/cluster_assignments_by_date.csv" --out "$OUT/significance" \
    --n_perm "$N_PERM" --fdr 0.05 --hour 12 --level 500
python src/14_composite_diagnostics.py --dir "$OUT/significance" | tee "$OUT/significance/diagnostics.txt"

echo "[6] figures"
F="$OUT/figures"; mkdir -p "$F"
python src/fig1_workflow.py --out "$F/figure1.png"
python src/fig2_monthly.py --by-day "$OUT/layer_depth/layer_depth_by_day.csv" --out "$F/figure2.png"
python src/fig3_vertical_structure.py --input-dir "$AEL_DIR" \
    --by-day "$OUT/layer_depth/layer_depth_by_day.csv" --out "$F/figure3.png"
python src/fig4_composites.py --dir "$OUT/significance" --out "$F/figure4.png"
python src/figS1_quicklook_examples.py --source "$QUICKLOOK_ROOT" --out "$F/figureS1_quicklook_examples.png"
# Figure S2 is written by 06_cluster_k_diagnostics.py: $OUT/clustering/k_diagnostics.png
python src/figS3_seasonality_duration.py --by-day "$OUT/layer_depth/layer_depth_by_day.csv" \
    --episodes "$OUT/detection/aerosol_only_episodes_qabs08.csv" --out "$F/figureS3_seasonality_duration.png"
python src/figS4_interannual.py --input-dir "$AEL_DIR" \
    --table "$OUT/tables/Table_S2_event_catalogue.csv" --out "$F/figureS4_interannual.png"
python src/figS5_detection_criteria.py \
    --events "$OUT/detection/aerosol_only_best_events_by_year_qabs08.csv" \
    --out "$F/figureS5_detection_criteria.png"

echo "done: $OUT"
