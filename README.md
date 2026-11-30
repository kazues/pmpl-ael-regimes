# pmpl-ael-regimes

Analysis code for

> Suzuki, K., K. Nakamura, and M. Yabuki: Objective Identification of Aerosol
> Vertical-Structure Regimes from Long-Term Polarization Micro-Pulse Lidar
> Observations Over Coastal Antarctica. *SOLA*.
> https://doi.org/10.1007/s44393-026-00056-6

The code detects aerosol events in the aerosol-enhanced layers (AELs) identified
from polarization micro-pulse lidar (PMPL) observations at Syowa Station,
Antarctica (2016–2022). It then classifies the PMPL quick-look images of the
event peak days with a pre-trained ResNet50, PCA and *k*-means, and interprets
the resulting vertical-structure regimes with ERA5 500-hPa composites and an
event-block permutation test.

Citation metadata are in [`CITATION.cff`](CITATION.cff).

## Data

No data are included in this repository.

| Data | Source |
|---|---|
| PMPL observations and quick-look images, Syowa Station | NIPR Science Database, https://scidbase.nipr.ac.jp/modules/metadata/index.php?content_id=398 |
| ERA5 reanalysis, 500-hPa geopotential (daily 12 UTC, 0.5°, south of 40°S) | Copernicus Climate Data Store (CDS); download with `src/12_download_era5.py` |
| AEL dataset (files `atn_aerosol_YYYY`, derived following Hara et al. 2025) | available from the corresponding author on reasonable request |

The AEL files are whitespace-separated, one file per year, with the columns
fractional day of year, altitude (km), attenuated backscatter and depolarization
ratio. Only the ranges flagged as aerosol-enhanced are listed.

The quick-look images are the operational files `v3_bsr_YYYYMMDD.gif`. They are
expected either in `<root>/<year>/bsr/` or in one directory named `bsr`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # cartopy is easiest from conda-forge
cp config.example.sh config.sh         # then set the data paths
```

The figure scripts use the Lato font when it is installed; otherwise matplotlib
falls back to its default font.

## Running the analysis

ERA5 first (requires a CDS account and `~/.cdsapirc`):

```bash
python src/12_download_era5.py pressure \
    --start 2016-01-01 --end 2022-12-31 \
    --vars geopotential --levels 500 \
    --area -40 -180 -90 180 --grid 0.5 --times 12 \
    --threads 4 --out <ERA5_DIR>
```

Then the whole chain, in the order given below:

```bash
bash scripts/run_pipeline.sh                              # published setting -> outputs/
bash scripts/run_pipeline.sh 1.8 2.0 0.8 outputs/strict   # stricter setting of Text S1
bash scripts/run_pca_sensitivity.sh                       # Table S5
```

The published thresholds are (*z*<sub>diff</sub>, *k*<sub>level</sub>,
*q*<sub>abs</sub>) = (1.6, 1.8, 0.7). The command-line defaults of
`01_detect_events.py` are the stricter setting, so pass the thresholds
explicitly when running it by hand. The run should reproduce 315 event days,
254 events, *k* = 2 with 183 / 71 events, and 893 significant grid points
(1.2% of the domain) at FDR *q* = 0.05.

In the published run, cluster 1 is regime 1 (deep) and cluster 0 is regime 2
(shallow). *k*-means numbers clusters arbitrarily, so check this mapping (the
larger cluster is regime 1) if a different software version changes the numbering.

## Scripts

| Step | Script | Paper |
|---|---|---|
| 1 | `src/01_detect_events.py` | Sect. 2.3, Text S1: event detection and per-year grid search |
| 2 | `src/02_yearwise_summary.py` | Table S1 |
| 3 | `src/03_make_target_list.py` | peak day of each event (dates to classify) |
| 4 | `src/04_stage_quicklook_images.py` | collects the quick-look images of those dates |
| 5 | `src/05_cluster_images.py` | Sects. 2.4–2.5: ResNet50 features, standardization, PCA (95%), *k*-means for *k* = 2–15 |
| 6 | `src/06_cluster_k_diagnostics.py` | Fig. S2 (validation indices against *k*), Table S6 (*k* = 2 against *k* = 7) |
| 7 | `src/07_table_s5_pca_sensitivity.py` | Table S5 (use `scripts/run_pca_sensitivity.sh`) |
| 8 | `src/08_average_images_by_cluster.py` | mean and standard-deviation images of each regime (Sect. 2.5) |
| 9 | `src/09_layer_depth_stats.py` | Sect. 3.2: layer tops, Mann–Whitney *U* and Brown–Forsythe tests; writes `layer_depth_by_day.csv` |
| 10 | `src/10_regime_statistics.py` | Tables S3, S4, S7 and the seasonal and single-day checks in Sect. 3.2 |
| 11 | `src/11_table_s2_catalogue.py` | Table S2 (event catalogue) |
| 12 | `src/12_download_era5.py` | ERA5 download from the CDS |
| 13 | `src/13_composite_significance_test.py` | Sect. 2.6, Text S3: composites, event-block permutation test, FDR |
| 14 | `src/14_composite_diagnostics.py` | Sect. 3.3: extremes and locations of the composite fields |

| Figure | Script |
|---|---|
| Fig. 1 | `src/fig1_workflow.py` |
| Fig. 2 | `src/fig2_monthly.py` |
| Fig. 3 | `src/fig3_vertical_structure.py` |
| Fig. 4 | `src/fig4_composites.py` (reads the output of step 13) |
| Fig. S1 | `src/figS1_quicklook_examples.py` |
| Fig. S2 | `src/06_cluster_k_diagnostics.py` (`k_diagnostics.png`) |
| Fig. S3 | `src/figS3_seasonality_duration.py` |
| Fig. S4 | `src/figS4_interannual.py` (also prints the year × regime χ² test) |
| Fig. S5 | `src/figS5_detection_criteria.py` |

The file names written by `01_detect_events.py` contain "qabs08" for
historical reasons. This does not reflect the value of *q*<sub>abs</sub> used.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The
article is published open access under a CC BY license.

## Provenance

This repository was started from the authors' private working repository at
commit `200eb68` (13 November 2026, the second-revision resubmission). The
history was not carried over. Scripts were renamed to follow the order of the
analysis and the final figure and table numbers. Hard-coded paths were replaced
by arguments, and three scripts were added (`07`, `10`, `11`) for tables that
had previously been computed without a committed script. Their output was
checked against the published Tables S2, S3, S4, S6 and S7.
