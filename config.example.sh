# Local paths for scripts/run_pipeline.sh.
# Copy to config.sh (ignored by git) and edit:   cp config.example.sh config.sh

# Directory holding the AEL files atn_aerosol_2016 ... atn_aerosol_2022
# (available from the corresponding author; see README)
AEL_DIR="/path/to/ael"

# Root of the PMPL quick-look images, laid out as <root>/<year>/bsr/v3_bsr_YYYYMMDD.gif
# or as one flat directory of v3_bsr_YYYYMMDD.gif files
QUICKLOOK_ROOT="/path/to/quicklook"

# Glob of the ERA5 500-hPa geopotential files written by src/12_download_era5.py
ERA5_GLOB="/path/to/era5/reanalysis-era5-pressure-levels_*.nc"

# Number of permutations for the composite test (10000 in the paper)
N_PERM=10000
