# WELDER

Code accompanying the WELDER methods paper (Scientific Reports, submission in prep). This
repository contains the analysis pipeline used to bias-correct CMIP6 wind speed against HadISD
station observations, compute climate hazard metrics from CMIP6 output, and generate the paper
figures.

Scripts communicate via intermediate files on disk (pickle/NetCDF), not Python imports, so they
must be run in the order below. All scripts were run on NERSC Perlmutter and contain hardcoded
paths to shared CMIP6 mirrors and scratch directories (e.g. `/pscratch/sd/...`,
`/global/cfs/projectdirs/m3522/...`) — update these paths for your own environment before running.

## Pipeline

### 1. HadISD station metadata prep
- `convert_station_info.py` — converts the raw HadISD station info `.txt` file to `.csv`
  (`STATION,LATITUDE,LONGITUDE,UNKNOWN`). Output consumed by the correction scripts below.

### 2. Wind speed bias correction (HadISD -> CMIP6)
- `HadISD_windspeed_correction.py` — trains empirical quantile mapping (EQM, via `xsdba`) between
  HadISD station wind speed and CMIP6 historical wind speed (from `uas`/`vas`) at each CONUS grid
  point. Writes `mapping_factors_multiplicative_{model}_{ensemble}[_max].pkl`.
- `fill_mapping_factors.py` — fills grid cells with no mapping factor (e.g. sparse station
  coverage) via 2D linear interpolation over the convex hull of existing data. Writes
  `mapping_factors_multiplicative_filled_{model}_{ensemble}[_max].pkl`.
- `fix_zero_mapping_factors.py` — clamps near-zero adjustment factors (AF < 0.01, from calm-day
  quantiles) to 1.0 in place, run on both unfilled and filled pkl files. Prevents these
  near-zero AFs from later propagating into spurious NaNs/zeros in the corrected output.
- `HadISD_apply_windspeed_correction.py` — applies the filled, fixed mapping factors to CMIP6 wind
  speed at each warming level, writing corrected (`_adjusted_`) and uncorrected (`_unadjusted_`)
  NetCDFs per model/ensemble/experiment.

### 3. CMIP6 climate hazard metrics
Each of the following computes one hazard metric from CMIP6 daily fields, aggregated by threshold
and percentile across warming levels:
- `WELDER_CMIP6_Degree_Days.py`
- `WELDER_CMIP6_Exceedance_Days.py`
- `WELDER_CMIP6_Freeze_Thaw_Cycles.py`
- `WELDER_CMIP6_Mold_Index_Days.py`
- `WELDER_CMIP6_Wind_Exceedance_Days.py` — wind exceedance from raw (uncorrected) CMIP6 wind speed
- `WELDER_CMIP6_Wind_Exceedance_Days_Corrected.py` — same metric, computed from the bias-corrected
  wind speed produced in step 2 (`HadISD_apply_windspeed_correction.py`)

### 4. Regridding and averaging
- `WELDER_CMIP6_regrid_tempest.py` — regrids metric output to a common lat/lon grid using
  TempestRemap (`GenerateRLLMesh`, `GenerateOverlapMesh`, `GenerateOfflineMap`, `ApplyOfflineMap`
  must be installed and on `PATH`).
- `WELDER_CMIP6_ensemble_averages.py` — averages across ensemble members of the same model.
- `WELDER_CMIP6_model_average.py` — averages the per-model results into a multi-model mean. Reads
  the ensemble-average output from the previous step when available.

### 5. Paper figures
- `paper_figure_1_station_map.py` — HadISD station map
- `paper_figure_3_4_coverage.py` — data coverage figures
- `paper_figure_4_1_mapping_factors.py` — mapping factor figure
- `paper_figure_4_2_corrected_vs_uncorrected.py` — corrected vs. uncorrected wind speed comparison
- `paper_figure_4_3_max_vs_avg.py` — max vs. average wind speed comparison
- `paper_figure_future_change_agreement.py` — future change / model agreement figure
- `paper_figure_pipeline_flowchart.py` — pipeline flowchart figure

## Dependencies

`numpy`, `xarray`, `pandas`, `scipy`, `xsdba`, `xesmf`, `geopandas`, `shapely`, `pyyaml`,
`matplotlib`, `netCDF4`. Step 4 regridding additionally requires the TempestRemap command-line
tools.

## Data

Raw HadISD station data and CMIP6 model output are not included in this repository due to size;
CMIP6 data is available via ESGF, and HadISD data via the Met Office. See the paper's Methods
section for the specific model list, experiments (ssp245/ssp370/ssp585), and warming-level
definitions used.
