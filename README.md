# Wind speed correction

This repository contains the analysis pipeline used to bias-correct CMIP6 wind speed against HadISD
station observations, compute climate hazard metrics from CMIP6 output, and generate paper figures.

Scripts communicate via intermediate files on disk (pickle/NetCDF), not Python imports, so they
must be run in the order below. All scripts were run on NERSC Perlmutter and contain hardcoded
paths to shared CMIP6 mirrors and scratch directories (e.g. `/pscratch/sd/...`,
`/global/cfs/projectdirs/m3522/...`) — update these paths for your own environment before running.

## Pipeline

### 1. HadISD station metadata prep
- `convert_station_info.py` — converts the raw HadISD station info `.txt` file to `.csv`
  (`STATION,LATITUDE,LONGITUDE,UNKNOWN`). Output consumed by the correction scripts below.

### 2. Wind speed bias correction (HadISD -> CMIP6)
- `HadISD_build_station_cache.py` — one-time cache of daily mean and daily maximum wind speed for
  every HadISD station (1980-2014), read by the training script below.
- `HadISD_windspeed_correction_v2.py` — **training script used for the results in the paper.**
  Same station-to-cell matching and EQM settings as `HadISD_windspeed_correction.py`, but reads
  the station cache and averages stations with `np.nanmean`, so days on which every station is
  missing are dropped rather than entering training as 0.0 m/s. Usage:
  `python HadISD_windspeed_correction_v2.py MODEL MODE [--members ...]`, MODE = `avg` or `max`.
- `HadISD_windspeed_correction.py` — original training script (retained for reference; its
  station averaging is corrected for the all-stations-missing case, but the paper results were
  produced with the v2 script above). Trains empirical quantile mapping (EQM, via `xsdba`) between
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

- `WELDER_wind_multimodel_mean.py` — regrids the corrected and uncorrected wind exceedance-day
  files to a common 1-degree grid and computes the equal-weight multi-model mean (ensemble members
  averaged within each model first). Requires the `eConda2` environment.

### 5. Paper figures
- `paper_figure_1_station_map.py` — HadISD station map
- `paper_figure_3_4_coverage.py` — data coverage figures
- `paper_figure_4_1_mapping_factors.py` — mapping factor figure
- `paper_figure_4_2_corrected_vs_uncorrected.py` — corrected vs. uncorrected wind speed comparison
- `paper_figure_4_3_max_vs_avg.py` — max vs. average wind speed comparison
- `paper_figure_future_change_agreement.py` — future change / model agreement figure
- `paper_figure_pipeline_flowchart.py` — pipeline flowchart figure

### 6. Evaluation and sensitivity analyses (paper Section 4 and Supplement)
These scripts produce the cross-validation, gap-fill, upper-tail, QDM and model-agreement results
reported in the revised paper. Top-level scripts (run with the `xsdbaConda` environment) are listed
first; the scripts in `analysis/` summarise their output and compute the numbers and figures quoted
in the text. As above, paths are hardcoded for NERSC and must be edited. Most scripts take
`WELDER_RERUN_DIR` or a rerun directory defined at the top of the file.

Top level:
- `HadISD_cv_evaluate.py`, `HadISD_cv_summarize.py` — blocked temporal cross-validation (train
  1980-96 / test 1997-2014 and the reverse; trained with `HadISD_windspeed_correction_v2.py
  --train-years`): bias in quantiles, annual maximum and exceedance days against held-out station
  data (Section 4.1).
- `HadISD_cv_extrap_evaluate.py` — out-of-sample comparison of treatments above the top quantile
  node (constant, additive, none).
- `HadISD_gapfill_withheld.py` — withheld-cell test of the interpolated mapping factors.
- `HadISD_sfcwindmax_cv_train.py`, `HadISD_sfcwindmax_cv_evaluate.py` — cross-validation with
  `sfcWindmax` as the model predictor.
- `build_cell_masks.py` — per-model cell-type masks (station-calibrated / interpolated / outside
  CONUS), released with the dataset.
- `compare_mapping_factors.py` — compares mapping factors between two training runs.
- `WELDER_CMIP6_Wind_Exceedance_Days_DirectWindow.py` — exceedance days for the direct 2041-2060
  window (Supplementary Text S1).

`analysis/`:
- Evaluation summaries: `cv_region_split.py`, `cv_nq100_vs_nq20.py`, `cv_check_30_40.py`,
  `extrap_summary.py`, `gapfill_summary.py`, `gapfill_clean_subset.py`, `swm_vs_uasvas_cv.py`.
- Upper tail: `tail_diagnostics.py`, `tail_diagnostics_region.py`, `tail_sensitivity.py`,
  `tail_sensitivity_hist.py` (share of exceedances from beyond the top node; 20 vs 100 nodes;
  nearest vs linear interpolation).
- EQM vs QDM: `qdm_comparison.py`, `qdm_quantiles.py`, `qdm_quantiles_nq100.py`.
- Station data and gap-filling diagnostics: `hadisd_reporting_stats.py`,
  `station_agg_and_monotonic.py`, `monofix_test.py`.
- Section 4 numbers: `num_41_mapping_factors.py`, `num_44_agreement.py`,
  `num_44b_ssp370_hotspot.py`, `num_44c_raw_vs_corrected_hotspot.py`,
  `num_44d_direct_agreement.py`, `num_family_agreement.py`, `num_r1m6_composition.py`.
- Figures and dataset: `regen_figs_4_5.py`, `regen_fig3_and_SI_maxfactors.py`,
  `regen_fig6_dropAWI.py`, `regen_fig6_direct.py`, `fig_cell_type_maps.py`,
  `build_zenodo_release.py` (assembles the files deposited in the dataset record).

## Dependencies

`numpy`, `xarray`, `pandas`, `scipy`, `xsdba`, `xesmf`, `geopandas`, `shapely`, `pyyaml`,
`matplotlib`, `netCDF4`. Step 4 regridding additionally requires the TempestRemap command-line
tools.

### Software versions

Analyses were run in two conda environments:

| Environment | Used for | Python | Key packages |
|---|---|---|---|
| `eConda2` | Regridding to the common 1° grid and multi-model means (`WELDER_wind_multimodel_mean.py`, `paper_figure_future_change_agreement.py`) | 3.11.7 | xesmf 0.8.8, xarray 2025.1.2, numpy 1.26.4, scipy 1.15.2 |
| `xsdbaConda` | Quantile-mapping (`xsdba`) analyses | 3.14.2 | xsdba 0.5.0, xarray 2025.12.0, numpy 2.3.5, scipy 1.16.3 |

## Data

Raw HadISD station data and CMIP6 model output are not included in this repository due to size;
CMIP6 data is available via ESGF, and HadISD data via the Met Office. See the paper's Methods
section for the specific model list, experiments (ssp245/ssp370/ssp585), and warming-level
definitions used.
