"""
WELDER_CMIP6_Wind_Exceedance_Days_DirectWindow.py

Exceedance-day statistics for a DIRECT calendar window (default 2041-2060, labelled "2050"), computed from the output of
HadISD_apply_windspeed_correction.py run with WELDER_EXTRA_WINDOW=calendar_2041_2060. Unlike the main pipeline
(WELDER_CMIP6_Wind_Exceedance_Days_Corrected.py), nothing is interpolated between warming-level windows: the annual counts and percentiles
come straight from the 20 years of the window, so every model/member that has data for the window gets a value (including
models, such as AWI-CM-1-1-MR under SSP2-4.5, whose last warming-level anchor is before 2050).

Reuses reshape_to_year_month_day() and calc_windspeed_exceedance_days() from the main exceedance script, so thresholds
(5-195 mph in 10 mph steps), percentiles, the 365-day year and the unit conversion are identical.

Usage:  python WELDER_CMIP6_Wind_Exceedance_Days_DirectWindow.py MODEL EXPERIMENT MODE [WINDOW]
        MODE = avg|max ; WINDOW defaults to calendar_2041_2060
Requires WELDER_RERUN_DIR (reads/writes <WELDER_RERUN_DIR>/corrected_windspeeds{_max}/). Writes, per member and variant:
        WELDER2_global_{model}_{member}_windspeed_{corrected|uncorrected}_{experiment}_direct_{Y0}-{Y1}.nc
        with variable windspeed_days(latitude, longitude, threshold, percentile) and attribute window.
"""
import os
import sys
import glob
import numpy as np
import xarray as xr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import WELDER_CMIP6_Wind_Exceedance_Days_Corrected as E  # noqa: E402  (helper functions only; its main() is not run)

THRESHOLDS_MPH = np.arange(5, 205, 10)
PERCENTILES = [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95]


def main():
    model, experiment, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    window = sys.argv[4] if len(sys.argv) > 4 else "calendar_2041_2060"
    if mode not in ("avg", "max"):
        sys.exit("MODE must be avg or max")
    rerun = os.environ.get("WELDER_RERUN_DIR")
    if not rerun:
        sys.exit("Set WELDER_RERUN_DIR (this script never touches the original output directories).")
    out_dir = os.path.join(rerun, "corrected_windspeeds_max" if mode == "max" else "corrected_windspeeds")
    _, y0, y1 = window.split("_")
    y0, y1 = int(y0), int(y1)
    thresholds = E.convert_mph_to_m_s(THRESHOLDS_MPH)

    for variant, label in (("adjusted", "corrected"), ("unadjusted", "uncorrected")):
        files = sorted(glob.glob(os.path.join(out_dir, f"WELDER2_global_{model}_*_windspeed_{variant}_{experiment}_{window}.nc")))
        if not files:
            print(f"No {variant} files for {model} {experiment} {window} in {out_dir}")
            continue
        for f in files:
            member = os.path.basename(f).replace(f"WELDER2_global_{model}_", "").replace(f"_windspeed_{variant}_{experiment}_{window}.nc", "")
            out_file = os.path.join(out_dir, f"WELDER2_global_{model}_{member}_windspeed_{label}_{experiment}_direct_{y0}-{y1}.nc")
            if os.path.exists(out_file):
                print(f"exists, skipping: {out_file}")
                continue
            ds = xr.open_dataset(f)
            da = ds["windspeed"]
            lat, lon = ds["latitude"].values, ds["longitude"].values
            arr = E.reshape_to_year_month_day(da, y0, y1)
            print(f"{model} {member} {variant} {window}: {arr.shape[0]} years")
            result, _, _ = E.calc_windspeed_exceedance_days(thresholds=thresholds, percentile_list=PERCENTILES, lat=lat, lon=lon, windspeed_array=arr)
            out = xr.Dataset({"windspeed_days": (["latitude", "longitude", "threshold", "percentile"], result)},
                             coords={"latitude": lat, "longitude": lon, "threshold": THRESHOLDS_MPH, "percentile": PERCENTILES},
                             attrs={"window": f"{y0}-{y1} (direct calendar window, no interpolation)", "n_years": int(arr.shape[0])})
            out.to_netcdf(out_file)
            ds.close()


if __name__ == "__main__":
    main()
