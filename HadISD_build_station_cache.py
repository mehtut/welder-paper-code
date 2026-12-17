"""
HadISD_build_station_cache.py

Builds a one-time cache of daily-average and daily-maximum wind speed for every HadISD
station used by the bias-correction training, so HadISD_windspeed_correction_v2.py does not
re-open and re-resample the station files for every grid cell, ensemble member and model.

Daily values are computed with open_hadisd_file() from HadISD_windspeed_correction.py (the
same function the original pipeline used: -2e30 -> NaN, then resample to 1D mean / max), so the
cached values match what the original training saw. Each station is stored on a fixed Gregorian
daily axis (1980-01-01 .. 2014-12-31) with NaN wherever the station has no observation.

Usage:
    python HadISD_build_station_cache.py OUT_DIR [N_PROCESSES]

Writes OUT_DIR/{station}.npz with arrays 'avg' and 'max' (float32, length 12784), plus
OUT_DIR/_index.txt listing stations with usable data in 1980-2014.
"""
import os
import sys
import warnings
import numpy as np
from multiprocessing import Pool

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction as H  # noqa: E402  (importing does not run main)

START_YEAR, END_YEAR = 1980, 2014
STATION_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hadisd_station_info_v343_2025f.csv")
HADISD_FILE = "/pscratch/sd/e/ebercosh/HadISD/hadisd.3.4.3.2025f_19310101-20250829_{station}.nc"
N_DAYS = (np.datetime64(f"{END_YEAR}-12-31") - np.datetime64(f"{START_YEAR}-01-01")).astype(int) + 1  # 12784
AXIS = np.arange(np.datetime64(f"{START_YEAR}-01-01"), np.datetime64(f"{END_YEAR + 1}-01-01"), dtype="datetime64[D]")


def build_one(args):
    station, out_dir = args
    out_file = os.path.join(out_dir, f"{station}.npz")
    if os.path.exists(out_file):
        return station, "cached"
    avg = np.full(N_DAYS, np.nan, dtype=np.float32)
    mx = np.full(N_DAYS, np.nan, dtype=np.float32)
    status = "no data in period"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        daily_avg, daily_max = H.open_hadisd_file(station=station, start_year=START_YEAR, end_year=END_YEAR)
    if daily_avg is not None:
        t = daily_avg.time.values.astype("datetime64[D]")
        idx = (t - AXIS[0]).astype(int)
        keep = (idx >= 0) & (idx < N_DAYS)
        avg[idx[keep]] = daily_avg.values[keep]
        mx[idx[keep]] = daily_max.values[keep]
        status = "ok"
    np.savez_compressed(out_file, avg=avg, max=mx)
    return station, status


def main():
    out_dir = sys.argv[1]
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(out_dir, exist_ok=True)

    table = H.open_csv_file(STATION_CSV)
    stations = [s for s in table["STATION"] if s[0] == "7"]
    have_file = [s for s in stations if os.path.exists(HADISD_FILE.format(station=s))]
    print(f"{len(stations)} WMO-7 stations in CSV, {len(have_file)} have a HadISD file on scratch", flush=True)

    with Pool(n_proc) as pool:
        results = []
        for k, res in enumerate(pool.imap_unordered(build_one, [(s, out_dir) for s in have_file], chunksize=4)):
            results.append(res)
            if k % 200 == 0:
                print(f"  {k}/{len(have_file)} done", flush=True)

    ok = sorted(s for s, st in results if st in ("ok", "cached"))
    with open(os.path.join(out_dir, "_index.txt"), "w") as f:
        f.write("\n".join(ok) + "\n")
    print(f"Done. {len(ok)} stations cached with data; {len(results) - len(ok)} had no data in {START_YEAR}-{END_YEAR}.")


if __name__ == "__main__":
    main()
