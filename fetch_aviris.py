#!/usr/bin/env python3
"""
Fetch NEON AOP (AVIRIS-NG) airborne reflectance, mask to NDVI > NDVI_THRESHOLD
pixels (osbs_common.py) within a 50 m buffer of the OSBS tower, and cache the mean+SE spectrum.

Requires a free NEON API token (create one at https://data.neonscience.org/
-> account -> "Get API Token") set as NEON_API_TOKEN in .env or the
environment. Downloads a ~580 MB reflectance tile the first time; re-running
this script skips both the tile download (neonutilities checks the local
file) and the whole computation (cached processed series) unless --force.
"""

import argparse
import os

import numpy as np

from osbs_common import (
    AOP_BUFFER_M, DATA_DIR, NDVI_THRESHOLD, NEON_SITE, NEON_YEAR,
    TOWER_EASTING, TOWER_NORTHING, WATER_VAPOR_WINDOWS,
    aviris_tile_dates, format_date_list, save_series, is_cached,
)


def load_aviris_ndvi_spectra():
    token = os.environ.get("NEON_API_TOKEN")
    if not token:
        print("[aviris] WARNING: NEON_API_TOKEN not set; skipping airborne panel. "
              "Get a free token at https://data.neonscience.org/ (account -> API Tokens).")
        return None, {}

    import h5py
    import neonutilities as nu

    aop_dir = DATA_DIR / "aop"
    aop_dir.mkdir(parents=True, exist_ok=True)
    nu.by_tile_aop(
        dpid="DP3.30006.001",
        site=NEON_SITE,
        year=NEON_YEAR,
        easting=TOWER_EASTING,
        northing=TOWER_NORTHING,
        buffer=AOP_BUFFER_M,
        token=token,
        savepath=str(aop_dir),
        check_size=False,
        skip_if_exists=True,
    )

    h5_files = sorted(aop_dir.rglob("*reflectance.h5"))
    if not h5_files:
        print("[aviris] WARNING: no reflectance tiles downloaded; skipping airborne panel.")
        return None, {}

    all_spectra = []
    dates_used = set()
    wl = None
    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            site_key = list(f.keys())[0]
            refl_group = f[site_key]["Reflectance"]
            data = refl_group["Reflectance_Data"]
            no_data = data.attrs["Data_Ignore_Value"]
            scale = data.attrs["Scale_Factor"]
            if wl is None:
                wl = refl_group["Metadata"]["Spectral_Data"]["Wavelength"][()]

            map_info = refl_group["Metadata"]["Coordinate_System"]["Map_Info"][()]
            parts = map_info.decode("utf-8").split(",")
            px_size_x, px_size_y = float(parts[5]), float(parts[6])
            x0, y0 = float(parts[3]), float(parts[4])  # UL corner easting/northing

            arr = data[()]  # (rows, cols, bands)
            nrows, ncols, _ = arr.shape
            cols_idx = np.arange(ncols)
            rows_idx = np.arange(nrows)
            easting = x0 + (cols_idx + 0.5) * px_size_x
            northing = y0 - (rows_idx + 0.5) * px_size_y
            ee, nn = np.meshgrid(easting, northing)
            dist = np.sqrt((ee - TOWER_EASTING) ** 2 + (nn - TOWER_NORTHING) ** 2)
            in_buffer = dist <= AOP_BUFFER_M

            red_idx = int(np.argmin(np.abs(wl - 660)))
            nir_idx = int(np.argmin(np.abs(wl - 860)))
            red = arr[..., red_idx].astype(float)
            nir = arr[..., nir_idx].astype(float)
            valid = (red != no_data) & (nir != no_data)
            with np.errstate(divide="ignore", invalid="ignore"):
                ndvi = (nir - red) / (nir + red)
            veg_mask = in_buffer & valid & (ndvi > NDVI_THRESHOLD)

            if not veg_mask.any():
                continue
            dates_used.update(aviris_tile_dates(refl_group, veg_mask))
            px_spectra = arr[veg_mask, :].astype(float)
            # NEON documents raw DN as valid only over [0, scale]; a handful of
            # bands (esp. near the water-vapor windows below) carry stray
            # values far outside that, which show up as physically impossible
            # reflectance (>1) spikes if not dropped here.
            px_spectra[(px_spectra == no_data) | (px_spectra < 0) | (px_spectra > scale)] = np.nan
            px_spectra = px_spectra / scale
            all_spectra.append(px_spectra)

    if not all_spectra:
        print(f"[aviris] WARNING: no vegetation (NDVI>{NDVI_THRESHOLD}) pixels found in buffer; skipping.")
        return None, {}

    stacked = np.concatenate(all_spectra, axis=0)
    mean = np.nanmean(stacked, axis=0)
    sem = np.nanstd(stacked, axis=0, ddof=1) / np.sqrt(stacked.shape[0])
    in_water_vapor = np.zeros_like(wl, dtype=bool)
    for lo, hi in WATER_VAPOR_WINDOWS:
        in_water_vapor |= (wl >= lo) & (wl <= hi)
    # Set masked bands to NaN rather than dropping them from the arrays, so
    # the plotted line actually breaks over these windows instead of drawing
    # a straight (implicitly interpolated) connector across missing data.
    mean[in_water_vapor] = np.nan
    sem[in_water_vapor] = np.nan
    date_str = format_date_list(sorted(dates_used))
    print(f"[aviris] NEON AOP: {stacked.shape[0]} NDVI>{NDVI_THRESHOLD} pixels "
          f"within {AOP_BUFFER_M} m of the tower, across {len(h5_files)} tile(s), "
          f"flown {date_str}")
    return {"wavelength": wl, "mean": mean, "sem": sem}, {"date": date_str}


def main(force=False):
    if not force and is_cached("aviris"):
        print("[fetch_aviris] already cached; pass --force to re-fetch.")
        return
    series, meta = load_aviris_ndvi_spectra()
    save_series("aviris", series, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached")
    main(**vars(parser.parse_args()))
