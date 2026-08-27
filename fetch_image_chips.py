#!/usr/bin/env python3
"""
Fetch small RGB image chips around the OSBS tower for the thumbnail row
under the spectra figure: NEON AOP (from the tile fetch_aviris.py already
cached, no network), and MODIS / Landsat (HLS) / EMIT via AppEEARS "area"
tasks (GeoTIFF output).

Each chip uses whatever real scene each product actually has available --
the Landsat and EMIT chips are pulled for the exact same date fetch_modis_
landsat.py / fetch_emit.py already found for the point spectrum (run those
first), rather than an independently-chosen date, so the thumbnail always
matches what's plotted. For Landsat that's usually not a 2021 campaign date
(no clear scene at the tower pixel in the window; see fetch_modis_landsat.py)
and for EMIT it's a same-season date from a later year (EMIT launched after
2021). Every chip is labeled with its real date in the figure, not silently
presented as if from the 2021 window.

Requires an Earthdata Login for the MODIS/Landsat/EMIT chips (same
EARTHDATA_USERNAME / EARTHDATA_PASSWORD as fetch_modis_landsat.py /
fetch_emit.py). The NEON AOP chip only needs the tile already downloaded by
fetch_aviris.py.
"""

import argparse
import re

import h5py
import numpy as np
import requests
import tifffile

from osbs_common import (
    DATA_DIR, DATE_START, EMIT_PRODUCT, LANDSAT_PRODUCT, MODIS_PRODUCT,
    NEON_SITE, RGB_WINDOWS, TOWER_EASTING, TOWER_LAT, TOWER_LON, TOWER_NORTHING,
    appeears_area_task, appeears_login, appeears_wait_and_fetch_files, aviris_tile_dates,
    bbox_polygon_geojson, format_date_list, load_series, save_chip, is_chip_cached,
)

# Each sized for a similar few-pixel context at its own sensor's native
# resolution, so the chips' physical ground footprints are NOT consistent
# with each other (200 m across for AVIRIS-NG up to 1500 m for MODIS) --
# build_figure.py draws a scale bar on each chip to make that explicit
# instead of forcing them to a shared (and mostly uninformative) extent.
MODIS_CHIP_HALFWIDTH_M = 750           # ~3x3 500 m pixels of context
LANDSAT_CHIP_HALFWIDTH_M = 150         # ~10x10 30 m pixels
EMIT_CHIP_HALFWIDTH_M = 180            # ~6x6 60 m pixels
AVIRIS_CHIP_HALFWIDTH_M = 100          # ~200x200 1 m pixels


def _percentile_stretch_rgb(r, g, b, valid):
    # Shared stretch across all three bands. Per-band independent stretching
    # was tried and reverted: it distorted AVIRIS-NG's natural coloring and
    # gave EMIT an artificial magenta cast. MODIS looking mostly gray here
    # reflects genuine low hue-contrast in a coarse, mixed 500 m pixel over
    # sand+pine, not a rendering bug -- see the raw per-pixel band values
    # (r/g/b track each other closely; brightness varies, hue barely does).
    rgb = np.stack([r, g, b], axis=-1)
    lo, hi = np.nanpercentile(rgb[valid], [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    rgb[~valid] = 0
    return rgb


def _find_band(files, layer_substr):
    match = next((p for name, p in files.items() if layer_substr in name), None)
    if match is None:
        raise KeyError(f"no downloaded file matched layer '{layer_substr}' "
                        f"(got: {list(files.keys())})")
    if match.suffix == ".nc":
        with h5py.File(match, "r") as f:
            return f["reflectance"][0]  # (1, rows, cols) -> (rows, cols)
    return tifffile.imread(match)


def fetch_aviris_chip():
    h5_files = sorted((DATA_DIR / "aop").rglob("*reflectance.h5"))
    if not h5_files:
        print("[chip:aviris] no cached NEON AOP tile; run fetch_aviris.py first.")
        return None, {}

    with h5py.File(h5_files[0], "r") as f:
        site_key = list(f.keys())[0]
        refl_group = f[site_key]["Reflectance"]
        data = refl_group["Reflectance_Data"]
        no_data = data.attrs["Data_Ignore_Value"]
        scale = data.attrs["Scale_Factor"]
        wl = refl_group["Metadata"]["Spectral_Data"]["Wavelength"][()]
        map_info = refl_group["Metadata"]["Coordinate_System"]["Map_Info"][()].decode().split(",")
        px, py = float(map_info[5]), float(map_info[6])
        x0, y0 = float(map_info[3]), float(map_info[4])

        nrows, ncols, _ = data.shape
        easting = x0 + (np.arange(ncols) + 0.5) * px
        northing = y0 - (np.arange(nrows) + 0.5) * py
        col_mask = np.abs(easting - TOWER_EASTING) <= AVIRIS_CHIP_HALFWIDTH_M
        row_mask = np.abs(northing - TOWER_NORTHING) <= AVIRIS_CHIP_HALFWIDTH_M
        r0, r1 = np.where(row_mask)[0][[0, -1]]
        c0, c1 = np.where(col_mask)[0][[0, -1]]

        # Average every hyperspectral band inside each RGB window (matching
        # Landsat OLI's true-color band ranges) rather than picking one
        # single narrow band as a stand-in for "red"/"green"/"blue".
        channel_idx = {
            ch: np.where((wl >= lo) & (wl <= hi))[0]
            for ch, (lo, hi) in RGB_WINDOWS.items()
        }
        for ch, idx in channel_idx.items():
            if len(idx) == 0:
                raise RuntimeError(f"no AVIRIS-NG bands fall inside the {ch} window {RGB_WINDOWS[ch]}")
        band_crop = data[r0:r1 + 1, c0:c1 + 1, :].astype(float)

        valid_all = band_crop != no_data
        valid_crop = np.all(valid_all[..., np.concatenate(list(channel_idx.values()))], axis=-1)
        full_mask = np.zeros((nrows, ncols), dtype=bool)
        full_mask[r0:r1 + 1, c0:c1 + 1] = valid_crop
        date_str = format_date_list(aviris_tile_dates(refl_group, full_mask))

    band_crop_scaled = np.where(valid_all, band_crop / scale, np.nan)
    channels = []
    for ch in ("red", "green", "blue"):
        channels.append(np.nanmean(band_crop_scaled[..., channel_idx[ch]], axis=-1))
    # np.all above over a per-pixel mix of bands from all 3 windows is a
    # coarse validity check; good enough since NEON's no-data pixels are
    # whole-pixel dropouts, not per-band.
    rgb = _percentile_stretch_rgb(channels[0], channels[1], channels[2], valid_crop)
    print(f"[chip:aviris] built from cached tile {h5_files[0].name} "
          f"({len(channel_idx['red'])}/{len(channel_idx['green'])}/{len(channel_idx['blue'])} "
          f"bands averaged per R/G/B), flown {date_str}")
    return rgb, {"date": date_str}


def fetch_modis_chip(token, date):
    """`date` is the exact scene fetch_modis_landsat.py already picked as the
    clearest for the point spectrum, so the thumbnail and the plotted
    numbers always agree."""
    geo = bbox_polygon_geojson(TOWER_LAT, TOWER_LON, MODIS_CHIP_HALFWIDTH_M)
    layers = [(MODIS_PRODUCT, b) for b in ("sur_refl_b01_1", "sur_refl_b04_1", "sur_refl_b03_1")]
    task_id = appeears_area_task(
        token, f"{NEON_SITE}_chip_modis_{date}", layers, date, date, geo,
    )
    files = appeears_wait_and_fetch_files(token, task_id, DATA_DIR / "appeears_chips")
    red = _find_band(files, "sur_refl_b01_1")
    green = _find_band(files, "sur_refl_b04_1")
    blue = _find_band(files, "sur_refl_b03_1")
    valid = (red > -1) & (green > -1) & (blue > -1)  # fill is -28672; valid reflectance is 0-1.6
    rgb = _percentile_stretch_rgb(red, green, blue, valid)
    print(f"[chip:modis] {date} ({valid.sum()}/{valid.size} valid px)")
    return rgb, {"date": date}


def fetch_landsat_chip(token, date):
    """`date` is the exact scene fetch_modis_landsat.py already found for the
    point spectrum, so the thumbnail and the plotted numbers always agree."""
    geo = bbox_polygon_geojson(TOWER_LAT, TOWER_LON, LANDSAT_CHIP_HALFWIDTH_M)
    layers = [(LANDSAT_PRODUCT, b) for b in ("B04", "B03", "B02")]
    task_id = appeears_area_task(
        token, f"{NEON_SITE}_chip_landsat_{date}", layers, date, date, geo,
    )
    files = appeears_wait_and_fetch_files(token, task_id, DATA_DIR / "appeears_chips")
    red = _find_band(files, "_B04_").astype(float)
    green = _find_band(files, "_B03_").astype(float)
    blue = _find_band(files, "_B02_").astype(float)
    valid = (red != -9999) & (green != -9999) & (blue != -9999)
    rgb = _percentile_stretch_rgb(red, green, blue, valid)
    print(f"[chip:landsat] {date} ({valid.sum()}/{valid.size} valid px)")
    return rgb, {"date": date}


def fetch_emit_chip(token, emit_date):
    band_meta = requests.get(
        f"https://appeears.earthdatacloud.nasa.gov/api/product/{EMIT_PRODUCT}", timeout=30,
    ).json()
    band_wl = {
        v["Layer"]: v["Info"]["multiband_config"]["meta"]["wavelength"]
        for v in band_meta.values()
        if isinstance(v, dict) and re.fullmatch(r"B\d{3}", v.get("Layer", ""))
    }
    # Every EMIT band whose center falls in each RGB window (matching
    # Landsat OLI's true-color ranges), to be averaged into that channel.
    window_layers = {
        ch: sorted(b for b, wl in band_wl.items() if lo <= wl <= hi)
        for ch, (lo, hi) in RGB_WINDOWS.items()
    }
    for ch, layers in window_layers.items():
        if not layers:
            raise RuntimeError(f"no EMIT bands fall inside the {ch} window {RGB_WINDOWS[ch]}")
    all_layers = sorted({b for layers in window_layers.values() for b in layers})

    geo = bbox_polygon_geojson(TOWER_LAT, TOWER_LON, EMIT_CHIP_HALFWIDTH_M)
    # AppEEARS bundles all requested EMIT bands into a single .nc file with
    # a proper "wavelengths" array to line them up -- one task covers every
    # band needed for all three channels, no per-band disambiguation needed.
    task_id = appeears_area_task(
        token, f"{NEON_SITE}_chip_emit_{emit_date}", [(EMIT_PRODUCT, b) for b in all_layers],
        emit_date, emit_date, geo, output_format="netcdf4", orthorectify=True,
    )
    files = appeears_wait_and_fetch_files(token, task_id, DATA_DIR / "appeears_chips")
    nc_files = [p for p in files.values() if p.suffix == ".nc"]
    if len(nc_files) != 1:
        raise RuntimeError(f"expected exactly 1 .nc file for EMIT chip, got {len(nc_files)}")
    with h5py.File(nc_files[0], "r") as f:
        reflectance = f["reflectance"][()].astype(float)  # (n_bands, rows, cols)
        wavelengths = f["wavelengths"][()]

    valid_all = reflectance != -9999
    refl_masked = np.where(valid_all, reflectance, np.nan)
    channels = []
    counts = {}
    for ch, layers in window_layers.items():
        idx = [int(np.argmin(np.abs(wavelengths - band_wl[b]))) for b in layers]
        counts[ch] = len(idx)
        channels.append(np.nanmean(refl_masked[idx], axis=0))
    valid = np.all(valid_all, axis=0)
    rgb = _percentile_stretch_rgb(channels[0], channels[1], channels[2], valid)
    print(f"[chip:emit] {emit_date} ({valid.sum()}/{valid.size} valid px; "
          f"{counts['red']}/{counts['green']}/{counts['blue']} bands averaged per R/G/B)")
    return rgb, {"date": str(emit_date)}


def main(force=False):
    if not force and is_chip_cached("aviris"):
        print("[chip:aviris] already cached; pass --force to re-fetch.")
    else:
        rgb, meta = fetch_aviris_chip()
        save_chip("aviris", rgb, meta)

    token = appeears_login()
    if token is None:
        print("[chip] WARNING: EARTHDATA_USERNAME/PASSWORD not set; "
              "skipping MODIS/Landsat/EMIT chips.")
        return

    if not force and is_chip_cached("modis"):
        print("[chip:modis] already cached; pass --force to re-fetch.")
    else:
        _, modis_meta = load_series("modis")
        modis_date = modis_meta.get("date")
        if not modis_date:
            print("[chip:modis] no cached MODIS date (run fetch_modis_landsat.py first); skipping.")
            save_chip("modis", None)
        else:
            try:
                rgb, meta = fetch_modis_chip(token, modis_date)
            except Exception as exc:
                print(f"[chip:modis] ERROR: {exc}; skipping.")
                rgb, meta = None, {}
            save_chip("modis", rgb, meta)

    if not force and is_chip_cached("landsat"):
        print("[chip:landsat] already cached; pass --force to re-fetch.")
    else:
        _, landsat_meta = load_series("landsat")
        landsat_date = landsat_meta.get("date")
        if not landsat_date:
            print("[chip:landsat] no cached Landsat date (run fetch_modis_landsat.py first); skipping.")
            save_chip("landsat", None)
        else:
            try:
                rgb, meta = fetch_landsat_chip(token, landsat_date)
            except Exception as exc:
                print(f"[chip:landsat] ERROR: {exc}; skipping.")
                rgb, meta = None, {}
            save_chip("landsat", rgb, meta)

    if not force and is_chip_cached("emit"):
        print("[chip:emit] already cached; pass --force to re-fetch.")
    else:
        _, emit_meta = load_series("emit")
        emit_date = emit_meta.get("date")
        if not emit_date:
            print("[chip:emit] no cached EMIT date (run fetch_emit.py first); skipping.")
            save_chip("emit", None)
        else:
            try:
                rgb, meta = fetch_emit_chip(token, emit_date)
            except Exception as exc:
                print(f"[chip:emit] ERROR: {exc}; skipping.")
                rgb, meta = None, {}
            save_chip("emit", rgb, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached")
    main(**vars(parser.parse_args()))
