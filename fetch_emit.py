#!/usr/bin/env python3
"""
Fetch an EMIT (EMIT_L2A_RFL.001) point spectrum at the OSBS tower pixel via
AppEEARS and cache it as a processed series.

EMIT launched July 2022, so there is no scene from the 2021 campaign window
(DATE_START/DATE_END in osbs_common.py). This instead searches same-season
(Aug/Sep) OSBS granules from later years, skips any that are cloud-flagged
(via the separate EMIT_L2A_MASK.001 product), and caches whichever real date
turns out clear -- that date is recorded in the processed series' metadata
and should be shown in the figure legend, since it is a same-season
reference, not part of the 2021 average.

Requires an Earthdata Login (https://urs.earthdata.nasa.gov/, free). Put
EARTHDATA_USERNAME / EARTHDATA_PASSWORD in a local ".env" file next to this
script rather than typing them into a chat or shell history.
"""

import argparse
import re

import numpy as np
import pandas as pd
import requests

from osbs_common import (
    DATA_DIR, DATE_START, EMIT_FILL, EMIT_PRODUCT, NEON_SITE, TOWER_LAT, TOWER_LON,
    WATER_VAPOR_WINDOWS, appeears_login, appeears_point_task, appeears_wait_and_fetch_csv,
    save_series, is_cached,
)


def _emit_candidate_dates(target_start):
    r = requests.get(
        "https://cmr.earthdata.nasa.gov/search/granules.json",
        params={
            "short_name": "EMITL2ARFL",
            "bounding_box": f"{TOWER_LON-0.05},{TOWER_LAT-0.05},{TOWER_LON+0.05},{TOWER_LAT+0.05}",
            "page_size": 200,
        },
        timeout=30,
    )
    r.raise_for_status()
    entries = r.json().get("feed", {}).get("entry", [])
    if not entries:
        return []

    target = pd.Timestamp(target_start)
    dates = sorted({pd.Timestamp(e["time_start"]).tz_localize(None).normalize() for e in entries})

    def day_of_year_distance(d):
        diff = abs(d.dayofyear - target.dayofyear)
        return min(diff, 365 - diff)

    # Same-season (within ~a month of Aug/Sep) so we're not comparing winter
    # foliage against the 2021 summer campaign, but ranked by how close the
    # *year* is within that -- otherwise a clear scene 5 years out could get
    # picked over one 2 years out just because its day-of-year lines up a
    # few days better (previously ranked by day-of-year distance alone).
    same_season = [d for d in dates if day_of_year_distance(d) <= 30]
    return sorted(same_season, key=lambda d: abs((d - target).days))


def _fetch_emit_scene(token, appeears_dir, band_layers, date):
    # EMIT's ~285 bands share one "bands" dimension, so even though each is
    # requested as its own layer, AppEEARS returns them stacked in long
    # format (one row per band per scene) rather than one wide column per
    # band like MODIS/Landsat.
    task_id = appeears_point_task(
        token, f"{NEON_SITE}_emit_rfl_{date.date()}", EMIT_PRODUCT, band_layers,
        date - pd.Timedelta(days=1), date + pd.Timedelta(days=1),
    )
    return appeears_wait_and_fetch_csv(token, task_id, appeears_dir)


def _fetch_emit_cloud_flags(token, appeears_dir, date):
    # A separate, tiny task: bundling this with the 285-band reflectance
    # request into one multi-product task made AppEEARS point processing
    # hang (still "processing" after 15+ min) instead of the ~20s a
    # single-product task takes, so this stays its own task.
    task_id = appeears_point_task(
        token, f"{NEON_SITE}_emit_mask_{date.date()}", "EMIT_L2A_MASK.001",
        ["cloud_flag", "dilated_cloud_flag"],
        date - pd.Timedelta(days=1), date + pd.Timedelta(days=1),
    )
    return appeears_wait_and_fetch_csv(token, task_id, appeears_dir)


def load_emit_spectra():
    token = appeears_login()
    if token is None:
        print("[emit] WARNING: EARTHDATA_USERNAME/PASSWORD not set; skipping EMIT.")
        return None, {}

    candidates = _emit_candidate_dates(DATE_START)
    if not candidates:
        print("[emit] WARNING: no EMIT granule found near the tower at all; skipping.")
        return None, {}
    print(f"[emit] EMIT did not exist in {DATE_START[:4]}; searching same-season "
          f"granules from later years instead (NOT part of the 2021 average).")

    appeears_dir = DATA_DIR / "appeears"
    appeears_dir.mkdir(parents=True, exist_ok=True)

    band_meta = requests.get(
        f"https://appeears.earthdatacloud.nasa.gov/api/product/{EMIT_PRODUCT}", timeout=30,
    ).json()
    band_layers = sorted(
        v["Layer"] for v in band_meta.values()
        if isinstance(v, dict) and re.fullmatch(r"B\d{3}", v.get("Layer", ""))
    )
    if not band_layers:
        print("[emit] WARNING: could not read EMIT band layer list; skipping.")
        return None, {}

    n_tried = 0
    for date in candidates[:10]:
        # AppEEARS point tasks occasionally hang/timeout transiently (seen
        # both on a combined multi-product task and on a plain single-layer
        # one); don't let one bad candidate abort the whole search.
        try:
            # Check the (cheap, ~2-layer) cloud mask before paying for the
            # expensive 285-band reflectance pull on a date we'd throw away.
            mask_df = _fetch_emit_cloud_flags(token, appeears_dir, date)
        except Exception as exc:
            print(f"[emit] {date.date()} cloud-mask fetch failed ({exc}); trying next candidate.")
            continue
        n_tried += 1
        if mask_df.empty:
            continue
        cloudy = (mask_df["cloud_flag"].iloc[0] == 1) or (mask_df["dilated_cloud_flag"].iloc[0] == 1)
        if cloudy:
            print(f"[emit] {date.date()} is cloud-flagged at the tower pixel; trying next candidate.")
            continue

        try:
            emit_df = _fetch_emit_scene(token, appeears_dir, band_layers, date)
        except Exception as exc:
            print(f"[emit] {date.date()} reflectance fetch failed ({exc}); trying next candidate.")
            continue
        if emit_df.empty:
            continue
        emit_df = emit_df.copy()
        # A clear cloud_flag doesn't guarantee the granule's swath actually
        # covers this exact point -- some candidates come back entirely fill
        # (-9999) at the tower pixel even though the granule's bounding box
        # contains it, so treat "mostly fill" the same as "no usable scene".
        frac_fill = (emit_df["reflectance"] == EMIT_FILL).mean()
        if frac_fill > 0.5:
            print(f"[emit] {date.date()} is {frac_fill:.0%} fill at the tower pixel "
                  f"(granule doesn't actually cover it); trying next candidate.")
            continue
        emit_df["reflectance"] = emit_df["reflectance"].replace(EMIT_FILL, np.nan)
        emit_df.loc[(emit_df["reflectance"] < 0) | (emit_df["reflectance"] > 1.2), "reflectance"] = np.nan
        # good_wavelengths==0 marks EMIT's always-bad detector bands (deep
        # water-vapor absorption, sensor overlap); NaN them out here rather
        # than dropping the rows, so the line breaks instead of drawing a
        # straight connector across the gap.
        emit_df.loc[emit_df["good_wavelengths"] == 0, "reflectance"] = np.nan

        grouped = emit_df.groupby("wavelength")["reflectance"].agg(["mean", "std", "count"]).sort_index()
        wl = grouped.index.to_numpy(dtype=float)
        mean = grouped["mean"].to_numpy(copy=True)
        n_scenes = int(grouped["count"].max())
        if n_scenes == 0:
            print(f"[emit] {date.date()} has no usable reflectance at the tower pixel; trying next candidate.")
            continue
        sem = (grouped["std"] / grouped["count"] ** 0.5).fillna(0.0).to_numpy(copy=True)

        in_water_vapor = np.zeros_like(wl, dtype=bool)
        for lo, hi in WATER_VAPOR_WINDOWS:
            in_water_vapor |= (wl >= lo) & (wl <= hi)
        mean[in_water_vapor] = np.nan
        sem[in_water_vapor] = np.nan

        print(f"[emit] clear scene found: {n_scenes} scene(s) at the tower pixel on {date.date()}")
        return {"wavelength": wl, "mean": mean, "sem": sem}, {"date": date.date()}

    print(f"[emit] WARNING: none of the {n_tried} nearest same-season EMIT dates tried "
          f"were usable (cloudy or fetch failures); skipping EMIT rather than plot a bad spectrum.")
    return None, {}


def main(force=False):
    if not force and is_cached("emit"):
        print("[fetch_emit] already cached; pass --force to re-fetch.")
        return
    series, meta = load_emit_spectra()
    save_series("emit", series, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached")
    main(**vars(parser.parse_args()))
