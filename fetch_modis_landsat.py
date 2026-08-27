#!/usr/bin/env python3
"""
Fetch MODIS (MOD09GA.061) and Landsat (HLSL30.020) point reflectance at the
OSBS tower pixel via the NASA AppEEARS REST API, cloud-filter, and cache the
mean+SE (across clear scenes in the campaign window) as processed series.

Landsat has no clear scene in the 2021 campaign window (both available dates
are cloud-flagged at this pixel), so this falls back the same way
fetch_emit.py does: search HLSL30 granules at the tower point across all
years, ranked by day-of-year closeness to DATE_START, and use the nearest
one that's actually clear. That date is recorded in the cached series'
metadata and should be shown in the figure legend -- it is a same-season
reference, not part of the 2021 average.

Requires an Earthdata Login (https://urs.earthdata.nasa.gov/, free). Put
EARTHDATA_USERNAME / EARTHDATA_PASSWORD in a local ".env" file next to this
script rather than typing them into a chat or shell history.
"""

import argparse

import numpy as np
import pandas as pd
import requests

from osbs_common import (
    DATA_DIR, DATE_START, DATE_END, LANDSAT_BAND_RANGES, LANDSAT_BANDS, LANDSAT_FILL,
    LANDSAT_PRODUCT, MODIS_BAND_RANGES, MODIS_BANDS, MODIS_FILL, MODIS_PRODUCT, NEON_SITE,
    TOWER_LAT, TOWER_LON,
    appeears_login, appeears_point_task, appeears_wait_and_fetch_csv,
    format_date_list, save_series, is_cached,
)


def _landsat_out_from_df(landsat_df):
    """Returns (landsat_out series dict or None, sorted list of the clear
    dates actually used)."""
    # AppEEARS already returns HLS reflectance pre-scaled to 0-1 (despite the
    # product's advertised int16/0.0001 scale factor), so no manual rescale here.
    landsat_clear = (
        (landsat_df["HLSL30_020_Fmask_Cloud_Description"] == "No")
        & (landsat_df["HLSL30_020_Fmask_Cloud_shadow_Description"] == "No")
    )
    dates_used = sorted(landsat_df.loc[landsat_clear, "Date"].unique())
    cols = [c for c in landsat_df.columns if any(f"_{b}" == c[-len(f'_{b}'):] for b in LANDSAT_BANDS)]
    if not cols:
        return None, []
    vals = {}
    for band, wl in LANDSAT_BANDS.items():
        col = next((c for c in cols if c.endswith(f"_{band}")), None)
        if col is None:
            continue
        v = landsat_df[col].where(landsat_clear).replace(LANDSAT_FILL, np.nan)
        v = v[(v >= 0) & (v <= 1)]
        if len(v):
            lo, hi = LANDSAT_BAND_RANGES[band]
            vals[wl] = (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v), (hi - lo) / 2)
    if not vals:
        return None, []
    wl_arr = np.array(sorted(vals))
    print(f"[landsat] {min(v[2] for v in vals.values())}-"
          f"{max(v[2] for v in vals.values())} clear scenes/band")
    return {
        "wavelength": wl_arr,
        "mean": np.array([vals[w][0] for w in wl_arr]),
        "sem": np.array([vals[w][1] / max(vals[w][2], 1) ** 0.5 for w in wl_arr]),
        "xerr": np.array([vals[w][3] for w in wl_arr]),
    }, dates_used


def _landsat_candidate_dates(target_start):
    # page_size must cover the *entire* granule catalog at this point, not
    # just some number: CMR returns entries oldest-first with no way to
    # pre-filter by "close to this day-of-year" server-side, so a page_size
    # smaller than the true catalog silently drops every newer granule --
    # this previously capped at 250 while HLSL30 alone has 1500+ granules
    # here, so no candidate after ~2016 ever entered the search at all.
    r = requests.get(
        "https://cmr.earthdata.nasa.gov/search/granules.json",
        params={
            "short_name": "HLSL30",
            "bounding_box": f"{TOWER_LON-0.01},{TOWER_LAT-0.01},{TOWER_LON+0.01},{TOWER_LAT+0.01}",
            "page_size": 2000,
        },
        timeout=30,
    )
    r.raise_for_status()
    entries = r.json().get("feed", {}).get("entry", [])
    target = pd.Timestamp(target_start)
    dates = sorted({pd.Timestamp(e["time_start"]).tz_localize(None).normalize() for e in entries})

    # Rank purely by elapsed calendar time from the campaign date -- this
    # alone already prefers same-year (hence same-season) granules over
    # cross-year ones, since HLS revisits every ~8-16 days, without an
    # explicit day-of-year cutoff. An earlier version of this function
    # pre-filtered to day-of-year within 30 days of the campaign "to stay in
    # season," which backfired: it discarded genuinely closer same-year
    # candidates (e.g. Sep-Nov 2021, 35-90 days out) in favor of jumping
    # straight to the next same-season year (2022, 338 days out). Longleaf
    # pine is evergreen, so a few months' seasonal drift within the same
    # year is a much smaller concern than a multi-year gap.
    return sorted(dates, key=lambda d: abs((d - target).days))


def _fallback_landsat(token, appeears_dir):
    candidates = _landsat_candidate_dates(DATE_START)
    if not candidates:
        print("[landsat] WARNING: no HLSL30 granule found near the tower at all; skipping.")
        return None, {}
    print("[landsat] no clear scene in the 2021 window; searching the closest-in-time "
          "granules from other dates instead (NOT part of the 2021 average).")

    n_try = 25  # generous: HLS's ~8-16 day revisit means this reaches ~a year out
    for date in candidates[:n_try]:
        try:
            task_id = appeears_point_task(
                token, f"{NEON_SITE}_landsat_fallback_{date.date()}", LANDSAT_PRODUCT,
                list(LANDSAT_BANDS.keys()), date - pd.Timedelta(days=1), date + pd.Timedelta(days=1),
            )
            df = appeears_wait_and_fetch_csv(token, task_id, appeears_dir)
        except Exception as exc:
            print(f"[landsat] {date.date()} fetch failed ({exc}); trying next candidate.")
            continue
        out, _ = _landsat_out_from_df(df)
        if out is None:
            print(f"[landsat] {date.date()} is cloud-flagged at the tower pixel; trying next candidate.")
            continue
        days_off = abs((date - pd.Timestamp(DATE_START)).days)
        print(f"[landsat] clear scene found: {date.date()} ({days_off} days from {DATE_START})")
        return out, {"date": str(date.date())}

    print(f"[landsat] WARNING: none of the {min(len(candidates), n_try)} closest-in-time "
          f"Landsat dates tried are cloud-free at this pixel; skipping.")
    return None, {}


def _mod09_clear_sky_score(state):
    """Lower is clearer. state_1km_1's bits 0-2 (cloud state + shadow) are
    the only thing the rest of this file checks, but every day that passes
    that check reads as equally "clear" even though the QA word carries much
    finer information: the internal cloud algorithm's own flag (bit 10, set
    when its independent test suspects cloud despite the main state bits
    reading clear), a cirrus estimate (bits 8-9), and whether the aerosol
    value is an actual retrieval or a climatology fallback (bits 6-7, 00)
    used when the retrieval failed -- itself a sign of a harder-to-see-
    through atmosphere. Ranks candidate clear days by all three so a single
    best day can be picked instead of averaging every technically-clear one."""
    internal_cloud = (state >> 10) & 0b1
    cirrus = (state >> 8) & 0b11
    aerosol = (state >> 6) & 0b11
    aerosol_penalty = 0 if aerosol == 1 else (2 if aerosol == 0 else 1)
    return (internal_cloud, cirrus, aerosol_penalty)


def load_modis_landsat_points():
    token = appeears_login()
    if token is None:
        print("[modis/landsat] WARNING: EARTHDATA_USERNAME/PASSWORD not set; "
              "skipping MODIS and Landsat points.")
        return None, {}, None, {}

    appeears_dir = DATA_DIR / "appeears"
    appeears_dir.mkdir(parents=True, exist_ok=True)

    modis_id = appeears_point_task(
        token, f"{NEON_SITE}_modis_{DATE_START}", MODIS_PRODUCT,
        list(MODIS_BANDS.keys()) + ["state_1km_1"], DATE_START, DATE_END,
    )
    landsat_id = appeears_point_task(
        token, f"{NEON_SITE}_landsat_{DATE_START}", LANDSAT_PRODUCT,
        list(LANDSAT_BANDS.keys()), DATE_START, DATE_END,
    )

    modis_df = appeears_wait_and_fetch_csv(token, modis_id, appeears_dir)
    landsat_df = appeears_wait_and_fetch_csv(token, landsat_id, appeears_dir)

    modis_out, modis_meta = None, {}
    # state_1km_1 bits 0-1 = cloud state (00 clear), bit 2 = cloud shadow;
    # MOD09GA's per-band QC flag only covers radiometric quality, not clouds,
    # so a bright, cloud-contaminated day still reads as "highest quality".
    state = pd.to_numeric(modis_df["MOD09GA_061_state_1km_1"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    clear_mask = ((state & 0b11) == 0) & (((state >> 2) & 0b1) == 0)
    cols = [c for c in modis_df.columns if any(b in c for b in MODIS_BANDS)]
    if cols and clear_mask.any():
        # Single best day, not an average across every clear day in the
        # window: MODIS revisits daily, so unlike Landsat/EMIT there's
        # always a real same-week choice, and picking one real scene (like
        # every other series here) beats blending several days' worth of
        # sun-angle/BRDF differences into one number.
        best_idx = min(np.flatnonzero(clear_mask), key=lambda i: _mod09_clear_sky_score(state[i]))
        best_date = modis_df["Date"].iloc[best_idx]
        vals = {}
        for band, wl in MODIS_BANDS.items():
            col = next((c for c in cols if band in c), None)
            if col is None:
                continue
            v = modis_df[col].iloc[best_idx]
            if v == MODIS_FILL or not (0 <= v <= 1):
                continue
            lo, hi = MODIS_BAND_RANGES[band]
            vals[wl] = (v, (hi - lo) / 2)
        if vals:
            wl_arr = np.array(sorted(vals))
            modis_out = {
                "wavelength": wl_arr,
                "mean": np.array([vals[w][0] for w in wl_arr]),
                "sem": np.zeros(len(wl_arr)),  # single scene: no within-day spread to estimate
                "xerr": np.array([vals[w][1] for w in wl_arr]),
            }
            modis_meta = {"date": str(best_date)}
            n_clear = int(clear_mask.sum())
            print(f"[modis] picked clearest of {n_clear} clear day(s) in window: {best_date} "
                  f"(score={_mod09_clear_sky_score(state[best_idx])}, lower=clearer)")

    landsat_out, landsat_dates = _landsat_out_from_df(landsat_df)
    landsat_meta = {"date": format_date_list(landsat_dates)} if landsat_out is not None else {}
    if landsat_out is None:
        print("[landsat] no cloud-free Landsat scene at the tower pixel inside the 2021 window.")
        landsat_out, landsat_meta = _fallback_landsat(token, appeears_dir)

    return modis_out, modis_meta, landsat_out, landsat_meta


def main(force=False):
    if not force and is_cached("modis") and is_cached("landsat"):
        print("[fetch_modis_landsat] already cached; pass --force to re-fetch.")
        return
    modis, modis_meta, landsat, landsat_meta = load_modis_landsat_points()
    save_series("modis", modis, modis_meta)
    save_series("landsat", landsat, landsat_meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached")
    main(**vars(parser.parse_args()))
