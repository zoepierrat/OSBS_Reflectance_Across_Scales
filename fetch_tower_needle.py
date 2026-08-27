#!/usr/bin/env python3
"""
Fetch needle and tower (PhotoSpec) reflectance spectra from the Magney (2025)
Zenodo record and cache them as processed series. Cheap/no-auth: this is
mostly instant once the Zenodo files are downloaded once.

Source: Magney, T. (2025). Data for: Tracking subtle seasonal shifts in
pigment composition with hyperspectral reflectance in a temperate evergreen
forest (Version 1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.15694019
"""

import argparse

import numpy as np
import pandas as pd

from osbs_common import (
    DATA_DIR, DATE_START, DATE_END, NEEDLE_OVERRIDE_CSV, ZENODO_BASE, ZENODO_FILES,
    download, numeric_wavelength_cols, parse_date_range, save_series, load_series, is_cached,
)

# One tower reading per remote-sensing overpass, matched to that sensor's
# own actual date/date-range (from its already-cached series metadata) --
# so each has a same-day ground reference to compare against, rather than
# only the single needle-campaign-matched "tower" series.
OVERPASS_SENSORS = ["aviris", "landsat", "modis", "emit"]

# The Zenodo "daily_reflectance_filtered" tower CSV pins many NIR channels
# to exactly 0.4 -- e.g. 08/21/21 has 374 of 1250 channels bit-for-bit equal
# to 0.4, starting well before the real NIR plateau (Needle/AVIRIS/EMIT keep
# rising to ~0.5-0.6 at these wavelengths). That's a QA/QC clip in the
# source file, not a real reading -- no spectrometer produces hundreds of
# identical floating-point values by chance -- so treat it as missing data
# rather than plot a false flat line.
TOWER_CAP_VALUE = 0.4


def _mask_tower_cap(vals):
    vals = vals.copy()
    vals[vals == TOWER_CAP_VALUE] = np.nan
    return vals


def load_tower_photospec(date_start=None, date_end=None, nearest_fallback_days=14):
    """date_start/date_end default to the campaign window (DATE_START/
    DATE_END), but the caller passes another series' actual date/date-range
    instead when matching it to a same-day tower reading -- otherwise tower
    would silently represent an unrelated date.

    For a single-day request (date_start == date_end) that misses tower's
    real coverage (it has gaps, e.g. none between 2021-08-26 and 2021-09-08),
    falls back to the nearest tower date within `nearest_fallback_days`
    rather than reporting no match at all -- but caps that at 2 weeks so it
    can't quietly substitute a tower reading from a wildly different date
    (e.g. there's no sane "nearest" tower day for EMIT's 2026 reference,
    over 4 years from any tower coverage)."""
    date_start = date_start or DATE_START
    date_end = date_end or DATE_END
    path = download(
        f"{ZENODO_BASE}/{ZENODO_FILES['tower_daily']}/content",
        DATA_DIR / ZENODO_FILES["tower_daily"],
    )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["Time"], format="%m/%d/%y")
    sub = df[(df["date"] >= date_start) & (df["date"] <= date_end)]
    if sub.empty and date_start == date_end and nearest_fallback_days:
        target = pd.Timestamp(date_start)
        diffs = (df["date"] - target).abs()
        nearest_idx = diffs.idxmin()
        if diffs.loc[nearest_idx] <= pd.Timedelta(days=nearest_fallback_days):
            sub = df.loc[[nearest_idx]]
            print(f"[tower] no PhotoSpec on {date_start}; using nearest available date "
                  f"{sub['date'].iloc[0].date()} ({diffs.loc[nearest_idx].days} days off) instead.")
    if sub.empty:
        print(f"[tower] WARNING: no PhotoSpec dates fall inside {date_start}..{date_end}; skipping.")
        return None, {}

    wl_cols, wl = numeric_wavelength_cols(df)
    vals = _mask_tower_cap(sub[wl_cols].to_numpy(dtype=float))
    with np.errstate(invalid="ignore"):  # a channel capped on every day requested is now all-NaN
        mean = np.nanmean(vals, axis=0)
        # ddof=1 needs >=2 samples; a single-day request (e.g. matching one
        # AVIRIS flight date) has no within-group spread to estimate.
        sem = (np.nanstd(vals, axis=0, ddof=1) / np.sqrt(vals.shape[0])
               if vals.shape[0] > 1 else np.zeros_like(mean))
    start, end = sub["date"].min().date(), sub["date"].max().date()
    date_range = str(start) if start == end else f"{start} to {end}"
    print(f"[tower] PhotoSpec: {vals.shape[0]} daily spectra ({date_range})")
    return {"wavelength": wl, "mean": mean, "sem": sem}, {"date": date_range}


def load_tower_window_envelope(date_start, date_end):
    """Full day-to-day min-max spread of Tower (PhotoSpec) readings across
    the whole observation window -- not just the handful of days matched to
    other series above -- packed into the same {wavelength, mean, sem} shape
    so build_figure.py can shade it with a plain fill_between(mean-sem,
    mean+sem) like everything else, with `mean` actually the midpoint and
    `sem` the half-range rather than an average and a standard error.

    `date_start`/`date_end` should span the *actual* dates used elsewhere in
    the figure, not just the nominal DATE_START/DATE_END campaign window --
    the caller extends this out to cover needle's real (fallback) collection
    dates too, since those otherwise fall outside DATE_START/DATE_END and
    the plotted needle spectrum wouldn't have a matching tower spread."""
    path = download(
        f"{ZENODO_BASE}/{ZENODO_FILES['tower_daily']}/content",
        DATA_DIR / ZENODO_FILES["tower_daily"],
    )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["Time"], format="%m/%d/%y")
    sub = df[(df["date"] >= date_start) & (df["date"] <= date_end)]
    if sub.empty:
        print(f"[tower] WARNING: no PhotoSpec dates fall inside {date_start}..{date_end}; "
              "skipping window envelope.")
        return None, {}

    wl_cols, wl = numeric_wavelength_cols(df)
    vals = _mask_tower_cap(sub[wl_cols].to_numpy(dtype=float))
    with np.errstate(invalid="ignore"):  # a channel capped on every day in range is now all-NaN
        lo, hi = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
    date_range = f"{sub['date'].min().date()} to {sub['date'].max().date()}"
    print(f"[tower] window envelope: {vals.shape[0]} daily spectra, {date_range}")
    return {"wavelength": wl, "mean": (lo + hi) / 2, "sem": (hi - lo) / 2}, {"date": date_range}


def load_needle_spectra():
    if NEEDLE_OVERRIDE_CSV is not None:
        df = pd.read_csv(NEEDLE_OVERRIDE_CSV)
        wl_cols, wl = numeric_wavelength_cols(df)
        vals = df[wl_cols].to_numpy(dtype=float)
        if np.nanmax(vals) > 1.5:  # handle percent-scale reflectance files too
            vals = vals / 100.0
        mean = np.nanmean(vals, axis=0)
        sem = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(vals.shape[0])
        print(f"[needle] using override file: {NEEDLE_OVERRIDE_CSV} (n={vals.shape[0]})")
        return {"wavelength": wl, "mean": mean, "sem": sem}, {"date": "custom"}, (None, None)

    path = download(
        f"{ZENODO_BASE}/{ZENODO_FILES['needle_xlsx']}/content",
        DATA_DIR / ZENODO_FILES["needle_xlsx"],
    )
    df = pd.read_excel(path)
    df["Sample_Date"] = pd.to_datetime(df["Sample_Date"])
    df = df[df["leafAge"] == "current"]

    sub = df[(df["Sample_Date"] >= DATE_START) & (df["Sample_Date"] <= DATE_END)]
    if sub.empty:
        campaigns = sorted(df["Sample_Date"].dt.to_period("M").unique())
        window_mid = pd.Timestamp(DATE_START) + (pd.Timestamp(DATE_END) - pd.Timestamp(DATE_START)) / 2
        nearest = min(df["Sample_Date"].unique(), key=lambda d: abs(pd.Timestamp(d) - window_mid))
        nearest_month = pd.Timestamp(nearest).to_period("M")
        sub = df[df["Sample_Date"].dt.to_period("M") == nearest_month]
        print(f"[needle] WARNING: the public Zenodo needle dataset has no sampling "
              f"campaign inside {DATE_START}..{DATE_END} (available campaigns: "
              f"{[str(c) for c in campaigns]}). Falling back to the nearest "
              f"campaign, {nearest_month} ({sub['Sample_Date'].min().date()} to "
              f"{sub['Sample_Date'].max().date()}). Set NEEDLE_OVERRIDE_CSV in "
              f"osbs_common.py to your own Fig. 1 dataset for the true in-window "
              f"50-needle samples.")

    wl_cols, wl = numeric_wavelength_cols(df)
    vals = sub[wl_cols].to_numpy(dtype=float)
    if np.nanmax(vals) > 1.5:  # this file stores reflectance as percent, not fraction
        vals = vals / 100.0
    mean = np.nanmean(vals, axis=0)
    sem = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(vals.shape[0])
    needle_start, needle_end = sub["Sample_Date"].min(), sub["Sample_Date"].max()
    date_range = f"{needle_start.date()} to {needle_end.date()}"
    print(f"[needle] Zenodo per-tree spectra: n={vals.shape[0]} trees "
          f"(NOT 50 individual needles -- this dataset stores per-tree means)")
    return {"wavelength": wl, "mean": mean, "sem": sem}, {"date": date_range}, (needle_start, needle_end)


def main(force=False):
    if force or not (is_cached("tower_needle") and is_cached("needle")):
        needle, needle_meta, (needle_start, needle_end) = load_needle_spectra()
        save_series("needle", needle, needle_meta)
        # Match tower to needle's actual sampling dates (rather than the
        # nominal campaign window) so the two "top of canopy" series -- one
        # from PhotoSpec tower readings, one from destructive needle samples
        # -- describe the same days instead of two unrelated ones.
        tower, tower_meta = load_tower_photospec(needle_start, needle_end)
        save_series("tower_needle", tower, tower_meta)
    else:
        print("[fetch_tower_needle] tower_needle/needle already cached; pass --force to re-fetch.")
        _, needle_meta = load_series("needle")
        needle_start, needle_end = parse_date_range(needle_meta.get("date"))

    if force or not is_cached("tower_window_envelope"):
        # Extend the nominal campaign window (DATE_START/DATE_END) to also
        # cover needle's actual (fallback) collection dates -- those fall
        # outside that window (it has no in-window sampling campaign; see
        # load_needle_spectra), so the needle spectrum plotted alongside
        # this envelope would otherwise have no matching tower spread at all.
        window_start = min(pd.Timestamp(DATE_START), pd.Timestamp(needle_start))
        window_end = max(pd.Timestamp(DATE_END), pd.Timestamp(needle_end))
        envelope, envelope_meta = load_tower_window_envelope(window_start, window_end)
        save_series("tower_window_envelope", envelope, envelope_meta)

    for sensor in OVERPASS_SENSORS:
        series_name = f"tower_{sensor}"
        if not force and is_cached(series_name):
            continue
        _, sensor_meta = load_series(sensor)
        start, end = parse_date_range(sensor_meta.get("date"))
        if start is None:
            print(f"[{series_name}] WARNING: no {sensor} date available "
                  f"(run fetch_{sensor}.py first, or fetch_modis_landsat.py for modis/landsat); skipping.")
            save_series(series_name, None)
        else:
            tower_sensor, tower_sensor_meta = load_tower_photospec(start, end)
            save_series(series_name, tower_sensor, tower_sensor_meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached")
    main(**vars(parser.parse_args()))
