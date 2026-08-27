"""
Shared config, small helpers, and a simple on-disk cache format used by the
fetch_*.py scripts and build_figure.py. See build_figure.py's module
docstring for the overall pipeline and data-source citations.
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


def _load_dotenv(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


HERE = Path(__file__).resolve().parent

# data/ and output/ live inside this project folder by default. (They used
# to default to ~/osbs_local, outside iCloud Drive, because this project
# folder used to live inside iCloud sync and large files here -- the venv,
# then a 580 MB NEON tile -- repeatedly got stalled/evicted by the sync
# daemon, breaking scripts mid-run. The project has since moved out of
# iCloud Drive, so data/ and output/ moved back in with it.) Override with
# OSBS_DATA_ROOT if you'd rather point elsewhere.
DATA_ROOT = Path(os.environ.get("OSBS_DATA_ROOT", str(HERE)))
DATA_DIR = DATA_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUT_DIR = DATA_ROOT / "output"

_load_dotenv(HERE / ".env")

TOWER_LAT, TOWER_LON = 29.6893, -81.9934
TOWER_EASTING, TOWER_NORTHING = 403889, 3284771  # UTM 17N (EPSG:32617)
NEON_SITE = "OSBS"
NEON_YEAR = 2021

DATE_START, DATE_END = "2021-08-21", "2021-09-09"

AOP_BUFFER_M = 50
NDVI_THRESHOLD = 0.8

# Point this at the real 50-needle top-of-canopy dataset for this campaign
# (the one referenced as "Fig. 1") if you have it locally. Expected format:
# one row per needle sample, columns = wavelength (nm) as numeric headers.
# If left as None, fetch_tower_needle.py falls back to the Zenodo per-tree
# needle spectra, which does NOT have a campaign inside the Aug 21-Sep 9
# window (see warning printed at runtime) and is not 50 individual needles.
NEEDLE_OVERRIDE_CSV = None

ZENODO_BASE = "https://zenodo.org/api/records/15694019/files"
ZENODO_FILES = {
    "tower_daily": "daily_reflectance_filtered.csv",
    "needle_xlsx": "DFwithPigmentsAndNeedlesOSBS_n.xlsx",
}

MODIS_PRODUCT = "MOD09GA.061"
# Official MOD09/MODIS band wavelength ranges (nm); center = midpoint.
MODIS_BAND_RANGES = {
    "sur_refl_b03_1": (459.0, 479.0),
    "sur_refl_b04_1": (545.0, 565.0),
    "sur_refl_b01_1": (620.0, 670.0),
    "sur_refl_b02_1": (841.0, 876.0),
    "sur_refl_b05_1": (1230.0, 1250.0),
    "sur_refl_b06_1": (1628.0, 1652.0),
    "sur_refl_b07_1": (2105.0, 2155.0),
}
MODIS_BANDS = {k: (lo + hi) / 2 for k, (lo, hi) in MODIS_BAND_RANGES.items()}
MODIS_FILL = -28672  # raw fill; AppEEARS CSV values are already scale-corrected

LANDSAT_PRODUCT = "HLSL30.020"
# Official Landsat 8/9 OLI band wavelength ranges (nm); center = midpoint.
LANDSAT_BAND_RANGES = {
    "B01": (435.0, 451.0),
    "B02": (452.0, 512.0),
    "B03": (533.0, 590.0),
    "B04": (636.0, 673.0),
    "B05": (851.0, 879.0),
    "B06": (1566.0, 1651.0),
    "B07": (2107.0, 2294.0),
}
LANDSAT_BANDS = {k: (lo + hi) / 2 for k, (lo, hi) in LANDSAT_BAND_RANGES.items()}
LANDSAT_FILL = -9999

EMIT_PRODUCT = "EMIT_L2A_RFL.001"
EMIT_FILL = -9999.0

# True-color RGB windows for the hyperspectral (AVIRIS-NG/EMIT) thumbnail
# composites: reuses Landsat OLI's own red/green/blue band ranges so all
# hyperspectral bands falling in each window get averaged into that channel,
# rather than picking one arbitrary narrow band as a stand-in for "red" etc.
RGB_WINDOWS = {
    "red": LANDSAT_BAND_RANGES["B04"],
    "green": LANDSAT_BAND_RANGES["B03"],
    "blue": LANDSAT_BAND_RANGES["B02"],
}

# Standard hyperspectral bad-band / atmospheric water-vapor windows, shared
# by both airborne (NEON AOP) and EMIT reflectance, where SNR collapses
# regardless of any per-pixel valid-range check.
WATER_VAPOR_WINDOWS = [(1340, 1445), (1790, 1955), (2400, 2600)]

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def download(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def aviris_tile_dates(refl_group, pixel_mask=None):
    """Real acquisition date(s) contributing to a NEON AOP (AVIRIS-NG)
    reflectance tile, or just the subset of it selected by `pixel_mask`.
    Each 1 km tile is mosaicked from several flight lines that can span
    multiple days (this OSBS 2021 tile mixes Aug 31 - Sep 27 site-wide), so
    the true date has to come from the per-pixel Data_Selection_Index into
    the tile's flight-line file list, not guessed from the campaign season.
    Returns a sorted list of "YYYY-MM-DD" strings (usually just one)."""
    dsi = refl_group["Metadata"]["Ancillary_Imagery"]["Data_Selection_Index"]
    files = [s.strip() for s in dsi.attrs["Data_Files"].split(",")]
    idx = dsi[()]
    if pixel_mask is not None:
        idx = idx[pixel_mask]
    used = sorted({int(i) for i in np.unique(idx) if 0 <= int(i) < len(files)})
    dates = set()
    for i in used:
        m = re.search(r"_(\d{8})_\d{6}_", files[i])
        if m:
            d = m.group(1)
            dates.add(f"{d[:4]}-{d[4:6]}-{d[6:]}")
    return sorted(dates)


def format_date_list(dates, fallback="?"):
    if not dates:
        return fallback
    if len(dates) == 1:
        return dates[0]
    return f"{dates[0]} to {dates[-1]}"


def parse_date_range(date_str):
    """Inverse of format_date_list: "YYYY-MM-DD" -> (start, end) with
    start==end, "YYYY-MM-DD to YYYY-MM-DD" -> (start, end). Returns
    (None, None) for anything else (missing/non-date metadata)."""
    if not date_str or date_str == "?":
        return None, None
    if " to " in date_str:
        start, end = date_str.split(" to ")
        return start, end
    return date_str, date_str


def numeric_wavelength_cols(df):
    cols = []
    for c in df.columns:
        try:
            cols.append((float(c), c))
        except (TypeError, ValueError):
            continue
    cols.sort()
    return [c for _, c in cols], np.array([w for w, _ in cols])


# --------------------------------------------------------------------------
# Processed-series cache: each fetch_*.py writes one CSV per series to
# PROCESSED_DIR so build_figure.py (and re-runs of the fetch scripts) never
# need to touch the network, NEON AOP tiles, or AppEEARS again.
# --------------------------------------------------------------------------


def save_series(name, series, meta=None):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.csv"
    with open(path, "w") as f:
        for k, v in (meta or {}).items():
            f.write(f"# {k}={v}\n")
        if series is None:
            f.write("# available=false\n")
            f.write("wavelength,mean,sem,xerr\n")
            return
        f.write("# available=true\n")
        f.write("wavelength,mean,sem,xerr\n")
        xerr = series.get("xerr", np.zeros_like(series["wavelength"]))
        for w, m, s, x in zip(series["wavelength"], series["mean"], series["sem"], xerr):
            f.write(f"{w},{m},{s},{x}\n")


def load_series(name):
    """Returns (series_dict_or_None, meta_dict). meta_dict is {} if the
    series was never fetched at all (as opposed to fetched-but-unavailable,
    which has meta['available'] == 'false')."""
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        return None, {}
    meta = {}
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            break
        key, _, value = line[1:].strip().partition("=")
        meta[key.strip()] = value.strip()
    if meta.get("available") == "false":
        return None, meta
    df = pd.read_csv(path, comment="#")
    xerr = df["xerr"].to_numpy() if "xerr" in df.columns else np.zeros(len(df))
    return {"wavelength": df["wavelength"].to_numpy(),
            "mean": df["mean"].to_numpy(),
            "sem": df["sem"].to_numpy(),
            "xerr": xerr}, meta


def is_cached(name):
    return (PROCESSED_DIR / f"{name}.csv").exists()


# --------------------------------------------------------------------------
# Image-chip cache, parallel to save_series/load_series but for the RGB
# thumbnail row (fetch_image_chips.py / build_figure.py).
# --------------------------------------------------------------------------


def save_chip(name, rgb, meta=None):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"chip_{name}.npz"
    if rgb is None:
        np.savez(path, available=False, **(meta or {}))
    else:
        np.savez(path, available=True, rgb=rgb, **(meta or {}))


def load_chip(name):
    path = PROCESSED_DIR / f"chip_{name}.npz"
    if not path.exists():
        return None, {}
    with np.load(path, allow_pickle=True) as d:
        meta = {k: d[k].item() if d[k].ndim == 0 else d[k] for k in d.files if k not in ("available", "rgb")}
        if not bool(d["available"]):
            return None, meta
        return d["rgb"], meta


def is_chip_cached(name):
    return (PROCESSED_DIR / f"chip_{name}.npz").exists()


# --------------------------------------------------------------------------
# AppEEARS REST API helpers, shared by fetch_modis_landsat.py and
# fetch_emit.py.
# --------------------------------------------------------------------------


def appeears_login():
    user = os.environ.get("EARTHDATA_USERNAME")
    pwd = os.environ.get("EARTHDATA_PASSWORD")
    if not user or not pwd:
        return None
    r = requests.post(
        "https://appeears.earthdatacloud.nasa.gov/api/login",
        auth=(user, pwd), timeout=30,
    )
    r.raise_for_status()
    return r.json()["token"]


def appeears_point_task_multi(token, task_name, product_layers, start, end):
    """product_layers: list of (product, layer) tuples, possibly spanning
    more than one product in a single task."""
    body = {
        "task_type": "point",
        "task_name": task_name,
        "params": {
            "dates": [{
                "startDate": pd.Timestamp(start).strftime("%m-%d-%Y"),
                "endDate": pd.Timestamp(end).strftime("%m-%d-%Y"),
            }],
            "layers": [{"product": product, "layer": layer} for product, layer in product_layers],
            "coordinates": [{
                "latitude": TOWER_LAT, "longitude": TOWER_LON, "id": NEON_SITE,
            }],
        },
    }
    r = requests.post(
        "https://appeears.earthdatacloud.nasa.gov/api/task",
        json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30,
    )
    r.raise_for_status()
    return r.json()["task_id"]


def appeears_point_task(token, task_name, product, layers, start, end):
    return appeears_point_task_multi(token, task_name, [(product, l) for l in layers], start, end)


def appeears_wait_and_fetch_csv(token, task_id, dest_dir, timeout_s=900):
    headers = {"Authorization": f"Bearer {token}"}
    start = time.time()
    while time.time() - start < timeout_s:
        r = requests.get(
            f"https://appeears.earthdatacloud.nasa.gov/api/status/{task_id}",
            headers=headers, timeout=30,
        )
        r.raise_for_status()
        status = r.json().get("status")
        if status == "done":
            break
        time.sleep(15)
    else:
        raise TimeoutError(f"AppEEARS task {task_id} did not finish in {timeout_s}s")

    r = requests.get(
        f"https://appeears.earthdatacloud.nasa.gov/api/bundle/{task_id}",
        headers=headers, timeout=30,
    )
    r.raise_for_status()
    files = r.json()["files"]
    csv_file = next(f for f in files if f["file_name"].endswith("-results.csv"))

    r = requests.get(
        f"https://appeears.earthdatacloud.nasa.gov/api/bundle/{task_id}/{csv_file['file_id']}",
        headers=headers, timeout=120,
    )
    r.raise_for_status()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / csv_file["file_name"]
    dest.write_bytes(r.content)
    return pd.read_csv(dest)


def bbox_polygon_geojson(lat, lon, half_width_m):
    """Small square GeoJSON polygon (geographic/EPSG:4326, as AppEEARS area
    tasks require) centered on (lat, lon)."""
    dlat = half_width_m / 111_320
    dlon = half_width_m / (111_320 * np.cos(np.radians(lat)))
    ring = [
        [lon - dlon, lat - dlat], [lon + dlon, lat - dlat],
        [lon + dlon, lat + dlat], [lon - dlon, lat + dlat],
        [lon - dlon, lat - dlat],
    ]
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {}}],
    }


def appeears_area_task(token, task_name, product_layers, start, end, geo,
                        output_format="geotiff", orthorectify=False):
    output = {"format": {"type": output_format}, "projection": "geographic"}
    if orthorectify:
        # Required by AppEEARS for EMIT area samples specifically, and
        # implies netcdf4 output -- EMIT area samples don't support geotiff.
        output["additionalOptions"] = {"orthorectify": True}
    body = {
        "task_type": "area",
        "task_name": task_name,
        "params": {
            "dates": [{
                "startDate": pd.Timestamp(start).strftime("%m-%d-%Y"),
                "endDate": pd.Timestamp(end).strftime("%m-%d-%Y"),
            }],
            "layers": [{"product": product, "layer": layer} for product, layer in product_layers],
            "output": output,
            "geo": geo,
        },
    }
    r = requests.post(
        "https://appeears.earthdatacloud.nasa.gov/api/task",
        json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30,
    )
    r.raise_for_status()
    return r.json()["task_id"]


def appeears_wait_and_fetch_files(token, task_id, dest_dir, extensions=(".tif", ".nc"), timeout_s=900):
    """Returns {file_name: local_path} for every downloaded file matching
    one of `extensions` (basename only, ignoring the bundle's subdirectory)."""
    headers = {"Authorization": f"Bearer {token}"}
    start = time.time()
    while time.time() - start < timeout_s:
        r = requests.get(
            f"https://appeears.earthdatacloud.nasa.gov/api/status/{task_id}",
            headers=headers, timeout=30,
        )
        r.raise_for_status()
        status = r.json().get("status")
        if status == "done":
            break
        time.sleep(15)
    else:
        raise TimeoutError(f"AppEEARS task {task_id} did not finish in {timeout_s}s")

    r = requests.get(
        f"https://appeears.earthdatacloud.nasa.gov/api/bundle/{task_id}",
        headers=headers, timeout=30,
    )
    r.raise_for_status()
    files = [f for f in r.json()["files"] if f["file_name"].endswith(extensions)]

    dest_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in files:
        r = requests.get(
            f"https://appeears.earthdatacloud.nasa.gov/api/bundle/{task_id}/{f['file_id']}",
            headers=headers, timeout=120,
        )
        r.raise_for_status()
        # AppEEARS area bundles nest files under a per-date subdirectory
        # (e.g. "MOD09GA.061_2021233_to_2021233/..."), unlike point bundles.
        dest = dest_dir / f["file_name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        out[f["file_name"]] = dest
    return out
