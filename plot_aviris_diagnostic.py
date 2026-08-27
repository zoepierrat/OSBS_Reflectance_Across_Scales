#!/usr/bin/env python3
"""
Diagnostic figure for the NEON AOP (AVIRIS-NG) panel: RGB true-color, NDVI,
and the NDVI>threshold + 50 m buffer mask actually used by fetch_aviris.py
to build the airborne spectrum. Reads the reflectance tile(s) already
cached under data/aop by fetch_aviris.py -- no network access.

Use this to sanity-check what pixels are (and aren't) going into that
spectrum, e.g. if it looks different from an independently-made plot.
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from osbs_common import (
    AOP_BUFFER_M, DATA_DIR, NDVI_THRESHOLD, OUT_DIR,
    TOWER_EASTING, TOWER_NORTHING,
)

CROP_HALF_WIDTH_M = 150  # show this much context around the tower/buffer


def main():
    h5_files = sorted((DATA_DIR / "aop").rglob("*reflectance.h5"))
    if not h5_files:
        print("[diagnostic] no cached reflectance tile found; run fetch_aviris.py first.")
        return

    h5_path = h5_files[0]
    if len(h5_files) > 1:
        print(f"[diagnostic] {len(h5_files)} tiles found, using {h5_path.name} "
              f"(the one covering the tower).")

    with h5py.File(h5_path, "r") as f:
        site_key = list(f.keys())[0]
        refl_group = f[site_key]["Reflectance"]
        data = refl_group["Reflectance_Data"]
        no_data = data.attrs["Data_Ignore_Value"]
        scale = data.attrs["Scale_Factor"]
        wl = refl_group["Metadata"]["Spectral_Data"]["Wavelength"][()]

        map_info = refl_group["Metadata"]["Coordinate_System"]["Map_Info"][()]
        parts = map_info.decode("utf-8").split(",")
        px_size_x, px_size_y = float(parts[5]), float(parts[6])
        x0, y0 = float(parts[3]), float(parts[4])  # UL corner easting/northing

        nrows, ncols, _ = data.shape
        easting = x0 + (np.arange(ncols) + 0.5) * px_size_x
        northing = y0 - (np.arange(nrows) + 0.5) * px_size_y

        # Crop to a window around the tower before pulling bands out of the
        # (1000x1000x426) HDF5 dataset -- much cheaper than reading the full
        # cube, and this is all we need for a legible diagnostic plot.
        col_mask = np.abs(easting - TOWER_EASTING) <= CROP_HALF_WIDTH_M
        row_mask = np.abs(northing - TOWER_NORTHING) <= CROP_HALF_WIDTH_M
        r0, r1 = np.where(row_mask)[0][[0, -1]]
        c0, c1 = np.where(col_mask)[0][[0, -1]]

        red_idx = int(np.argmin(np.abs(wl - 660)))
        green_idx = int(np.argmin(np.abs(wl - 550)))
        blue_idx = int(np.argmin(np.abs(wl - 480)))
        nir_idx = int(np.argmin(np.abs(wl - 860)))

        crop = data[r0:r1 + 1, c0:c1 + 1, :][..., [blue_idx, green_idx, red_idx, nir_idx]].astype(float)
        crop_easting = easting[c0:c1 + 1]
        crop_northing = northing[r0:r1 + 1]

    blue, green, red, nir = (crop[..., i] for i in range(4))
    valid = (red != no_data) & (nir != no_data) & (green != no_data) & (blue != no_data)

    rgb = np.stack([red, green, blue], axis=-1) / scale
    rgb = np.clip(rgb, 0, None)
    lo, hi = np.nanpercentile(rgb[valid], [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    rgb[~valid] = 0

    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi[~valid] = np.nan

    ee, nn = np.meshgrid(crop_easting, crop_northing)
    dist = np.sqrt((ee - TOWER_EASTING) ** 2 + (nn - TOWER_NORTHING) ** 2)
    in_buffer = dist <= AOP_BUFFER_M
    veg_mask = in_buffer & valid & (ndvi > NDVI_THRESHOLD)

    extent = [crop_easting.min(), crop_easting.max(), crop_northing.min(), crop_northing.max()]
    tower_px = (TOWER_EASTING - x0) / px_size_x - c0
    tower_py = (y0 - TOWER_NORTHING) / px_size_y - r0

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

    axes[0].imshow(rgb, extent=extent, origin="upper")
    axes[0].set_title("RGB (2-98% stretch)")

    im1 = axes[1].imshow(ndvi, extent=extent, origin="upper", cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    axes[1].set_title("NDVI")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(rgb, extent=extent, origin="upper")
    overlay = np.zeros((*veg_mask.shape, 4))
    overlay[veg_mask] = [0, 1, 0, 0.5]
    axes[2].imshow(overlay, extent=extent, origin="upper")
    axes[2].set_title(f"Mask used: NDVI>{NDVI_THRESHOLD} in {AOP_BUFFER_M} m buffer "
                       f"(n={veg_mask.sum()})")

    for ax in axes:
        ax.add_patch(Circle((TOWER_EASTING, TOWER_NORTHING), AOP_BUFFER_M,
                             fill=False, edgecolor="cyan", linewidth=1.5))
        ax.plot(TOWER_EASTING, TOWER_NORTHING, "+", color="cyan", markersize=14, markeredgewidth=2)
        ax.set_xlabel("Easting (m)")
    axes[0].set_ylabel("Northing (m)")

    fig.suptitle(f"NEON AOP tile {h5_path.stem} -- tower buffer diagnostic")
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "aviris_diagnostic.png"
    fig.savefig(out_path, dpi=200)
    print(f"[diagnostic] saved {out_path}")
    print(f"[diagnostic] {veg_mask.sum()} pixels pass NDVI>{NDVI_THRESHOLD} within "
          f"{AOP_BUFFER_M} m buffer ({in_buffer.sum()} pixels total in buffer, "
          f"{(in_buffer & valid).sum()} valid).")


if __name__ == "__main__":
    main()
