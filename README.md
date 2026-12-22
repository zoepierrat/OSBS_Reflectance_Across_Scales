# OSBS Reflectance Across Scales

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25538241.svg)](https://doi.org/10.5281/zenodo.25538241)

Code and processed data that reproduce **Figure 1** of:

> Pierrat, Z. A., Huemmrich, K. F., Albert, L. P., Campbell, P., Diehl, J. L., Johnston, M. R., Koren, G., Magney, T. S., Opgenoorth, L., Ruehr, S., Seibert, P. O., Smith, W. K., Runkle, B. R. K., Wang, R., Wong, C. Y. S., Woodgate, W., & Zeng, Y. *Proximal Remote Sensing Networks as Essential Infrastructure for NASA Earth Science.* AGU Advances (in press).

Figure 1 compares longleaf pine reflectance at the NEON Ordway-Swisher Biological Station (OSBS), Florida, across six measurement scales. The scales are leaf (needle), tower (PhotoSpec), airborne (NEON AOP / AVIRIS-NG), and satellite (Landsat HLS, EMIT, MODIS). The figure has a spectra panel (a) and a row of RGB thumbnails of each sensor's view around the tower (b–g).

![Figure 1](output/osbs_longleaf_reflectance_spectra.png)

## Quick start: rebuild the figure offline

The processed spectra and image chips are included in `data/processed/`, so the figure can be rebuilt without credentials or large downloads:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 build_figure.py
```

This writes `output/osbs_longleaf_reflectance_spectra.png` and `.pdf`. Tested with Python 3.14 and the package versions pinned in `requirements.txt`.

## Full pipeline: re-derive everything from the original archives

Each `fetch_*.py` script downloads one data source, processes it, and caches the result in `data/processed/`. A script skips its work if its output is already cached; pass `--force` to recompute it. To start from scratch, delete `data/processed/` (or use `--force`).

1. **Credentials.** Copy `.env.example` to `.env` and fill in:
   - `NEON_API_TOKEN`: a free token from <https://data.neonscience.org/> (account → API Tokens). Used for the NEON AOP tile.
   - `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`: a free NASA Earthdata login from <https://urs.earthdata.nasa.gov/>. Used for AppEEARS (MODIS, Landsat HLS, EMIT).

   `.env` is gitignored and only read locally.

2. **Fetch**, in this order (or run `python3 fetch_all.py`):

   | Script | Source | Output |
   |---|---|---|
   | `fetch_aviris.py` | NEON AOP DP3.30006.001, 2021 tile covering the tower (~580 MB) | `aviris.csv` |
   | `fetch_modis_landsat.py` | AppEEARS point extraction: MOD09GA.061, HLSL30.020 | `modis.csv`, `landsat.csv` |
   | `fetch_emit.py` | AppEEARS point extraction: EMIT_L2A_RFL.001 (+ EMIT_L2A_MASK.001 for cloud screening) | `emit.csv` |
   | `fetch_tower_needle.py` | Magney (2025) Zenodo record, no login needed | `needle.csv`, `tower_*.csv` |
   | `fetch_image_chips.py` | AppEEARS area extraction + the cached NEON tile | `chip_*.npz` |

   `fetch_tower_needle.py` matches tower readings to each sensor's overpass date, and `fetch_image_chips.py` pulls chips for those same dates. Both read the dates cached by the first three scripts, so they must run after them.

3. **Plot:** `python3 build_figure.py`. Run `python3 plot_aviris_diagnostic.py` to see which AOP pixels (RGB, NDVI, and the NDVI + 50 m buffer mask) went into the airborne spectrum. It writes `output/aviris_diagnostic.png`.

Raw downloads go to `data/aop/`, `data/appeears/`, `data/appeears_chips/`, and `data/`. They are not archived here; the scripts re-fetch them. Set `OSBS_DATA_ROOT` to keep `data/` and `output/` on another disk.

## Processing choices

All parameters are set in `osbs_common.py`.

- **Location:** OSBS flux tower, 29.6893° N, 81.9934° W (UTM 17N 403889 E, 3284771 N).
- **Target window:** 2021-08-21 to 2021-09-09. Where a sensor has no clear observation in this window, the script uses the nearest clear same-season date instead. Every series is labeled with its actual date(s) in the figure:
  - **Needle:** per-tree means of current-year needles (SVC HR-1024i with leaf clip). The nearest sampling campaign was 2021-10-09 to 2021-10-12. Shown as mean ± SE across trees.
  - **Tower (PhotoSpec):** min–max envelope of daily spectra from 2021-08-21 to 2021-10-12, which spans the target window and the needle campaign. Channels the source file pins at exactly 0.4 reflectance are treated as missing data (a QA/QC clip in the source file).
  - **NEON AOP (AVIRIS-NG):** mean ± SE of pixels with NDVI > 0.8 within 50 m of the tower. The tile is a mosaic of several flight lines, so the date is read from each pixel's flight line (2021-09-13 for the selected pixels).
  - **MODIS (MOD09GA):** clear-sky observations at the tower pixel in the window (2021-09-05).
  - **Landsat (HLS L30):** neither in-window scene is clear at the tower pixel, so the nearest clear same-season scene is used (2021-10-02).
  - **EMIT:** launched July 2022. The figure shows a clear same-season (Aug/Sep) scene from a later year (2026-08-18) as a reference.
- **Water-vapor bands** (1340–1445, 1790–1955, 2400–2600 nm) are masked for the hyperspectral sensors.
- **Thumbnails** (b–g) are not at a common spatial scale; each has its own scale bar. The needle and tower photos are in `data/chips/`.

## Repository layout

```
build_figure.py            # Figure 1 from cached series; no network access
fetch_*.py                 # one script per data source (see table above)
fetch_all.py               # runs all fetch scripts in dependency order
plot_aviris_diagnostic.py  # AOP pixel-selection diagnostic
osbs_common.py             # shared configuration, helpers, cache format
data/processed/            # cached spectra (*.csv) and RGB chips (*.npz)
data/chips/                # needle and tower photographs (panels b, c)
output/                    # generated figures
```

Each processed series is a CSV with `# key=value` metadata lines (such as the observation date) followed by `wavelength, mean, sem, xerr` columns. `xerr` is the half-width of the band, for broadband sensors.

## Data sources

- **Needle and tower (PhotoSpec) spectra:** Magney, T. (2025). *Data for: Tracking subtle seasonal shifts in pigment composition with hyperspectral reflectance in a temperate evergreen forest* (Version 1) [Dataset]. Zenodo. <https://doi.org/10.5281/zenodo.15694019>
- **Airborne:** NEON (National Ecological Observatory Network). *Spectrometer orthorectified surface directional reflectance – mosaic* (DP3.30006.001), RELEASE-2026. <https://doi.org/10.48443/8SRR-NV51>. NEON is operated by Battelle and sponsored by the National Science Foundation.
- **MODIS:** Vermote, E., & Wolfe, R. (2021). MOD09GA v061. NASA LP DAAC. <https://doi.org/10.5067/MODIS/MOD09GA.061>
- **Landsat HLS:** Masek, J., et al. (2021). HLSL30 v2.0. NASA LP DAAC. <https://doi.org/10.5067/HLS/HLSL30.020>
- **EMIT:** Green, R. (2022). EMIT L2A Estimated Surface Reflectance 60 m V001. NASA LP DAAC. <https://doi.org/10.5067/EMIT/EMITL2ARFL.001>
- MODIS, HLS, and EMIT were extracted with NASA AppEEARS: <https://appeears.earthdatacloud.nasa.gov>

## Citation

If you use this code, please cite the article above and this archive:

> Pierrat, Z. A. (2026). *OSBS Reflectance Across Scales: code for Figure 1 of "Proximal Remote Sensing Networks as Essential Infrastructure for NASA Earth Science"* [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25538241>

Citation metadata is also provided in `CITATION.cff`.

## License

Released under the [Creative Commons Attribution 4.0 International License](LICENSE) (CC BY 4.0). Third-party data retain their original licenses and citation requirements (see Data sources).

## Contact

Zoe Amie Pierrat, University of California, Santa Barbara: zpierrat@ucsb.edu
