#!/usr/bin/env python3
"""
Build the OSBS longleaf pine reflectance figure from the processed series
cached by the fetch_*.py scripts -- no network access, no re-download.

Pipeline
--------
1. Run once (each is independently cached, so re-running any of them is a
   cheap no-op unless you pass --force):
     python3 fetch_aviris.py          # NEON AOP, needs NEON_API_TOKEN
     python3 fetch_modis_landsat.py   # AppEEARS, needs Earthdata login
     python3 fetch_emit.py            # AppEEARS, needs Earthdata login
     python3 fetch_tower_needle.py    # Zenodo, no auth (after the three above)
     python3 fetch_image_chips.py     # AppEEARS + cached NEON tile, RGB thumbnails
   or simply: python3 fetch_all.py
2. python3 build_figure.py            # fast, rerun freely while tweaking the plot

Thumbnail row: drop your own photos at data/chips/leaf_photo.png and
data/chips/tower_aerial.jpg (created blank/missing otherwise); NEON AOP,
Landsat, MODIS, and EMIT chips come from fetch_image_chips.py and are each
labeled with their real date -- note Landsat's and EMIT's dates are same-
season references from outside the 2021 window (see fetch_modis_landsat.py
/ fetch_emit.py for why), not silently presented as if from the campaign.

Data sources
------------
- Needle & tower (PhotoSpec): Magney, T. (2025). Data for: Tracking subtle
  seasonal shifts in pigment composition with hyperspectral reflectance in a
  temperate evergreen forest (Version 1) [Dataset]. Zenodo.
  https://doi.org/10.5281/zenodo.15694019
- Airborne (AVIRIS-NG / NEON AOP): NEON AOP DP3.30006.001.
- MODIS (MOD09GA.061), Landsat (HLSL30.020), EMIT (EMIT_L2A_RFL.001): NASA
  AppEEARS point extraction at the tower coordinates.
  NOTE: EMIT launched July 2022, so its series is a same-season reference
  from a later year (see fetch_emit.py), not part of the 2021 average --
  its real date is read from the cached series and shown in the legend.
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd

from osbs_common import (
    DATA_DIR, NDVI_THRESHOLD, OUT_DIR, RGB_WINDOWS, load_chip, load_series,
)

CHIP_DIR = DATA_DIR / "chips"
LEAF_PHOTO_PATH = CHIP_DIR / "leaf_photo.png"
TOWER_AERIAL_PATH = CHIP_DIR / "tower_aerial.jpg"

RGB_BAND_COLORS = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f77b4"}

# Shared per-series colors -- also used to color each dashed tower-on-that-
# day comparison line to match the series it's a same-day reference for.
SENSOR_COLORS = {
    "needle": "#2ca02c",
    "aviris": "#ff7f0e",
    "emit": "#8c564b",
    "modis": "#d62728",
    "landsat": "#9467bd",
}

# Native ground sample distance (meters/pixel) for each chip -- the chips do
# NOT share a spatial scale: each is cropped to a similar few-pixel context
# for its own resolution (see *_CHIP_HALFWIDTH_M in fetch_image_chips.py),
# so e.g. the MODIS tile spans ~1500 m across while AVIRIS-NG's spans only
# 200 m. Both a "X m/px" label and a scale bar (sized from this and the
# chip's actual pixel count) are drawn on each chip to make that explicit.
GSD_M = {"aviris": 1, "landsat": 30, "emit": 60, "modis": 500}

# Needle/Tower photo scale bars: not a sensor GSD, but each instrument's
# approximate sampling footprint (fiber-optic spot on the needle bundle /
# PhotoSpec's canopy footprint), given by the user and applied as
# (bar_frac_of_image_width, label).
#   - Needle: the visible pale circles ARE the SVC HR-1024i footprint
#     markers -- measured directly in leaf_photo.png (574 px wide) at
#     ~145 px diameter for one circle, so ~3 cm (rounded from the measured
#     1 in / 2.54 cm) = 145/574 of the chip's width. This one is a real,
#     photo-derived calibration; the bar IS one footprint.
#   - Tower: PhotoSpec's ~30 cm canopy footprint isn't measurable in this
#     oblique aerial photo (no valid single pixels-per-meter for a
#     perspective shot), so this bar is illustrative only -- kept at the
#     same ~25% of image width as before (matching AVIRIS-NG's bar) but
#     relabeled to represent 1 m (roughly 3 footprints) rather than one
#     footprint, with the ~30 cm footprint size noted separately in the
#     opposite corner instead of on the bar itself.
NEEDLE_FOOTPRINT_BAR = (145 / 574, "~3 cm")
TOWER_FOOTPRINT_BAR = (0.25, "~1 m")
TOWER_FOOTPRINT_LABEL = "~30 cm/px"


def _nice_scale_length(total_width_m):
    """Largest "nice" round number (1/2/5 x a power of ten) that's still a
    comfortable fraction of the chip's full physical width, for a scale bar
    that doesn't have to be manually tuned per sensor."""
    nice_numbers = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500,
                     1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000]
    target = total_width_m * 0.35
    candidates = [n for n in nice_numbers if n <= target]
    return candidates[-1] if candidates else nice_numbers[0]

# Tower (PhotoSpec) is raw ~0.34 nm-resolution spectrometer output -- far
# finer than any other series here (needle is ~1.5 nm) -- so per-channel
# instrument noise shows up as visible jitter even after averaging across
# days. A ~4 nm rolling mean (window sized off the tower's own median
# spacing, so it's meaningful regardless of which tower_* comparison it is)
# smooths that out for display without touching the cached data.
def _smooth_series(d, window_nm=4.0):
    if d is None:
        return None
    wl = d["wavelength"]
    spacing = pd.Series(wl).diff().median()
    window = max(1, int(round(window_nm / spacing)) | 1)  # odd, so it's centered
    smoothed = dict(d)
    for key in ("mean", "sem"):
        smoothed[key] = pd.Series(d[key]).rolling(window, center=True, min_periods=1).mean().to_numpy()
    return smoothed


def _center_crop_square(img):
    h, w = img.shape[:2]
    side = min(h, w)
    r0, c0 = (h - side) // 2, (w - side) // 2
    return img[r0:r0 + side, c0:c0 + side]


def _chip_title(base, meta=None, extra=None):
    """Sensor name (with an optional non-date descriptor from `extra`) on
    one line, the chip's acquisition date from `meta` on a second -- keeps
    all thumbnail titles in the same "Sensor (descriptor)" / "date" shape
    instead of each fetch script's own ad hoc date-string formatting leaking
    through (e.g. Landsat's cached date already reads "2021-08-31 (cloudy)"),
    and short enough per line to not overlap the next chip's title."""
    title = f"{base} ({extra})" if extra else base
    date = (meta or {}).get("date")
    if date:
        date = date.replace(" (", ", ").rstrip(")")
        # A date *range* ("X to Y") is long enough to overlap the next
        # chip's title if kept on one line (matplotlib's title `wrap` is
        # figure-width aware, not axes-width aware, so it doesn't help here)
        # -- split it onto its own two lines instead of one.
        date = date.replace(" to ", "\nto ")
        title += "\n" + date
    return title


def _panel_tag(ax, tag, inside=False):
    """a)/b)/... panel labels. `inside=True` draws white bold text with a
    dark outline inside the axes' top-left corner (for the image chips,
    where a tag placed above would collide with their 2-3 line titles);
    otherwise it's placed just outside the top-left corner, standard for a
    panel with a plain single-line title (the main spectra plot)."""
    tag = f"{tag})"
    if inside:
        ax.text(0.04, 0.94, tag, transform=ax.transAxes, fontsize=12, fontweight="bold",
                 va="top", ha="left", color="white",
                 path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    else:
        ax.text(-0.03, 1.02, tag, transform=ax.transAxes, fontsize=13, fontweight="bold",
                 va="bottom", ha="right")


def _draw_scale_bar(ax, bar_frac, label):
    """A labeled white/black-outlined bar with end-ticks, `bar_frac` of the
    axes' width, anchored at the bottom-left."""
    outline = [pe.withStroke(linewidth=2.5, foreground="black")]
    x0, y = 0.05, 0.08
    x1 = x0 + bar_frac
    bar_kwargs = dict(transform=ax.transAxes, color="white", lw=2.5,
                       solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=4, foreground="black")])
    ax.plot([x0, x1], [y, y], **bar_kwargs)
    ax.plot([x0, x0], [y - 0.02, y + 0.02], **bar_kwargs)
    ax.plot([x1, x1], [y - 0.02, y + 0.02], **bar_kwargs)
    ax.text((x0 + x1) / 2, y + 0.03, label, transform=ax.transAxes, fontsize=8,
             fontweight="bold", color="white", ha="center", va="bottom", path_effects=outline)


def _draw_chip(ax, img, title, placeholder_text, gsd_m=None, manual_bar=None, corner_label=None):
    """gsd_m: for the four remote-sensing chips, auto-sizes the bar from the
    chip's actual pixel count and native resolution, plus an "X m/px" label
    (also usable as `corner_label` for a chip using `manual_bar` instead).
    manual_bar: (bar_frac, label) for the two photo chips, where no valid
    pixel-to-distance calibration exists (Needle's is set from its visible
    footprint-target circles measured directly in the source photo; Tower's
    PhotoSpec canopy footprint isn't measurable in an oblique aerial shot at
    all, so it's an illustrative bar sized to match the others, not derived
    from this photo's pixels)."""
    if img is not None:
        cropped = _center_crop_square(img)
        # aspect="auto" so the image fills the axes box exactly -- with the
        # default "equal", imshow pads a non-square axes box with empty
        # margin to preserve the (square) image's aspect ratio, which pushed
        # the scale bar/labels below (drawn in axes-fraction coordinates)
        # outside the actual visible image into that margin.
        ax.imshow(cropped, aspect="auto")
    else:
        ax.set_facecolor("#f0f0f0")
        ax.text(0.5, 0.5, placeholder_text, ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="gray", wrap=True)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#999999")
    if img is None:
        return
    if gsd_m is not None:
        # These chips don't share a spatial scale (see GSD_M comment), so
        # each gets its own native pixel size labeled directly, plus a scale
        # bar sized from that and the chip's actual (post-crop) pixel count.
        corner_label = f"{gsd_m} m/px"
        side_px = min(cropped.shape[0], cropped.shape[1])
        total_width_m = side_px * gsd_m
        bar_m = _nice_scale_length(total_width_m)
        _draw_scale_bar(ax, bar_m / total_width_m, f"{bar_m} m")
    elif manual_bar is not None:
        bar_frac, label = manual_bar
        _draw_scale_bar(ax, bar_frac, label)
    if corner_label is not None:
        ax.text(0.96, 0.04, corner_label, transform=ax.transAxes, fontsize=9, fontweight="bold",
                 va="bottom", ha="right", color="white",
                 path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])


def make_figure(needle, aviris, modis, landsat, emit, tower_envelope,
                 needle_date, aviris_date, emit_date, modis_date, landsat_date, tower_envelope_date):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 6, height_ratios=[2.3, 1], hspace=0.35, wspace=0.15)
    ax0 = fig.add_subplot(gs[0, :])

    for name, (lo, hi) in RGB_WINDOWS.items():
        ax0.axvspan(lo, hi, color=RGB_BAND_COLORS[name], alpha=0.12, linewidth=0, zorder=0)
        ax0.text((lo + hi) / 2, 1.0, name[0].upper(), transform=ax0.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=8, color=RGB_BAND_COLORS[name])

    if tower_envelope is not None:
        # Full day-to-day min-max spread of tower readings across the whole
        # observation window, shaded behind everything else, plus a mid-range
        # line through the middle of that band -- replaces plotting each
        # individual matched-day tower reading as its own line. Smoothed for
        # the same reason as elsewhere: raw per-channel instrument noise.
        env = _smooth_series(tower_envelope)
        ax0.fill_between(env["wavelength"], env["mean"] - env["sem"], env["mean"] + env["sem"],
                          color="#1f77b4", alpha=0.3, linewidth=0, zorder=0,
                          label=f"Tower (PhotoSpec, {tower_envelope_date})")
        ax0.plot(env["wavelength"], env["mean"],
                  color="#1f77b4", lw=1, alpha=0.8, zorder=0, label="_nolegend_")

    series = [
        (needle, f"Needle (top of canopy, SVC HR-1024i, {needle_date})", SENSOR_COLORS["needle"]),
        (aviris, f"NEON AOP (AVIRIS-NG, NDVI>{NDVI_THRESHOLD}, {aviris_date})", SENSOR_COLORS["aviris"]),
    ]
    if emit is not None:
        series.append((emit, f"EMIT ({emit_date})", SENSOR_COLORS["emit"]))
    for d, label, color in series:
        if d is None:
            continue
        ax0.plot(d["wavelength"], d["mean"], color=color, label=label, lw=1.5)
        ax0.fill_between(d["wavelength"], d["mean"] - d["sem"], d["mean"] + d["sem"],
                          color=color, alpha=0.25, linewidth=0)

    for d, label, color, marker in [
        (modis, f"MODIS (MOD09GA, {modis_date})", SENSOR_COLORS["modis"], "s"),
        (landsat, f"Landsat (HLS, {landsat_date})", SENSOR_COLORS["landsat"], "^"),
    ]:
        if d is None:
            continue
        ax0.errorbar(d["wavelength"], d["mean"], yerr=d["sem"], xerr=d.get("xerr"), fmt=marker,
                      color=color, label=label, markersize=6, capsize=3, linestyle="none",
                      elinewidth=1, ecolor=color, alpha=0.9)

    ax0.set_xlabel("Wavelength (nm)")
    ax0.set_ylabel("Reflectance")
    ax0.set_xlim(400, 2450)
    ax0.set_ylim(0, None)
    ax0.set_title("NEON Ordway-Swisher Biological Station (OSBS) Reflectance Spectra")

    # Order the legend to match the thumbnail row below (Needle, Tower,
    # NEON AOP, Landsat, EMIT, MODIS) rather than plot/draw order -- draw
    # order is left alone since it also controls zorder (the tower spread
    # has to be drawn first to stay behind everything else).
    legend_order = ["Needle", "Tower", "NEON AOP", "Landsat", "EMIT", "MODIS"]
    handles, labels = ax0.get_legend_handles_labels()

    def _order_key(label):
        for i, kw in enumerate(legend_order):
            if label.startswith(kw):
                return i
        return len(legend_order)

    handles, labels = zip(*sorted(zip(handles, labels), key=lambda hl: _order_key(hl[1])))
    ax0.legend(handles, labels, frameon=False, fontsize=9)
    _panel_tag(ax0, "a")

    leaf_img = plt.imread(LEAF_PHOTO_PATH) if LEAF_PHOTO_PATH.exists() else None
    tower_img = plt.imread(TOWER_AERIAL_PATH) if TOWER_AERIAL_PATH.exists() else None
    aviris_chip, aviris_chip_meta = load_chip("aviris")
    landsat_chip, landsat_chip_meta = load_chip("landsat")
    modis_chip, modis_chip_meta = load_chip("modis")
    emit_chip, emit_chip_meta = load_chip("emit")

    chips = [
        (leaf_img, _chip_title("Needle", {"date": needle_date}, "SVC HR-1024i"),
         "drop leaf_photo.png\nin data/chips/", None, NEEDLE_FOOTPRINT_BAR, None),
        (tower_img, _chip_title("Tower", {"date": tower_envelope_date}, "PhotoSpec"),
         "drop tower_aerial.jpg\nin data/chips/", None, TOWER_FOOTPRINT_BAR, TOWER_FOOTPRINT_LABEL),
        (aviris_chip, _chip_title("NEON AOP", aviris_chip_meta, "AVIRIS-NG"), "run fetch_image_chips.py",
         GSD_M["aviris"], None, None),
        (landsat_chip, _chip_title("Landsat", landsat_chip_meta), "run fetch_image_chips.py",
         GSD_M["landsat"], None, None),
        (emit_chip, _chip_title("EMIT", emit_chip_meta), "run fetch_image_chips.py", GSD_M["emit"], None, None),
        (modis_chip, _chip_title("MODIS", modis_chip_meta), "run fetch_image_chips.py", GSD_M["modis"], None, None),
    ]
    for i, (img, title, placeholder, gsd_m, manual_bar, corner_label) in enumerate(chips):
        chip_ax = fig.add_subplot(gs[1, i])
        _draw_chip(chip_ax, img, title, placeholder, gsd_m, manual_bar, corner_label)
        _panel_tag(chip_ax, "bcdefg"[i], inside=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"osbs_longleaf_reflectance_spectra.{ext}"
        fig.savefig(out_path, dpi=300)
        print(f"[figure] saved {out_path}")


def main():
    series_names = ["needle", "aviris", "modis", "landsat", "emit", "tower_window_envelope"]
    loaded, meta_by_name = {}, {}
    for name in series_names:
        data, meta = load_series(name)
        loaded[name] = data
        meta_by_name[name] = meta
        if meta == {}:
            print(f"[{name}] not fetched yet -- run fetch_*.py first; omitting from figure.")
        elif meta.get("available") == "false":
            print(f"[{name}] fetched but unavailable (see fetch script's printed reason); omitting.")

    make_figure(loaded["needle"], loaded["aviris"], loaded["modis"], loaded["landsat"], loaded["emit"],
                loaded["tower_window_envelope"],
                meta_by_name["needle"].get("date", "?"), meta_by_name["aviris"].get("date", "?"),
                meta_by_name["emit"].get("date", "?"), meta_by_name["modis"].get("date", "?"),
                meta_by_name["landsat"].get("date", "?"),
                meta_by_name["tower_window_envelope"].get("date", "?"))


if __name__ == "__main__":
    main()
