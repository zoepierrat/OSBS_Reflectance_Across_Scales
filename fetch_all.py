#!/usr/bin/env python3
"""
Convenience wrapper: run every fetch_*.py in dependency order. Each is
independently cached (see osbs_common.save_series/is_cached), so running this
repeatedly only re-downloads what --force targets, or what was never fetched
before.

Order matters: fetch_tower_needle.py matches tower readings to each sensor's
cached overpass date, and fetch_image_chips.py pulls chips for those same
dates, so both run after the sensor fetches.
"""

import argparse

import fetch_aviris
import fetch_modis_landsat
import fetch_emit
import fetch_tower_needle
import fetch_image_chips


def main(force=False):
    fetch_aviris.main(force=force)
    fetch_modis_landsat.main(force=force)
    fetch_emit.main(force=force)
    fetch_tower_needle.main(force=force)
    fetch_image_chips.main(force=force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch everything even if cached")
    main(**vars(parser.parse_args()))
