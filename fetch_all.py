#!/usr/bin/env python3
"""
Convenience wrapper: run every fetch_*.py in turn. Each is independently
cached (see osbs_common.save_series/is_cached), so running this repeatedly
only re-downloads what --force targets, or what was never fetched before.
"""

import argparse

import fetch_tower_needle
import fetch_aviris
import fetch_modis_landsat
import fetch_emit


def main(force=False):
    fetch_tower_needle.main(force=force)
    fetch_aviris.main(force=force)
    fetch_modis_landsat.main(force=force)
    fetch_emit.main(force=force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch everything even if cached")
    main(**vars(parser.parse_args()))
