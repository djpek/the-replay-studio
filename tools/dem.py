"""Copernicus GLO-30 surface model tiles (public AWS bucket, free): download on
demand to models/terrain/dem/ and mosaic a lat/lon box.

    A, lat_top, lon_left, dlat, dlon = load_dem(lat_lo, lat_hi, lon_lo, lon_hi)

Rows go north -> south, columns west -> east. Tiles at 50..60 degrees are
1.5" wide (2400 columns); they are resampled to 1" so a mosaic is regular.
Missing tiles (open sea) are 0 m.
"""
import math
import os
import urllib.request

import numpy as np
import tifffile
from scipy import ndimage as ndi

DEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", "dem")
URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"


def tile_name(lat, lon):
    ns = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
    ew = f"E{lon:03d}" if lon >= 0 else f"W{-lon:03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


def tile(lat, lon):
    """The 1x1 degree tile whose south-west corner is (lat, lon), 3600 x 3600 (None = sea)."""
    os.makedirs(DEM_DIR, exist_ok=True)
    n = tile_name(lat, lon)
    f = os.path.join(DEM_DIR, n + ".tif")
    miss = f + ".missing"
    if os.path.exists(miss):
        return None
    if not os.path.exists(f):
        try:
            urllib.request.urlretrieve(URL.format(n=n), f + ".part")
            os.replace(f + ".part", f)
        except Exception as e:  # noqa: BLE001  (404 = no land in that tile)
            print(f"  DEM {n}: {e}", flush=True)
            open(miss, "w").close()
            return None
    A = tifffile.imread(f).astype(np.float32)
    if A.shape[1] != 3600 or A.shape[0] != 3600:
        A = ndi.zoom(A, (3600 / A.shape[0], 3600 / A.shape[1]), order=1)
    return A


def load_dem(lat_lo, lat_hi, lon_lo, lon_hi):
    rows = []
    lats = range(int(math.floor(lat_hi)), int(math.floor(lat_lo)) - 1, -1)
    lons = range(int(math.floor(lon_lo)), int(math.floor(lon_hi)) + 1)
    for lat in lats:
        row = []
        for lon in lons:
            t = tile(lat, lon)
            row.append(t if t is not None else np.zeros((3600, 3600), np.float32))
        rows.append(np.hstack(row))
    A = np.vstack(rows)
    return A, lats[0] + 1, lons[0], 1 / 3600.0, 1 / 3600.0
