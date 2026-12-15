#!/usr/bin/env python3
"""Line a track model up with the real world: fit rotation / offset (and mirror)
so the model's road surface lies on OpenStreetMap's raceway lines, then take the
height offset from the Copernicus surface model. Works on flat tracks too (the
older fit used car heights, which only pins down hilly tracks like Spa).

Writes models/terrain/<track>.georef.json (same fields as Spa's):
  track (Blender X, Y) -> local east / north metres about (lat0, lon0):
    Y' = Y * mirror_y;  E = cos*X - sin*Y' + tx;  N = sin*X + cos*Y' + ty
  height: real = blender Z + dz

python3 tools/georef_osm.py Monza_2023 [...]   (--force to redo existing ones)
"""
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tree_placements import load_glb, accessor, node_mat  # noqa: E402
from dem import load_dem  # noqa: E402

M = os.path.join(HERE, "..", "models")
# rough circuit centres (lat, lon, search radius m)
CENTRES = {
    "BahrainWEC_2023": (26.0325, 50.5106, 5000), "Barcelona_2025": (41.5700, 2.2611, 5000),
    "CotAWEC_2024": (30.1346, -97.6359, 5000), "Daytona_2026": (29.1852, -81.0705, 5000),
    "FujiWEC_2023": (35.3717, 138.9256, 5000), "ImolaWEC_2024": (44.3439, 11.7167, 5000),
    "Indianapolis_2026": (39.7950, -86.2347, 5000), "Interlagos_2024": (-23.7036, -46.6997, 5000),
    "LagunaSeca_2026": (36.5844, -121.7535, 5000), "LeMans_2023": (47.9370, 0.2240, 9000),
    "LongBeach_2026": (33.7650, -118.1890, 4000), "Monza_2023": (45.6156, 9.2811, 5000),
    "PaulRicard_2025": (43.2506, 5.7917, 5000), "PortimaoWEC_2023": (37.2270, -8.6267, 5000),
    "Qatar_2024": (25.4900, 51.4542, 5000), "RoadAtlanta_2026": (34.1458, -83.8136, 5000),
    "Sebring_2023": (27.4547, -81.3483, 5000), "Silverstone_2025": (52.0786, -1.0169, 5000),
    "Spa_2023": (50.4372, 5.9714, 7000), "WatkinsGlen_2026": (42.3369, -76.9272, 5000),
}
ROAD_RE = re.compile(r"^(RD|ROAD|TRACK|CONCPITROAD|CONCRETEROAD|CMWL_PITROAD|PIT_?ROAD|ASPHALT|TARMAC)", re.I)
ROAD_SKIP = re.compile(r"LINE|PAINT|DECAL|DETAIL|SIGN|MARK|LOGO|STRIPE|GRASS|ADS?$|BLD|STREET", re.I)
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def road_points(track, n=6000):
    g, b, bin0 = load_glb(os.path.join(M, "lmu", "tracks", f"{track}.lite.glb"))
    mats = [m.get("name", "") for m in g["materials"]]
    tris, used = [], set()

    def walk(i, T):
        nd = g["nodes"][i]
        T = T @ node_mat(nd)
        if "mesh" in nd:
            for pr in g["meshes"][nd["mesh"]]["primitives"]:
                mn = mats[pr.get("material", 0)]
                if ROAD_RE.match(mn) and not ROAD_SKIP.search(mn) and "indices" in pr:
                    V = accessor(g, b, bin0, pr["attributes"]["POSITION"]).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                    I = accessor(g, b, bin0, pr["indices"]).ravel().astype(np.int64).reshape(-1, 3)
                    tris.append(np.stack([V[:, 0], -V[:, 2], V[:, 1]], -1)[I])
                    used.add(mn)
        for ch in nd.get("children", []):
            walk(ch, T)
    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    T = np.concatenate(tris)
    e1, e2 = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    ok = area > 0.01
    T, area = T[ok], area[ok]
    rng = np.random.default_rng(3)
    k = rng.choice(len(T), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    sw = u + v > 1
    u[sw], v[sw] = 1 - u[sw], 1 - v[sw]
    P = T[k, 0] + (T[k, 1] - T[k, 0]) * u[:, None] + (T[k, 2] - T[k, 0]) * v[:, None]
    return P, sorted(used)


def raceways(lat, lon, R, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    q = f'[out:json][timeout:120];way["highway"="raceway"](around:{R},{lat},{lon});out geom;'
    for url in OVERPASS * 2:
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                         headers={"User-Agent": "lmu-replay-studio/1.0"})
            d = json.load(urllib.request.urlopen(req, timeout=180))
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            json.dump(d, open(cache, "w"))
            return d
        except Exception as e:  # noqa: BLE001
            print(f"  overpass {url}: {e}", flush=True)
            time.sleep(20)
    raise SystemExit("no OSM raceways")


def fit(track, force=False):
    out = os.path.join(M, "terrain", f"{track}.georef.json")
    if os.path.exists(out) and not force:
        print(f"{track}: georef exists", flush=True)
        return
    lat0, lon0, R = CENTRES[track]
    kx, ky = math.cos(math.radians(lat0)) * 111320.0, 110540.0
    osm = raceways(lat0, lon0, R, os.path.join(M, "terrain", "osm", f"{track}_raceway.json"))
    lines = [[((p["lon"] - lon0) * kx, (p["lat"] - lat0) * ky) for p in w["geometry"]]
             for w in osm["elements"] if w.get("geometry")]
    print(f"{track}: {len(lines)} raceway ways, {sum(len(l) for l in lines)} nodes", flush=True)
    P, used = road_points(track)
    print(f"  road materials: {' '.join(used)[:300]}", flush=True)

    def dist_map(cell, half):
        n = int(2 * half / cell)
        img = Image.new("1", (n, n), 0)
        dr = ImageDraw.Draw(img)
        for l in lines:
            dr.line([((x + half) / cell, (half - y) / cell) for x, y in l], fill=1, width=max(1, int(12 / cell)))
        D = ndi.distance_transform_edt(~np.asarray(img, bool)) * cell
        return D, n

    # coarse: every 1 degree, both mirrors, translation by FFT cross-correlation
    CELL, HALF = 8.0, R + 5000.0
    D, n = dist_map(CELL, HALF)
    S = np.clip(40.0 - D, 0, None)
    FS = np.fft.rfft2(S)
    best = (-1,)
    X0, Y0 = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()
    for mir in (1, -1):
        for deg in np.arange(0, 360, 1.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            Y = Y0 * mir
            E, N = c * X0 - s * Y, s * X0 + c * Y
            col = np.round(E / CELL).astype(int) % n
            row = np.round(-N / CELL).astype(int) % n
            Pm = np.zeros((n, n), np.float32)
            np.add.at(Pm, (row, col), 1.0)
            cc = np.fft.irfft2(FS * np.conj(np.fft.rfft2(Pm)), s=(n, n))
            k = int(cc.argmax())
            if cc.flat[k] > best[0]:
                r, q = divmod(k, n)
                best = (cc.flat[k], deg, mir, q, r)
    _, deg, mir, q, r = best
    # a point at grid (r0, c0) moves to (r0 + r, c0 + q): E gains q*CELL - HALF, N gains HALF - r*CELL
    tx0 = q * CELL - HALF
    ty0 = HALF - r * CELL

    def cost(deg, tx, ty, Dm, cell, half):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        Y = Y0 * mir
        E, N = c * X0 - s * Y + tx, s * X0 + c * Y + ty
        v = ndi.map_coordinates(Dm, [(half - N) / cell, (E + half) / cell], order=1, mode="constant", cval=200)
        return float(np.mean(np.minimum(v, 30.0)))

    # the FFT shift is in cells relative to the point mask's origin (centred points)
    print(f"  coarse: {deg:.0f} deg mirror {mir} shift {tx0:.0f} {ty0:.0f}  cost {cost(deg, tx0, ty0, D, CELL, HALF):.1f} m",
          flush=True)
    CELL2, HALF2 = 2.0, R + 1500.0
    D2, _ = dist_map(CELL2, HALF2)
    # terrain heights around the circuit, for the combined fit (hilly tracks lock in to the metre;
    # on flat ones the height term is flat and the OSM lines decide)
    pad = (R + 2000.0)
    A, lat_top, lon_left, dlat, dlon = load_dem(lat0 - pad / ky, lat0 + pad / ky, lon0 - pad / kx, lon0 + pad / kx)
    Zc = P[:, 2]
    W_H = float(os.environ.get("GEOREF_HEIGHT_WEIGHT", "1.0"))

    def combo(deg, tx, ty):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        Y = Y0 * mir
        E, N = c * X0 - s * Y + tx, s * X0 + c * Y + ty
        v = ndi.map_coordinates(D2, [(HALF2 - N) / CELL2, (E + HALF2) / CELL2], order=1, mode="constant", cval=200)
        osm_e = float(np.mean(np.minimum(v, 12.0)))
        h = ndi.map_coordinates(A, [(lat_top - (lat0 + N / ky)) / dlat - 0.5, ((lon0 + E / kx) - lon_left) / dlon - 0.5],
                                order=1)
        d = h - Zc
        h_e = float(np.mean(np.minimum(np.abs(d - np.median(d)), 15.0)))
        return osm_e + W_H * h_e, osm_e, h_e

    cur = (combo(deg, tx0, ty0)[0], deg, tx0, ty0)
    for step_d, step_t, span in ((1.0, 8.0, 4), (0.25, 2.0, 4), (0.05, 0.5, 4), (0.01, 0.125, 4)):
        _, d0, a0, b0 = cur
        for dd in np.arange(-span, span + 1) * step_d:
            for da in np.arange(-span, span + 1) * step_t:
                for db in np.arange(-span, span + 1) * step_t:
                    e = combo(d0 + dd, a0 + da, b0 + db)[0]
                    if e < cur[0]:
                        cur = (e, d0 + dd, a0 + da, b0 + db)
    _, deg, tx, ty = cur
    _, err, herr = combo(deg, tx, ty)
    print(f"  fit: OSM term {err:.2f} m, height term {herr:.2f} m", flush=True)
    # back from centred points to the model origin
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    mx, my = P[:, 0].mean(), P[:, 1].mean() * mir
    tx, ty = tx - (c * mx - s * my), ty - (s * mx + c * my)
    # height offset from the surface model along the road (roads are bare ground, no canopy)
    Y = P[:, 1] * mir
    E, N = c * P[:, 0] - s * Y + tx, s * P[:, 0] + c * Y + ty
    lat, lon = lat0 + N / ky, lon0 + E / kx
    h = ndi.map_coordinates(A, [(lat_top - lat) / dlat - 0.5, (lon - lon_left) / dlon - 0.5], order=1)
    d = h - P[:, 2]
    dz = float(np.median(d))
    zerr = float(np.median(np.abs(d - dz)))
    geo = {"lat0": lat0, "lon0": lon0, "kx": kx, "ky": ky, "rot_deg": round(deg, 3), "tx": round(tx, 2),
           "ty": round(ty, 2), "mirror_y": mir, "dz": round(dz, 2), "err_m": round(err, 2),
           "height_err_m": round(zerr, 2), "method": "osm-raceway"}
    json.dump(geo, open(out, "w"), indent=1)
    print(f"  -> {deg:.2f} deg, mirror {mir}, t {tx:.1f} {ty:.1f}; road-to-OSM {err:.2f} m, "
          f"dz {dz:.1f} m (height spread {zerr:.2f} m)", flush=True)
    # check picture: OSM raceways (red) and the model's road (white)
    half, cell = R + 1000.0, 4.0
    nn = int(2 * half / cell)
    im = Image.new("RGB", (nn, nn), (25, 25, 25))
    dr = ImageDraw.Draw(im)
    for l in lines:
        dr.line([((x + half) / cell, (half - y) / cell) for x, y in l], fill=(220, 40, 40), width=3)
    for e_, n_ in zip(E, N):
        im.putpixel((min(nn - 1, max(0, int((e_ + half) / cell))), min(nn - 1, max(0, int((half - n_) / cell)))), (255, 255, 255))
    os.makedirs(os.path.join(HERE, "..", "docs", "tmp_preview", "terrain"), exist_ok=True)
    im.save(os.path.join(HERE, "..", "docs", "tmp_preview", "terrain", f"{track}_georef.png"))


if __name__ == "__main__":
    force = "--force" in sys.argv
    for t in [a for a in sys.argv[1:] if not a.startswith("--")]:
        try:
            fit(t, force)
        except SystemExit as e:
            print(f"{t}: {e}", flush=True)
