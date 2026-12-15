#!/usr/bin/env python3
"""Buildings around a track from OpenStreetMap, the way BeamNG.earth does it:
each footprint extruded to its tagged height (height / building:levels, else a
typical height for its type), flat roofs on big buildings, pitched roofs on
small houses. Only outside the area the game's own track model covers (the
game already has the circuit's buildings).

Writes models/terrain/<track>_buildings.npz (Blender track coords):
  verts float32 (N, 3)  z relative to the building's base
  tris  int32 (M, 3)
  bid   int32 (N,)      building index per vertex
  part  uint8 (M,)      0 wall, 1 roof
  centre float32 (B, 3) footprint centre x, y and the surface-model ground z
  kind  uint8 (B,)      0 house, 1 apartments/commercial, 2 industrial/farm, 3 other
  levels float32 (B,)   storeys (for window rows)

python3 tools/osm_buildings.py Spa_2023
"""
import json
import math
import os
import random
import re
import struct
import sys

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tree_placements import load_glb, accessor, node_mat  # noqa: E402
from dem import load_dem  # noqa: E402

M = os.path.join(HERE, "..", "models")
HOUSE = {"house", "detached", "semidetached_house", "terrace", "bungalow", "residential", "cabin", "hut", "garage",
         "garages", "shed", "farm", "static_caravan"}
TALL = {"apartments", "commercial", "retail", "office", "hotel", "civic", "public", "school", "university", "hospital",
        "church", "cathedral", "dormitory"}
INDUSTRIAL = {"industrial", "warehouse", "barn", "farm_auxiliary", "hangar", "manufacture", "service", "storage_tank",
              "greenhouse", "cowshed", "stable", "transportation"}


def num(v):
    m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(v or ""))
    return float(m.group(1).replace(",", ".")) if m else None


def model_cover(track, cell=20.0):
    """Cells where the track model has its own (non-far-terrain, non-sky) geometry."""
    g, b, bin0 = load_glb(os.path.join(M, "lmu", "tracks", f"{track}.lite.glb"))
    pts = []

    def walk(i, T):
        nd = g["nodes"][i]
        T = T @ node_mat(nd)
        nm = nd.get("name", "").lower()
        if "mesh" in nd and "terrainfar" not in nm and "sky" not in nm:
            for pr in g["meshes"][nd["mesh"]]["primitives"]:
                mn = g["materials"][pr.get("material", 0)].get("name", "").upper() if "materials" in g else ""
                if mn.startswith(("TERRAIN", "SKY", "CLOUD")) or "DISTANT" in mn or "OUTER" in mn and "TERRAIN" in mn:
                    continue
                V = accessor(g, b, bin0, pr["attributes"]["POSITION"]).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                ext = V.max(0) - V.min(0)
                if max(ext[0], ext[2]) > 6000:
                    continue
                pts.append(np.c_[V[:, 0], -V[:, 2]])
        for ch in nd.get("children", []):
            walk(ch, T)
    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    P = np.concatenate(pts)
    lo = P.min(0) - 100
    n = ((P.max(0) + 100 - lo) / cell).astype(int) + 1
    mask = np.zeros((n[1], n[0]), bool)
    ij = ((P - lo) / cell).astype(int)
    mask[ij[:, 1], ij[:, 0]] = True
    mask = ndi.binary_closing(mask, iterations=2) | mask
    mask = ndi.binary_dilation(mask, iterations=1)
    return mask, lo, cell


def main(track):
    geo = json.load(open(os.path.join(M, "terrain", f"{track}.georef.json")))
    osm = json.load(open(os.path.join(M, "terrain", "osm", f"{track}.json")))
    th = math.radians(geo["rot_deg"])
    c, s = math.cos(th), math.sin(th)
    mir = geo["mirror_y"]

    def to_xy(lat, lon):
        E = (lon - geo["lon0"]) * geo["kx"] - geo["tx"]
        N = (lat - geo["lat0"]) * geo["ky"] - geo["ty"]
        X = c * E + s * N
        Y = -s * E + c * N
        return X, Y * mir

    mask, lo, cell = model_cover(track)

    def covered(x, y):
        i, j = int((x - lo[0]) / cell), int((y - lo[1]) / cell)
        return 0 <= j < mask.shape[0] and 0 <= i < mask.shape[1] and mask[j, i]

    rings = []
    for e in osm["elements"]:
        t = e.get("tags", {})
        if "building" not in t or t.get("building") in ("roof", "no", "construction", "ruins") or "geometry" not in e:
            continue
        g = e["geometry"]
        if len(g) < 4:
            continue
        xy = np.array([to_xy(p["lat"], p["lon"]) for p in g])
        if np.hypot(*(xy[0] - xy[-1])) < 0.01:
            xy = xy[:-1]
        if len(xy) < 3:
            continue
        cx, cy = xy.mean(0)
        if covered(cx, cy) or any(covered(x, y) for x, y in xy[:: max(1, len(xy) // 6)]):
            continue
        area = 0.5 * (np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
        if abs(area) < 12 or abs(area) > 60000:
            continue
        if area < 0:
            xy = xy[::-1]
        rings.append((xy, abs(area), t))
    print(f"{track}: {len(rings)} buildings outside the track model", flush=True)
    if not rings:
        return
    # ground height from the surface model's bare-ground estimate (the render snaps to its terrain later)
    allp = np.concatenate([r[0] for r in rings])
    E = c * allp[:, 0] - s * allp[:, 1] * mir + geo["tx"]
    N = s * allp[:, 0] + c * allp[:, 1] * mir + geo["ty"]
    lat, lon = geo["lat0"] + N / geo["ky"], geo["lon0"] + E / geo["kx"]
    A, lat_top, lon_left, dlat, dlon = load_dem(lat.min() - 0.01, lat.max() + 0.01, lon.min() - 0.01, lon.max() + 0.01)
    ground = ndi.grey_opening(A, size=(5, 5))

    def gz(xy):
        E = c * xy[:, 0] - s * xy[:, 1] * mir + geo["tx"]
        N = s * xy[:, 0] + c * xy[:, 1] * mir + geo["ty"]
        la, lo_ = geo["lat0"] + N / geo["ky"], geo["lon0"] + E / geo["kx"]
        return ndi.map_coordinates(ground, [(lat_top - la) / dlat - 0.5, (lo_ - lon_left) / dlon - 0.5], order=1) - geo["dz"]

    rnd = random.Random(7)
    V, T, BID, PART, CEN, KIND, LEV = [], [], [], [], [], [], []
    nv = 0
    for bi, (xy, area, t) in enumerate(rings):
        typ = t.get("building", "yes")
        lv = num(t.get("building:levels"))
        h = num(t.get("height")) or num(t.get("building:height"))
        kind = 0 if typ in HOUSE else 1 if typ in TALL else 2 if typ in INDUSTRIAL else 3
        if kind == 3 and area < 220:
            kind = 0
        if h is None:
            if lv is None:
                lv = {0: rnd.choice((1, 2, 2, 2, 3)), 1: rnd.choice((3, 4, 5)), 2: 1, 3: rnd.choice((1, 2, 2, 3))}[kind]
            h = lv * (3.0 if kind != 2 else 6.5) + (0.6 if kind == 0 else 0.3)
        if lv is None:
            lv = max(1, round(h / (3.0 if kind != 2 else 6.5)))
        h = float(min(h, 250.0))
        roof = t.get("roof:shape", "")
        pitched = (roof in ("gabled", "hipped", "pyramidal") or (not roof and kind == 0 and area < 300)) and len(xy) <= 12
        base = float(np.min(gz(xy)))
        n = len(xy)
        bot = np.c_[xy, np.full(n, -0.8)]           # a little into the ground on slopes
        top = np.c_[xy, np.full(n, h)]
        V += [bot, top]
        idx = np.arange(n)
        a, b2 = idx, (idx + 1) % n
        T.append(np.c_[nv + a, nv + b2, nv + n + b2])
        T.append(np.c_[nv + a, nv + n + b2, nv + n + a])
        PART += [0] * (2 * n)
        nv += 2 * n
        if pitched:
            # ridge along the long axis of the footprint's oriented box
            C = xy.mean(0)
            U, S_, Vt = np.linalg.svd(xy - C, full_matrices=False)
            ax = Vt[0]
            proj = (xy - C) @ ax
            ridge_h = h + min(4.5, 0.35 * float(np.ptp((xy - C) @ Vt[1])))
            r0 = C + ax * proj.min() * 0.75
            r1 = C + ax * proj.max() * 0.75
            V.append(np.array([[r0[0], r0[1], ridge_h], [r1[0], r1[1], ridge_h]]))
            ri0, ri1 = nv, nv + 1
            top_i = nv - n + idx
            for k in range(n):
                p, q = xy[k], xy[(k + 1) % n]
                rp = ri0 if (p - C) @ ax < 0 else ri1
                rq = ri0 if (q - C) @ ax < 0 else ri1
                if rp == rq:
                    T.append(np.array([[top_i[k], top_i[(k + 1) % n], rp]]))
                    PART.append(1)
                else:
                    T.append(np.array([[top_i[k], top_i[(k + 1) % n], rq], [top_i[k], rq, rp]]))
                    PART += [1, 1]
            nv += 2
            BID += [bi] * (2 * n + 2)
        else:
            # flat roof: fan from the centre (fine for the convex-ish OSM footprints at a distance)
            C = xy.mean(0)
            V.append(np.array([[C[0], C[1], h]]))
            ci = nv
            top_i = nv - n + idx
            T.append(np.c_[top_i, np.roll(top_i, -1), np.full(n, ci)])
            PART += [1] * n
            nv += 1
            BID += [bi] * (2 * n + 1)
        CEN.append((xy[:, 0].mean(), xy[:, 1].mean(), base))
        KIND.append(kind)
        LEV.append(lv)
    out = os.path.join(M, "terrain", f"{track}_buildings.npz")
    np.savez_compressed(out, verts=np.concatenate(V).astype(np.float32), tris=np.concatenate(T).astype(np.int32),
                        bid=np.array(BID, np.int32), part=np.array(PART, np.uint8),
                        centre=np.array(CEN, np.float32), kind=np.array(KIND, np.uint8), levels=np.array(LEV, np.float32))
    print(f"  {nv} verts, {sum(len(t) for t in T)} tris -> {os.path.normpath(out)} ({os.path.getsize(out) / 1e6:.1f} MB)",
          flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
