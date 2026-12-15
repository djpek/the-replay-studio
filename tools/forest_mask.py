"""Forest map around a track from OpenStreetMap (landuse=forest, natural=wood,
with leaf_type), on a 10 m grid in the render's (Blender) track coordinates,
kept clear of the track model's roads and pit lane.

Writes models/terrain/<track>_forest.npz:
  mask uint8 (ny, nx): 0 none, 1 needle-leaved, 2 broadleaved, 3 mixed/unknown
  origin [x0, y0, cell]
python3 tools/forest_mask.py Spa_2023 [half-size m]
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tree_placements import load_glb, accessor, node_mat  # noqa: E402

M = os.path.join(HERE, "..", "models")
track = sys.argv[1]
HALF = float(sys.argv[2]) if len(sys.argv) > 2 else 6000.0
CELL = 10.0
geo = json.load(open(os.path.join(M, "terrain", f"{track}.georef.json")))
osm = json.load(open(os.path.join(M, "terrain", "osm", f"{track}.json")))
th = math.radians(geo["rot_deg"])
c, s = math.cos(th), math.sin(th)


def to_xy(lat, lon):
    E = (lon - geo["lon0"]) * geo["kx"] - geo["tx"]
    N = (lat - geo["lat0"]) * geo["ky"] - geo["ty"]
    return c * E + s * N, (-s * E + c * N) * geo["mirror_y"]


n = int(2 * HALF / CELL)
x0 = y0 = -HALF
img = Image.new("L", (n, n), 0)
dr = ImageDraw.Draw(img)


def px(lat, lon):
    X, Y = to_xy(lat, lon)
    return ((X - x0) / CELL, (Y - y0) / CELL)


KIND = {"needleleaved": 1, "broadleaved": 2}
forests = 0
for e in osm["elements"]:
    t = e.get("tags", {})
    if not (t.get("landuse") == "forest" or t.get("natural") == "wood"):
        continue
    k = KIND.get(t.get("leaf_type"), 3)
    outer, inner = [], []
    if "geometry" in e:
        outer.append(e["geometry"])
    for m in e.get("members", []):
        if "geometry" in m:
            (inner if m.get("role") == "inner" else outer).append(m["geometry"])
    for ring in outer:
        pts = [px(p["lat"], p["lon"]) for p in ring if p]
        if len(pts) >= 3:
            dr.polygon(pts, fill=k)
            forests += 1
    for ring in inner:
        pts = [px(p["lat"], p["lon"]) for p in ring if p]
        if len(pts) >= 3:
            dr.polygon(pts, fill=0)
# hedgerow / avenue trees and single mapped trees: value 4 = one tree per cell (the render)
singles = 0
for e in osm["elements"]:
    t = e.get("tags", {})
    if t.get("natural") == "tree_row" and "geometry" in e:
        pts = [px(p["lat"], p["lon"]) for p in e["geometry"] if p]
        if len(pts) >= 2:
            dr.line(pts, fill=4, width=1)
            singles += len(pts)
    elif t.get("natural") == "tree" and "lat" in e:
        x, y = px(e["lat"], e["lon"])
        if 0 <= x < n and 0 <= y < n and img.getpixel((int(x), int(y))) == 0:
            img.putpixel((int(x), int(y)), 4)
            singles += 1
mask = np.asarray(img).copy()
# tree cover OSM doesn't map (parks, gardens, field edges): where the 30 m surface model is
# rough like a canopy and nothing is mapped, mixed trees. Buildings are cut out below.
if os.environ.get("FOREST_FROM_DSM", "1") != "0":
    from dem import load_dem
    ii, jj = np.meshgrid(np.arange(n), np.arange(n))
    Xc, Yc = x0 + (ii + 0.5) * CELL, y0 + (jj + 0.5) * CELL
    Yg = Yc * geo["mirror_y"]
    E = c * Xc - s * Yg + geo["tx"]
    N = s * Xc + c * Yg + geo["ty"]
    la, lo_ = geo["lat0"] + N / geo["ky"], geo["lon0"] + E / geo["kx"]
    A, lt, ll, dla, dlo = load_dem(la.min() - .01, la.max() + .01, lo_.min() - .01, lo_.max() + .01)
    rough = ndi.uniform_filter(np.abs(A - ndi.uniform_filter(A, 3)), 3)
    rr = ndi.map_coordinates(rough, [(lt - la) / dla - .5, (lo_ - ll) / dlo - .5], order=1)
    canopy = rr > float(os.environ.get("FOREST_DSM_ROUGH", "1.2"))
    bimg = Image.new("1", (n, n), 0)
    bdr = ImageDraw.Draw(bimg)
    for e in osm["elements"]:
        if "building" in e.get("tags", {}) and "geometry" in e:
            pts = [px(p["lat"], p["lon"]) for p in e["geometry"] if p]
            if len(pts) >= 3:
                bdr.polygon(pts, fill=1)
    built = ndi.binary_dilation(np.asarray(bimg, bool), iterations=1)
    add = canopy & (mask == 0) & ~built
    mask[add] = 3
    print(f"  surface-model canopy adds {add.sum() * CELL * CELL / 1e4:.0f} ha of unmapped trees", flush=True)
# row 0 of the image is y0 (we drew with y increasing downward = +Y)

# keep clear of the track model's roads, run-off, pits and car parks
g, b, bin0 = load_glb(os.path.join(M, "lmu", "tracks", f"{track}.lite.glb"))
mats = [m.get("name", "") for m in g["materials"]]
road = np.zeros_like(mask, dtype=bool)


def walk(i, T):
    nd = g["nodes"][i]
    T = T @ node_mat(nd)
    if "mesh" in nd:
        for pr in g["meshes"][nd["mesh"]]["primitives"]:
            mn = mats[pr.get("material", 0)].upper()
            if mn.startswith(("ROAD", "RD", "PIT", "TSO_PARKING", "CONC", "GRVL", "CURB", "RMBL")):
                V = accessor(g, b, bin0, pr["attributes"]["POSITION"]).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                X, Y = V[:, 0], -V[:, 2]          # glTF -> Blender
                ix = ((X - x0) / CELL).astype(int)
                iy = ((Y - y0) / CELL).astype(int)
                ok = (ix >= 0) & (iy >= 0) & (ix < n) & (iy < n)
                road[iy[ok], ix[ok]] = True
    for ch in nd.get("children", []):
        walk(ch, T)


for r in g["scenes"][g.get("scene", 0)]["nodes"]:
    walk(r, np.eye(4))
clear = ndi.binary_dilation(road, iterations=3)       # 30 m from any road / pit surface
mask[clear] = 0
out = os.path.join(M, "terrain", f"{track}_forest.npz")
np.savez_compressed(out, mask=mask, origin=np.array([x0, y0, CELL]))
cnt = np.bincount(mask.ravel(), minlength=5)
print(f"{track}: {forests} forest outlines -> forest {cnt[1:4].sum() * CELL * CELL / 1e4:.0f} ha "
      f"(needle {cnt[1] * 1e-2:.0f}, broad {cnt[2] * 1e-2:.0f}, mixed/unknown {cnt[3] * 1e-2:.0f} ha); "
      f"{cnt[4]} single/row tree cells; {road.sum() * 1e-2:.0f} ha of road cells kept clear -> {os.path.normpath(out)}")
im = np.zeros((n, n, 3), np.uint8)
im[mask == 1] = (20, 80, 40)
im[mask == 2] = (90, 160, 60)
im[mask == 3] = (60, 120, 50)
im[mask == 4] = (200, 220, 80)
im[road] = (255, 255, 255)
Image.fromarray(im[::-1]).resize((n // 2, n // 2)).save(os.path.join(HERE, "..", "docs", "tmp_preview", "terrain", f"{track}_forest.png"))
