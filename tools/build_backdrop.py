"""Real-terrain backdrop for a track: hills and forest out to ~24 km from the
Copernicus 30 m surface model (it includes the tree canopy, so forested
ridgelines get real tree silhouettes), lined up with the track by
models/terrain/<track>.georef.json (fit from replay car heights).

Inside the area the track model covers, the backdrop sits as smoothed ground
a little under the game's own terrain (fills gaps, never pokes through); it
blends to the full surface model outside. Each vertex also gets 'forest'
(0..1, from how rough the canopy is at 30 m) for the material.

Writes models/terrain/<track>_backdrop.npz: verts (float32 N x 3, Blender
track coords), tris (int32 M x 3), forest (float16 N).

python3 tools/build_backdrop.py Spa_2023 [track glb for the inner footprint]
"""
import json, math, os, sys
import numpy as np
import tifffile
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")


def load_dem(lat_lo, lat_hi, lon_lo, lon_hi):
    """Mosaic of the 1-degree Copernicus tiles covering the box: (array, lat_top, lon_left, dlat, dlon)."""
    rows = []
    for lat in range(int(math.floor(lat_hi)), int(math.floor(lat_lo)) - 1, -1):
        row = []
        for lon in range(int(math.floor(lon_lo)), int(math.floor(lon_hi)) + 1):
            f = os.path.join(MODELS, "terrain", "dem",
                             f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif")
            row.append(tifffile.imread(f).astype(np.float32))
        rows.append(np.hstack(row))
    A = np.vstack(rows)
    lat_top = int(math.floor(lat_hi)) + 1
    lon_left = int(math.floor(lon_lo))
    return A, lat_top, lon_left, 1 / 3600.0, (int(math.floor(lon_hi)) + 1 - lon_left) / A.shape[1]


def inner_box(glb):
    """Extent of the track model's own detailed meshes (not its far terrain / sky)."""
    sys.path.insert(0, HERE)
    import struct
    f = open(glb, "rb")
    f.read(12)
    clen, _ = struct.unpack("<II", f.read(8))
    g = json.loads(f.read(clen))
    acc = g["accessors"]

    def mat(n):
        M = np.eye(4)
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M[:3, :3] = R * np.array(n.get("scale", [1, 1, 1]))
        M[:3, 3] = n.get("translation", [0, 0, 0])
        return M
    lo, hi = np.array([1e9, 1e9]), np.array([-1e9, -1e9])

    def walk(i, P):
        nonlocal lo, hi
        n = g["nodes"][i]
        M = P @ mat(n)
        nm = n.get("name", "").lower()
        if "mesh" in n and "terrainfar" not in nm and "sky" not in nm:
            pts = []
            for pr in g["meshes"][n["mesh"]]["primitives"]:
                a = acc[pr["attributes"]["POSITION"]]
                for cx in (a["min"][0], a["max"][0]):
                    for cz in (a["min"][2], a["max"][2]):
                        p = M @ np.array([cx, 0, cz, 1.0])
                        pts.append((p[0], -p[2]))
            pts = np.array(pts)
            if (pts.max(0) - pts.min(0)).max() < 4000:
                lo = np.minimum(lo, pts.min(0))
                hi = np.maximum(hi, pts.max(0))
        for c in n.get("children", []):
            walk(c, M)
    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return lo, hi


def main():
    track = sys.argv[1]
    glb = sys.argv[2] if len(sys.argv) > 2 else os.path.join(MODELS, "lmu", "tracks", f"{track}.lite.glb")
    geo = json.load(open(os.path.join(MODELS, "terrain", f"{track}.georef.json")))
    th = math.radians(geo["rot_deg"])
    c, s = math.cos(th), math.sin(th)

    def to_en(X, Y):
        Y = Y * geo["mirror_y"]
        return c * X - s * Y + geo["tx"], s * X + c * Y + geo["ty"]

    R_OUT = float(os.environ.get("BACKDROP_RADIUS", "24000"))
    lat0, lon0, kx, ky = geo["lat0"], geo["lon0"], geo["kx"], geo["ky"]
    pad = R_OUT * 1.5
    A, lat_top, lon_left, dlat, dlon = load_dem(lat0 - pad / ky, lat0 + pad / ky, lon0 - pad / kx, lon0 + pad / kx)
    # forest: canopy roughness at 30 m, averaged over ~250 m and squashed to 0..1
    rough = ndi.uniform_filter(np.abs(A - ndi.uniform_filter(A, 3)), 7)
    forest = np.clip((rough - 0.55) / 0.9, 0, 1).astype(np.float32)
    ground = ndi.grey_opening(A, size=(11, 15))          # ~330 m opening: the ground under the canopy
    ground = ndi.uniform_filter(ground, 9)

    def sample(F, X, Y):
        E, N = to_en(X, Y)
        lat = lat0 + N / ky
        lon = lon0 + E / kx
        r = (lat_top - lat) / dlat - 0.5
        q = (lon - lon_left) / dlon - 0.5
        return ndi.map_coordinates(F, [r.ravel(), q.ravel()], order=1, mode="nearest").reshape(X.shape)

    lo, hi = inner_box(glb)
    lo, hi = lo - 60.0, hi + 60.0
    print(f"track model's own meshes cover X {lo[0]:.0f}..{hi[0]:.0f}, Y {lo[1]:.0f}..{hi[1]:.0f}", flush=True)
    cx, cy = (lo + hi) / 2

    verts, tris, fz = [], [], []

    def grid(step, half, hole=None, sink=0.0):
        xs = np.arange(cx - half, cx + half + 0.1, step)
        ys = np.arange(cy - half, cy + half + 0.1, step)
        X, Y = np.meshgrid(xs, ys)
        h = sample(A, X, Y)
        gd = sample(ground, X, Y) - 2.0
        # inside the track model: smoothed ground under it, blending out over 400 m
        dx = np.maximum(np.maximum(lo[0] - X, X - hi[0]), 0)
        dy = np.maximum(np.maximum(lo[1] - Y, Y - hi[1]), 0)
        w = np.clip(np.hypot(dx, dy) / 400.0, 0, 1)
        w = w * w * (3 - 2 * w)
        Z = gd + (h - gd) * w - geo["dz"] - sink
        F = sample(forest, X, Y)
        nr, nc = X.shape
        base = sum(len(v) for v in verts)
        verts.append(np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32))
        fz.append(F.ravel().astype(np.float16))
        i = np.arange(nr * nc).reshape(nr, nc)
        a, b, cc, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
        keep = np.ones(a.shape, bool)
        if hole is not None:
            mx = (X[:-1, :-1] + X[1:, 1:]) / 2
            my = (Y[:-1, :-1] + Y[1:, 1:]) / 2
            keep = (np.abs(mx - cx) > hole) | (np.abs(my - cy) > hole)
        t = np.concatenate([np.stack([a, b, d], -1)[keep], np.stack([a, d, cc], -1)[keep]]) + base
        tris.append(t.astype(np.int32))
        print(f"  grid {step:.0f} m: {nr * nc} verts, {len(t)} tris", flush=True)

    NEAR = float(os.environ.get("BACKDROP_NEAR", "7020"))
    grid(30.0, NEAR)
    grid(120.0, R_OUT, hole=NEAR - 120.0, sink=3.0)
    V = np.concatenate(verts)
    # forest map on a 60 m grid in track coords, for colouring the game's own
    # far terrain without touching its shape
    FS, FH = 60.0, 12000.0
    gx = np.arange(cx - FH, cx + FH + 0.1, FS)
    gy = np.arange(cy - FH, cy + FH + 0.1, FS)
    GX, GY = np.meshgrid(gx, gy)
    fgrid = sample(forest, GX, GY).astype(np.float16)
    out = os.path.join(MODELS, "terrain", f"{track}_backdrop.npz")
    np.savez_compressed(out, verts=V, tris=np.concatenate(tris), forest=np.concatenate(fz),
                        fgrid=fgrid, fgrid_origin=np.array([gx[0], gy[0], FS]))
    print(f"{len(V)} verts -> {os.path.normpath(out)} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
