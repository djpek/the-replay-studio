"""Where the whole-circuit maps (racing-line rubber rdt, track AO, grass splat)
sit in the world. TEXCOORD_1 is plain world X/Z in metres, so the game's shader
scales it; that scale isn't in the export. Fit it by lining the rubber map's
racing line up with where the replay's cars drove (track_pts: Blender X, Y).
Writes models/terrain/circuit_maps/<track>/fit.json:
  {"x0", "z0", "sx", "sz"}:  u = (x - x0) / sx,  v = (z - z0) / sz   (glTF x, z; v=0 at the image top)
python3 tools/circuit_map_fit.py Spa_2023 <track_pts.npy>
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize

track, pts = sys.argv[1], sys.argv[2]
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", "circuit_maps", track)
f = glob.glob(os.path.join(D, "*main_rdt*.png"))[0]
im = np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255.0
h, w = im.shape[:2]
red = im[:, :, 0] - 0.5 * im[:, :, 1]          # rubber line: red, not yellow
red = np.clip(red, 0, None)
blur = [ndi.gaussian_filter(red, s) for s in (24, 8, 2.5)]
if pts.endswith(".npy"):
    P = np.load(pts)
    x, z = P[:, 0].astype(np.float64), -P[:, 1].astype(np.float64)
else:
    # the whole road surface from the track model (every lap, every corner)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tree_placements import load_glb, accessor, node_mat
    g, b, bin0 = load_glb(os.path.join(D, "..", "..", "..", "lmu", "tracks", f"{track}.lite.glb"))
    mats = [m.get("name", "") for m in g["materials"]]
    xs_, zs_ = [], []

    def walk(i, T):
        n = g["nodes"][i]
        T = T @ node_mat(n)
        if "mesh" in n:
            for pr in g["meshes"][n["mesh"]]["primitives"]:
                if mats[pr.get("material", 0)] in ("ROADA_WET", "ROADB_WET", "ROADADARK_WET"):
                    V = accessor(g, b, bin0, pr["attributes"]["POSITION"]).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                    xs_.append(V[:, 0]); zs_.append(V[:, 2])
        for c in n.get("children", []):
            walk(c, T)
    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    x, z = np.concatenate(xs_), np.concatenate(zs_)
    print(len(x), "road vertices")
# image bounds of the rubber vs world bounds of the driving line: first guess
ys, xs = np.nonzero(red > 0.3 * red.max())
ib = (np.percentile(xs, 0.5), np.percentile(xs, 99.5), np.percentile(ys, 0.5), np.percentile(ys, 99.5))
wb = (np.percentile(x, 0.5), np.percentile(x, 99.5), np.percentile(z, 0.5), np.percentile(z, 99.5))


def score(p, img, fx, fz):
    x0, z0, sx, sz = p
    u = (x - x0) / sx
    v = (z - z0) / sz
    u = u if fx > 0 else 1 - u
    v = v if fz > 0 else 1 - v
    c = ndi.map_coordinates(img, [v * h, u * w], order=1, mode="constant")
    return -c.mean()


best = None
for fx in (1, -1):
    for fz in (1, -1):
        # pixel bounds -> world: sx = world width / (pixel width / w)
        sx = (wb[1] - wb[0]) / ((ib[1] - ib[0]) / w)
        sz = (wb[3] - wb[2]) / ((ib[3] - ib[2]) / h)
        u0 = ib[0] / w if fx > 0 else 1 - ib[1] / w
        v0 = ib[2] / h if fz > 0 else 1 - ib[3] / h
        p = np.array([wb[0] - u0 * sx, wb[2] - v0 * sz, sx, sz])
        for img in blur:
            r = minimize(score, p, args=(img, fx, fz), method="Nelder-Mead",
                         options={"xatol": 0.05, "fatol": 1e-6, "maxiter": 3000})
            p = r.x
        s = -score(p, blur[-1], fx, fz)
        print(f"flip x {fx:+d} z {fz:+d}: score {s:.3f}  x0 {p[0]:.1f} z0 {p[1]:.1f} sx {p[2]:.1f} sz {p[3]:.1f}")
        if best is None or s > best[0]:
            best = (s, p, fx, fz)
s, p, fx, fz = best
# store with flips folded into signed scales
x0, z0, sx, sz = p
if fx < 0:
    x0, sx = x0 + sx, -sx
if fz < 0:
    z0, sz = z0 + sz, -sz
json.dump({"x0": float(x0), "z0": float(z0), "sx": float(sx), "sz": float(sz), "score": float(s), "image_px": [w, h]}, open(os.path.join(D, "fit.json"), "w"), indent=1)
print("BEST", json.load(open(os.path.join(D, "fit.json"))))
# check picture: driving line over the rubber map
u = (x - x0) / sx
v = (z - z0) / sz
ov = (im * 255).astype(np.uint8).copy()
for a, b in zip((v * h).astype(int), (u * w).astype(int)):
    if 0 <= a < h and 0 <= b < w:
        ov[max(0, a - 2):a + 3, max(0, b - 2):b + 3] = (0, 255, 255)
Image.fromarray(ov).resize((w // 4, h // 4)).save(os.path.join(D, "fit_check.png"))
