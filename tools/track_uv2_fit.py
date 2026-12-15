"""Fit the track's second UV set (TEXCOORD_1: the whole-circuit maps - grass
splat, racing-line rubber, track AO) as a planar projection of world X/Z, from
the .lite.glb (which kept it; the render's .blend lost it). Prints the fit
error per material and writes models/terrain/<track>.uv2.json:
  {"u": [ax, az, c], "v": [bx, bz, d]}  in glTF coords (x, z) -> uv2
python3 tools/track_uv2_fit.py Spa_2023
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tree_placements import load_glb, accessor, node_mat  # noqa: E402

track = sys.argv[1]
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
g, b, bin0 = load_glb(os.path.join(M, "lmu", "tracks", f"{track}.lite.glb"))
mats = [m.get("name", "") for m in g["materials"]]
per = {}


def walk(i, P):
    n = g["nodes"][i]
    T = P @ node_mat(n)
    if "mesh" in n:
        for p in g["meshes"][n["mesh"]]["primitives"]:
            a = p["attributes"]
            if "TEXCOORD_1" not in a:
                continue
            V = accessor(g, b, bin0, a["POSITION"]).astype(np.float64)
            V = V @ T[:3, :3].T + T[:3, 3]
            U = accessor(g, b, bin0, a["TEXCOORD_1"]).astype(np.float64)
            k = mats[p.get("material", 0)]
            sel = np.random.default_rng(0).choice(len(V), min(len(V), 4000), replace=False)
            per.setdefault(k, []).append((V[sel], U[sel]))
    for c in n.get("children", []):
        walk(c, T)


for r in g["scenes"][g.get("scene", 0)]["nodes"]:
    walk(r, np.eye(4))
allX, allU = [], []
for k in ("ROADA_WET", "TERRAIN_GRASS", "RDRUNOFFA_WET", "TERRAIN_OUTER", "GRVL_MAIN"):
    if k not in per:
        continue
    X = np.concatenate([v for v, _ in per[k]])
    U = np.concatenate([u for _, u in per[k]])
    A = np.c_[X[:, 0], X[:, 2], np.ones(len(X))]
    cu, *_ = np.linalg.lstsq(A, U[:, 0], rcond=None)
    cvv, *_ = np.linalg.lstsq(A, U[:, 1], rcond=None)
    err = np.abs(np.c_[A @ cu, A @ cvv] - U).max(0)
    print(f"{k:16s} n={len(X):6d} u={cu.round(7)} v={cvv.round(7)} max err {err.round(5)}  uv range {U.min(0).round(3)}..{U.max(0).round(3)}")
    allX.append(X)
    allU.append(U)
X = np.concatenate(allX)
U = np.concatenate(allU)
A = np.c_[X[:, 0], X[:, 2], np.ones(len(X))]
cu, *_ = np.linalg.lstsq(A, U[:, 0], rcond=None)
cvv, *_ = np.linalg.lstsq(A, U[:, 1], rcond=None)
err = np.abs(np.c_[A @ cu, A @ cvv] - U)
print("ALL", "u", cu, "v", cvv, "err 99%", np.percentile(err, 99, axis=0), "max", err.max(0))
json.dump({"u": cu.tolist(), "v": cvv.tolist()}, open(os.path.join(M, "terrain", f"{track}.uv2.json"), "w"))
