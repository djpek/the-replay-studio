#!/usr/bin/env python3
"""Quick facts about a (possibly huge) .glb without loading the binary chunk:
scene bounds from accessor min/max, node count, materials, top-level nodes.
usage: glb_info.py file.glb [--materials]"""
import json
import struct
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from align_track import node_matrix  # noqa: E402

f = open(sys.argv[1], "rb")
head = f.read(20)
n = struct.unpack_from("<I", head, 12)[0]
j = json.loads(f.read(n))
lo, hi = np.full(3, 1e18), np.full(3, -1e18)


def walk(i, M):
    global lo, hi
    nd = j["nodes"][i]
    M = M @ node_matrix(nd)
    if "mesh" in nd:
        for p in j["meshes"][nd["mesh"]]["primitives"]:
            a = j["accessors"][p["attributes"]["POSITION"]]
            if "min" not in a:
                continue
            c = np.array([[x, y, z] for x in (a["min"][0], a["max"][0]) for y in (a["min"][1], a["max"][1]) for z in (a["min"][2], a["max"][2])])
            w = (M[:3, :3] @ c.T).T + M[:3, 3]
            lo = np.minimum(lo, w.min(0))
            hi = np.maximum(hi, w.max(0))
    for c in nd.get("children", []):
        walk(c, M)


roots = j["scenes"][j.get("scene", 0)]["nodes"]
for r in roots:
    walk(r, np.eye(4))
print("nodes", len(j["nodes"]), "meshes", len(j.get("meshes", [])), "materials", len(j.get("materials", [])),
      "images", len(j.get("images", [])))
print("bounds min", lo.round(1), "max", hi.round(1))
print("roots", [j["nodes"][r].get("name") for r in roots][:10])
print("root transforms", [{k: v for k, v in j["nodes"][r].items() if k in ("translation", "rotation", "scale", "matrix")} for r in roots][:5])
if "--materials" in sys.argv:
    for m in j.get("materials", []):
        print("  ", m.get("name"))
