#!/usr/bin/env python3
"""Where the bytes are in a .glb: geometry per node-name group and per vertex
attribute. usage: glb_weight.py file.glb"""
import json
import re
import struct
import sys
from collections import Counter

f = open(sys.argv[1], "rb")
n = struct.unpack_from("<I", f.read(20), 12)[0]
j = json.loads(f.read(n))
acc, bvs = j["accessors"], j["bufferViews"]
SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
CT = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}


def nbytes(i):
    a = acc[i]
    return a["count"] * SIZE[a["type"]] * CT[a["componentType"]]


mesh_bytes, mesh_tris = {}, {}
attr = Counter()
for mi, m in enumerate(j["meshes"]):
    b, t = 0, 0
    for p in m["primitives"]:
        for k, a in p["attributes"].items():
            s = nbytes(a)
            attr[k] += s
            b += s
        if "indices" in p:
            s = nbytes(p["indices"])
            attr["indices"] += s
            b += s
            t += acc[p["indices"]]["count"] // 3
    mesh_bytes[mi], mesh_tris[mi] = b, t
groups, gtris, gcount = Counter(), Counter(), Counter()
for nd in j["nodes"]:
    if "mesh" in nd:
        g = re.sub(r"[_\-. ]?\d+$", "", nd.get("name", "?"))
        g = re.sub(r"(_LOD\d|\d+)$", "", g)
        groups[g] += mesh_bytes[nd["mesh"]]
        gtris[g] += mesh_tris[nd["mesh"]]
        gcount[g] += 1
img = sum(bvs[i["bufferView"]]["byteLength"] for i in j.get("images", []) if "bufferView" in i)
print(f"geometry {sum(mesh_bytes.values()) / 1e6:.0f} MB, {sum(mesh_tris.values()) / 1e6:.1f} M tris; images {img / 1e6:.0f} MB")
print("by attribute:", ", ".join(f"{k} {v / 1e6:.0f}MB" for k, v in attr.most_common()))
print("top groups:")
for g, b in groups.most_common(40):
    print(f"  {b / 1e6:7.1f} MB {gtris[g] / 1e3:8.0f}k tris  x{gcount[g]:<4} {g}")
