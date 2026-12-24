#!/usr/bin/env python3
"""Scanned trees without their shards: making the lighter versions melted thin branches together into flat sheets of bark,
some of them metres wide, hanging in the crowns as dark jagged shapes. A branch is never this wide away from the trunk.
Drops those triangles from models/pbr/trees/*_lod0.glb and *_lod1.glb themselves (nothing else in the files changes).

  python3 clean_trees.py BACKUP_DIR"""
import glob, json, os, re, shutil, struct, sys
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pbr", "trees")
WIDE = 0.08
for f in sorted(glob.glob(D + "/*_lod[01].glb")):
    d = bytearray(open(f, "rb").read())
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    base = 28 + n
    if any("EXT_meshopt" in e or "draco" in e for e in j.get("extensionsUsed", [])):
        print(os.path.basename(f), "is packed, left alone")
        continue
    gone = area = 0
    for nd in j["nodes"]:
        if "mesh" not in nd:
            continue
        sc = np.array(nd.get("scale", [1, 1, 1]), float)
        for p in j["meshes"][nd["mesh"]]["primitives"]:
            if not re.search("bark|branch|trunk", j["materials"][p["material"]].get("name", ""), re.I) or "indices" not in p:
                continue
            a, v = j["accessors"][p["attributes"]["POSITION"]], None
            v = j["bufferViews"][a["bufferView"]]
            if a["componentType"] != 5126:
                continue
            st = v.get("byteStride", 12)
            o = base + v.get("byteOffset", 0) + a.get("byteOffset", 0)
            co = np.ndarray((a["count"], 3), "<f4", bytes(d[o:o + st * (a["count"] - 1) + 12]), strides=(st, 4)).astype(float) * sc
            i = j["accessors"][p["indices"]]
            v = j["bufferViews"][i["bufferView"]]
            dt = np.dtype({5121: "<u1", 5123: "<u2", 5125: "<u4"}[i["componentType"]])
            o = base + v.get("byteOffset", 0) + i.get("byteOffset", 0)
            t = np.frombuffer(bytes(d[o:o + dt.itemsize * i["count"]]), dt).reshape(-1, 3)
            q = co[t]
            side = np.linalg.norm(q - np.roll(q, 1, 1), axis=2).max(1)
            ar = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
            out = np.linalg.norm(q[..., [0, 2]], axis=2)
            flat = np.linalg.norm(q[..., [0, 2]] - np.roll(q, 1, 1)[..., [0, 2]], axis=2).max(1)
            # away from the trunk, or reaching out from it further than a trunk's own faces are wide
            bad = (ar / np.maximum(side, 1e-6) > WIDE) & ((np.linalg.norm(q.mean(1)[:, [0, 2]], axis=1) > 0.5) | (out.max(1) > 0.5) & (flat > 0.4))
            if not bad.any():
                continue
            t = t[~bad]
            d[o:o + t.nbytes] = t.tobytes()
            i["count"] = int(t.size)
            i.pop("min", None), i.pop("max", None)
            gone += int(bad.sum())
            area += ar[bad].sum() / 2
    if gone:
        os.makedirs(sys.argv[1], exist_ok=True)
        if not os.path.exists(os.path.join(sys.argv[1], os.path.basename(f))):
            shutil.copy2(f, sys.argv[1])
        js = json.dumps(j, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        out = bytearray(d[:12]) + struct.pack("<II", len(js), 0x4E4F534A) + js + d[20 + n:]
        struct.pack_into("<I", out, 8, len(out))
        with open(f + ".tmp", "wb") as h:
            h.write(out)
        os.replace(f + ".tmp", f)
    print(f"{os.path.basename(f):42s} {gone:6d} sheets gone, {area:7.1f} m2", flush=True)
