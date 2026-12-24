"""Kerb surfaces of the game tracks for the studio's kerb shake: models/lmu/tracks/<location>.kerbs
(x, z of each triangle's three corners as f32). The studio keeps no track meshes in memory.

  python3 kerb_tris.py [LOCATION ...]      (default: every track that has none yet)
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_track2 import node_matrix

DIR = Path(__file__).resolve().parent.parent / "models/lmu/tracks"
KEYS = ("rmbl", "curb", "kerb", "rumbl")
LOOSE = ("grvl", "gravel", "sand", "trap")         # -> <location>.loose, for the render time estimate


def triangles(path, keys=KEYS):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = memoryview(d)[28 + n:]
    mats = [m.get("name", "").lower() for m in j["materials"]]

    def arr(ai, comps, dt):
        a = j["accessors"][ai]
        v = j["bufferViews"][a["bufferView"]]
        size = np.dtype(dt).itemsize * comps
        st = v.get("byteStride", size)
        s = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray((a["count"], comps), dt, b[s:s + st * (a["count"] - 1) + size], strides=(st, np.dtype(dt).itemsize))

    out, todo = [], [(i, np.eye(4)) for i in j["scenes"][j.get("scene", 0)]["nodes"]]
    while todo:
        i, m = todo.pop()
        nd = j["nodes"][i]
        m = m @ node_matrix(nd)
        todo += [(c, m) for c in nd.get("children", [])]
        for p in j["meshes"][nd["mesh"]]["primitives"] if "mesh" in nd else ():
            if "material" in p and any(k in mats[p["material"]] for k in keys):
                v = arr(p["attributes"]["POSITION"], 3, "<f4").astype(float) @ m[:3, :3].T + m[:3, 3]
                dt = {5121: "<u1", 5123: "<u2", 5125: "<u4"}[j["accessors"][p["indices"]]["componentType"]]
                out.append(v[arr(p["indices"], 1, dt).reshape(-1, 3)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


if __name__ == "__main__":
    want = sys.argv[1:]
    for f in sorted(DIR.glob("*.lite.glb")):
        loc = f.name[:-9]
        for kind, keys in (("kerbs", KEYS), ("loose", LOOSE)):
            o = DIR / f"{loc}.{kind}"
            if want and loc not in want or o.exists() and o.stat().st_mtime > f.stat().st_mtime:
                continue
            t = triangles(f, keys)
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])             # leave out the vertical sides
            ln = np.linalg.norm(n, axis=1)
            t = t[(ln > 1e-6) & (np.abs(n[:, 1]) > 0.5 * np.maximum(ln, 1e-9))]
            o.write_bytes(t[:, :, [0, 2]].astype("<f4").tobytes())
            print(f"{loc:24s} {len(t):7d} {kind} triangles", flush=True)
