#!/usr/bin/env python3
"""Lowest point of a car .glb's tyres (y, model space) and the nodes found.
usage: tyre_ground.py car.glb [-v]"""
import json
import re
import struct
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from align_track import node_matrix  # noqa: E402

TYRE = re.compile(r"(TIRE|TYRE)", re.I)


def tyre_ground(path, verbose=False):
    f = open(path, "rb")
    n = struct.unpack_from("<I", f.read(20), 12)[0]
    j = json.loads(f.read(n))
    found = []
    allmin = 1e9

    def walk(i, M, tyre):
        nonlocal allmin
        nd = j["nodes"][i]
        M = M @ node_matrix(nd)
        name = nd.get("name", "")
        tyre = tyre or bool(TYRE.search(name))
        if "mesh" in nd:
            for p in j["meshes"][nd["mesh"]]["primitives"]:
                a = j["accessors"][p["attributes"]["POSITION"]]
                c = np.array([[x, y, z] for x in (a["min"][0], a["max"][0]) for y in (a["min"][1], a["max"][1]) for z in (a["min"][2], a["max"][2])])
                y = ((M[:3, :3] @ c.T).T + M[:3, 3])[:, 1].min()
                allmin = min(allmin, y)
                if tyre:
                    found.append((name, round(float(y), 3)))
        for ch in nd.get("children", []):
            walk(ch, M, tyre)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4), False)
    if verbose:
        print(found[:20], "overall min", round(allmin, 3))
    if found:
        ys = sorted(y for _, y in found)
        return float(np.median(ys[: max(1, len(ys) // 2)]))  # the lower half: tyre bottoms
    return float(allmin)


if __name__ == "__main__":
    print(round(tyre_ground(sys.argv[1], "-v" in sys.argv), 3))
