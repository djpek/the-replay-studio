#!/usr/bin/env python3
"""How far above a game track's road surface each car's replay position sits.
usage: ride_height.py track.glb replay.Vcr --road k1,k2   (game-coordinate tracks)"""
import os
import re
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from align_track2 import road_samples  # noqa: E402

a = sys.argv[1:]
i = a.index("--road")
keys = a[i + 1].lower().split(",")
glb, rep = a[0], a[1]
road = road_samples(glb, keys)
tree = cKDTree(road[:, [0, 2]])
vcrdump = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/vcrdump")
out = subprocess.run([vcrdump, rep], capture_output=True, text=True).stdout
for line in out.splitlines():
    m = re.match(r"\s*\[\s*(\d+)\]\s+#\S+\s+.*?\s{2,}.*?\s{2,}(\S+)\s+samples", line)
    if not m:
        continue
    cid, veh = m.group(1), m.group(2)
    csv = subprocess.run([vcrdump, rep, "--path", cid], capture_output=True, text=True).stdout.splitlines()[1:]
    p = np.array([[float(x) for x in l.split(",")[1:4]] for l in csv[::25]])
    if len(p) < 20:
        continue
    q = np.c_[p[:, 0], p[:, 1], -p[:, 2]]
    d, k = tree.query(q[:, [0, 2]])
    ok = d < 0.5
    if ok.sum() < 10:
        continue
    dy = q[ok, 1] - road[k[ok], 1]
    print(f"{veh:28} n={ok.sum():5}  height above road: median {np.median(dy):.3f}  p10 {np.percentile(dy, 10):.3f}  p90 {np.percentile(dy, 90):.3f}")
