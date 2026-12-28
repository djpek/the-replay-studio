#!/usr/bin/env python3
"""Measure, per LMU car model, how high its replay position sits above the
road (the game's reference point), using game tracks in game coordinates.
Writes models/lmu/ride_height.json: {car folder: metres}.

usage: ride_heights_all.py [max replays per track]"""
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import places  # noqa: E402
from align_track2 import road_samples  # noqa: E402
from prep_lmu import REPLAYS, VCRDUMP, replay_info  # noqa: E402

KEYS = ["road", "rdnew", "rdrunoff", "rmbl", "conc", "asph", "tarmac", "track"]
per_track = int(sys.argv[1]) if len(sys.argv) > 1 else 2
idx = places.load(os.path.join(REPO, "models/lmu/index.json"))
out_path = os.path.join(REPO, "models/lmu/ride_height.json")
heights = defaultdict(list)
by_track = defaultdict(list)
for f in sorted(glob.glob(os.path.join(REPLAYS, "*R1*.Vcr"))) + sorted(glob.glob(os.path.join(REPLAYS, "*.Vcr"))):
    try:
        loc, vehs = replay_info(f)
    except Exception:  # noqa: BLE001
        continue
    if loc and loc.upper() in idx["tracks"] and f not in by_track[loc.upper()] and len(by_track[loc.upper()]) < per_track:
        by_track[loc.upper()].append(f)
for loc, files in sorted(by_track.items()):
    glb = idx["tracks"][loc]["glb"]
    try:
        road = road_samples(glb, KEYS)
    except Exception as e:  # noqa: BLE001
        print(f"{loc}: {e}")
        continue
    tree = cKDTree(road[:, [0, 2]])
    for rep in files:
        out = subprocess.run([VCRDUMP, rep], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.match(r"\s*\[\s*(\d+)\]\s+#\S+\s+.*?\s{2,}.*?\s{2,}(\S+)\s+samples", line)
            if not m:
                continue
            e = idx["vehicles"].get(m.group(2).upper())
            if not e:
                continue
            csv = subprocess.run([VCRDUMP, rep, "--path", m.group(1)], capture_output=True, text=True).stdout.splitlines()[1:]
            p = np.array([[float(x) for x in l.split(",")[1:4]] for l in csv[::25]]) if len(csv) > 50 else None
            if p is None or len(p) < 20:
                continue
            q = np.c_[p[:, 0], p[:, 1], -p[:, 2]]
            d, k = tree.query(q[:, [0, 2]])
            ok = d < 0.5
            if ok.sum() < 50:
                continue
            dy = np.median(q[ok, 1] - road[k[ok], 1])
            if 0.1 < dy < 0.8:  # skip cars parked in garages / on other levels
                heights[e["car"]].append(float(dy))
    print(f"{loc}: {len(files)} replays", flush=True)
res = {c: round(float(np.median(v)), 3) for c, v in sorted(heights.items())}
json.dump(res, open(out_path, "w"), indent=1)
for c, v in sorted(heights.items()):
    print(f"  {c:34} {res[c]:.3f}  (n={len(v)}, spread {np.std(v):.3f})")
