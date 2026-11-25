#!/usr/bin/env python3
"""Where do cars leave a track model's road?  Prints clusters of off-road
car samples (world coords) and which model materials are under them.

usage: offroad_diag.py track.glb "<params>" --road k1,k2 path1.csv [...]
"""
import json
import math
import re
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, __import__('os').path.dirname(__file__))
from align_track2 import road_samples  # noqa: E402


def main():
    a = sys.argv[1:]
    i = a.index('--road')
    keys = a[i + 1].lower().split(',')
    del a[i:i + 2]
    glb, params, csvs = a[0], a[1], a[2:]
    kv = dict(re.findall(r'(\w+)=([^\s]+)', params))
    yaw = float(kv.get('yaw', 0))
    mirror = kv.get('mirror_x', '0') == '1'
    t = np.array([float(v) for v in kv.get('offset', '0,0,0').split(',')])
    s = float(kv.get('scale', 1))

    d = open(glb, 'rb').read()
    n = struct.unpack_from('<I', d, 12)[0]
    mats = [m.get('name', '') for m in json.loads(d[20:20 + n])['materials']]

    # per-material samples (all materials) to see what is under the cars
    allp, alln = [], []
    for mi, name in enumerate(mats):
        try:
            p = road_samples(glb, [name.lower()], step=1.0) if name else None
        except Exception:
            p = None
        if p is None or len(p) == 0:
            continue
        k = np.floor(p[:, [0, 2]] / 0.7).astype(np.int64)
        _, u = np.unique(k, axis=0, return_index=True)
        allp.append(p[u])
        alln += [name] * len(u)
    allp = np.concatenate(allp)
    alln = np.array(alln)
    road = road_samples(glb, keys)
    rt = cKDTree(road[:, [0, 2]])
    at = cKDTree(allp[:, [0, 2]])

    pts = []
    for c in csvs:
        x = np.loadtxt(c, delimiter=',', skiprows=1, ndmin=2)
        p = np.c_[x[:, 1], x[:, 2], -x[:, 3]]
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(x[:, 0]), 1e-3)
        pts.append(np.c_[p[1:], v][::5])
    pts = np.concatenate(pts)
    q = pts[:, :3] - t
    b = math.radians(yaw)
    c_, sn = math.cos(b), math.sin(b)
    m = np.c_[c_ * q[:, 0] - sn * q[:, 2], q[:, 1], sn * q[:, 0] + c_ * q[:, 2]] / s
    if mirror:
        m[:, 0] *= -1
    dist, _ = rt.query(m[:, [0, 2]])
    off = dist > 2.0
    print(f'{off.sum()} of {len(m)} samples >2 m off road', file=sys.stderr)
    if not off.any():
        return
    P = pts[off]
    M = m[off]
    D = dist[off]
    # greedy clustering at 40 m
    left = np.ones(len(P), bool)
    while left.any():
        k = np.argmax(np.where(left, D, -1))
        near = left & (np.linalg.norm(P[:, [0, 2]] - P[k, [0, 2]], axis=1) < 40)
        _, ai = at.query(M[near][:, [0, 2]])
        names, cnt = np.unique(alln[ai], return_counts=True)
        top = ', '.join(f'{nm}:{ct}' for nm, ct in sorted(zip(names, cnt), key=lambda z: -z[1])[:4])
        print(f'at world x={P[k,0]:.0f} z={P[k,2]:.0f}: {near.sum()} samples, max {D[near].max():.1f} m, '
              f'speed {np.median(P[near,3]):.0f} m/s  under: {top}')
        left &= ~near


if __name__ == '__main__':
    main()
