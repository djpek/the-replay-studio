#!/usr/bin/env python3
"""Fit a whole-track .glb onto LMU replay driving lines (v2).

usage: align_track2.py track.glb "<current params>" --road asph,groove path1.csv [path2.csv ...]

Starts from the current tracks.txt transform and refines yaw, offset and a
uniform scale so that every car sample sits ON the model's road surface:
  - the road triangles are sampled densely (0.5 m) into a point cloud,
  - cost = distance from each car sample to the nearest road point (2D),
    plus how far the car's height is from the road height under it,
  - robust (capped) costs, Nelder-Mead.
Prints the new tracks.txt parameters and the before/after errors.
"""
import json
import math
import re
import struct
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, __import__('os').path.dirname(__file__))
from align_track import node_matrix  # noqa: E402


def road_samples(path, keys, step=0.5):
    d = open(path, 'rb').read()
    n = struct.unpack_from('<I', d, 12)[0]
    j = json.loads(d[20:20 + n])
    off = 20 + n
    bl = struct.unpack_from('<I', d, off)[0]
    binc = d[off + 8:off + 8 + bl]
    mats = [m.get('name', '').lower() for m in j['materials']]

    def arr(ai, comps, dtype):
        a = j['accessors'][ai]
        bv = j['bufferViews'][a['bufferView']]
        s = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        size = np.dtype(dtype).itemsize * comps
        st = bv.get('byteStride', size)
        raw = binc[s:s + st * (a['count'] - 1) + size]
        return np.ndarray((a['count'], comps), dtype, raw, strides=(st, np.dtype(dtype).itemsize)).astype(np.float64 if dtype == '<f4' else np.int64)

    world = {}

    def walk(i, parent):
        m = parent @ node_matrix(j['nodes'][i])
        world[i] = m
        for c in j['nodes'][i].get('children', []):
            walk(c, m)

    for r in j['scenes'][j.get('scene', 0)]['nodes']:
        walk(r, np.eye(4))
    out = []
    for i, m in world.items():
        mi = j['nodes'][i].get('mesh')
        if mi is None:
            continue
        for p in j['meshes'][mi]['primitives']:
            if not any(k in (mats[p['material']] if 'material' in p else '') for k in keys):
                continue
            v = arr(p['attributes']['POSITION'], 3, '<f4')
            v = (m[:3, :3] @ v.T).T + m[:3, 3]
            ia = j['accessors'][p['indices']]
            dt = {5121: '<u1', 5123: '<u2', 5125: '<u4'}[ia['componentType']]
            idx = arr(p['indices'], 1, dt).reshape(-1, 3)
            A, B, C = v[idx[:, 0]], v[idx[:, 1]], v[idx[:, 2]]
            # samples per triangle from its longest edge
            L = np.maximum(np.linalg.norm(B - A, axis=1), np.linalg.norm(C - A, axis=1))
            k = np.clip((L / step).astype(int), 1, 60)
            for kk in np.unique(k):
                sel = k == kk
                u, w = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1))
                ok = (u + w) <= kk
                u = u[ok] / kk
                w = w[ok] / kk
                pts = A[sel, None, :] + u[None, :, None] * (B - A)[sel, None, :] + w[None, :, None] * (C - A)[sel, None, :]
                out.append(pts.reshape(-1, 3))
    return np.concatenate(out)


def transform(pts, yaw_deg, mirror, tx, ty, tz, s):
    p = pts.copy()
    if mirror:
        p[:, 0] *= -1
    p *= s
    b = math.radians(yaw_deg)
    c, sn = math.cos(b), math.sin(b)
    x = c * p[:, 0] + sn * p[:, 2]
    z = -sn * p[:, 0] + c * p[:, 2]
    return np.c_[x + tx, p[:, 1] + ty, z + tz]


def main():
    args = sys.argv[1:]
    keys = ['asph', 'groove']
    if '--road' in args:
        i = args.index('--road')
        keys = args[i + 1].lower().split(',')
        del args[i:i + 2]
    glb, params, csvs = args[0], args[1], args[2:]
    kv = dict(re.findall(r'(\w+)=([^\s]+)', params))
    yaw0 = float(kv.get('yaw', 0))
    mirror = kv.get('mirror_x', '0') == '1'
    t0 = [float(v) for v in kv.get('offset', '0,0,0').split(',')]
    s0 = float(kv.get('scale', 1))

    road = road_samples(glb, keys)
    # thin to ~0.4 m
    key = np.floor(road[:, [0, 2]] / 0.4).astype(np.int64)
    _, ui = np.unique(key, axis=0, return_index=True)
    road = road[ui]
    cars = []
    for c in csvs:
        a = np.loadtxt(c, delimiter=',', skiprows=1, ndmin=2)
        if len(a) < 50:
            continue
        p = np.c_[a[:, 1], a[:, 2], -a[:, 3]]
        # only samples at racing speed (skip garage/pits) every ~1.5 m
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(a[:, 0]), 1e-3)
        p = p[1:][v > 25]
        k2 = np.floor(p[:, [0, 2]] / 1.5).astype(np.int64)
        _, u2 = np.unique(k2, axis=0, return_index=True)
        cars.append(p[u2])
    car = np.concatenate(cars)
    print(f'road samples {len(road)}, car samples {len(car)}', file=sys.stderr)

    # Move the car points into model space instead of transforming the road
    # every step: inverse transform of the cars.
    tree = cKDTree(road[:, [0, 2]])

    def to_model(x):
        yaw, tx, ty, tz, s = x[0], x[1], t0[1], x[3], x[4]
        p = car - np.array([tx, ty, tz])
        b = math.radians(yaw)
        c, sn = math.cos(b), math.sin(b)
        mx = c * p[:, 0] - sn * p[:, 2]
        mz = sn * p[:, 0] + c * p[:, 2]
        q = np.c_[mx, p[:, 1], mz] / s
        if mirror:
            q[:, 0] *= -1
        return q

    def errors(x):
        q = to_model(x)
        d, i = tree.query(q[:, [0, 2]], distance_upper_bound=20)
        d = np.where(np.isfinite(d), d, 20.0)
        ii = np.minimum(i, len(road) - 1)
        dy = q[:, 1] - road[ii, 1]
        return d * x[4], dy * x[4]

    def cost(x):
        d, dy = errors(x)
        dy = dy - np.median(dy)  # cars ride ~0.3 m above the surface
        return np.mean(np.minimum(d, 4.0) ** 2) + 0.5 * np.mean(np.minimum(np.abs(dy), 2.0) ** 2)

    x0 = np.array([yaw0, t0[0], t0[1], t0[2], s0])
    d0, _ = errors(x0)
    best = None
    for jit in [0, 0.15, -0.15]:
        xs = x0 + np.array([jit, 0, 0, 0, 0])
        r = minimize(cost, xs, method='Nelder-Mead',
                     options={'xatol': 1e-3, 'fatol': 1e-5, 'maxiter': 4000, 'initial_simplex': None})
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    d1, dy1 = errors(x)
    ty = t0[1] + np.median(dy1)  # dy = car - road at the old height: move the model by it
    pct = lambda d: ' / '.join(f'{v:.2f}' for v in np.percentile(d, [50, 90, 99]))
    print(f'off-road distance (m) p50/p90/p99  before: {pct(d0)}   after: {pct(d1)}', file=sys.stderr)
    print(f'scale {x[4]:.5f}', file=sys.stderr)
    sc = f' scale={x[4]:.5f}' if abs(x[4] - 1) > 2e-4 else ''
    print(f'yaw={x[0]:.4f} mirror_x={int(mirror)} offset={x[1]:.3f},{ty:.3f},{x[3]:.3f}{sc}')


if __name__ == '__main__':
    main()
