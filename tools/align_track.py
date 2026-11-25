#!/usr/bin/env python3
"""Line up a whole-track .glb model with LMU replay coordinates.

usage: align_track.py <track.glb> <path.csv> [--road asphalt,groove,marbles]

<path.csv> comes from `vcrdump <replay> --path <car id>` (LMU coordinates).
Finds yaw + mirror + offset that put the model's road surface under the cars'
driving line, and prints the transform for models/tracks.txt.
Needs numpy + scipy.
"""
import json, math, struct, sys
import numpy as np
from scipy.spatial import cKDTree


def quat_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def node_matrix(nd):
    if 'matrix' in nd:
        return np.array(nd['matrix'], dtype=float).reshape(4, 4).T
    m = np.eye(4)
    s = np.diag(nd.get('scale', [1, 1, 1]))
    m[:3, :3] = quat_mat(nd.get('rotation', [0, 0, 0, 1])) @ s
    m[:3, 3] = nd.get('translation', [0, 0, 0])
    return m


def road_points(path, keys):
    d = open(path, 'rb').read()
    n = struct.unpack_from('<I', d, 12)[0]
    j = json.loads(d[20:20 + n])
    off = 20 + n
    blen, _ = struct.unpack_from('<I4s', d, off)
    binc = d[off + 8:off + 8 + blen]
    mats = [m.get('name', '').lower() for m in j['materials']]
    world = {}

    def walk(i, parent):
        m = parent @ node_matrix(j['nodes'][i])
        world[i] = m
        for c in j['nodes'][i].get('children', []):
            walk(c, m)

    for r in j['scenes'][j.get('scene', 0)]['nodes']:
        walk(r, np.eye(4))
    pts = []
    for i, m in world.items():
        mi = j['nodes'][i].get('mesh')
        if mi is None:
            continue
        for p in j['meshes'][mi]['primitives']:
            name = mats[p['material']] if 'material' in p else ''
            if not any(k in name for k in keys):
                continue
            a = j['accessors'][p['attributes']['POSITION']]
            bv = j['bufferViews'][a['bufferView']]
            start = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
            stride = bv.get('byteStride', 12)
            raw = binc[start:start + stride * (a['count'] - 1) + 12]
            v = np.ndarray((a['count'], 3), dtype='<f4', buffer=raw, strides=(stride, 4)).astype(float)
            pts.append((m[:3, :3] @ v.T).T + m[:3, 3])
    return np.concatenate(pts)


def thin(p, cell):
    k = np.floor(p[:, [0, 2]] / cell).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return p[idx]


def fit2d(src, dst):
    """Best rotation + translation (2D Kabsch) mapping src -> dst."""
    cs, cd = src.mean(0), dst.mean(0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[1] *= -1
        r = vt.T @ u.T
    return r, cd - r @ cs


def main():
    glb, csv = sys.argv[1], sys.argv[2]
    keys = ['asphalt', 'groove', 'marbles']
    if '--road' in sys.argv:
        keys = sys.argv[sys.argv.index('--road') + 1].lower().split(',')
    road = thin(road_points(glb, keys), 1.0)
    lmu = np.loadtxt(csv, delimiter=',', skiprows=1)[:, 1:4]
    path = thin(np.c_[lmu[:, 0], lmu[:, 1], -lmu[:, 2]], 3.0)  # Bevy space
    r2, p2 = road[:, [0, 2]], path[:, [0, 2]]
    print(f'road points {len(road)}, path points {len(path)}', file=sys.stderr)
    print(f'extent road {np.ptp(r2, 0).round(0)} path {np.ptp(p2, 0).round(0)}', file=sys.stderr)
    tree = cKDTree(p2)
    best = None
    for mirror in (False, True):
        src0 = r2 * ([-1, 1] if mirror else [1, 1])
        for deg in range(0, 360, 5):
            a = math.radians(deg)
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            cur = src0 @ R.T
            cur = cur + (p2.mean(0) - cur.mean(0))
            for _ in range(30):
                dist, idx = tree.query(cur, distance_upper_bound=40)
                ok = np.isfinite(dist)
                if ok.sum() < 50:
                    break
                Ri, ti = fit2d(cur[ok], p2[idx[ok]])
                cur = cur @ Ri.T + ti
            dd, _ = cKDTree(cur).query(p2)
            score = np.median(dd)
            if best is None or score < best[0]:
                best = (score, mirror, cur)
    score, mirror, cur = best
    src0 = r2 * ([-1, 1] if mirror else [1, 1])
    R, t = fit2d(src0, cur)
    full = road.copy()
    if mirror:
        full[:, 0] *= -1
    xz = full[:, [0, 2]] @ R.T + t
    dd, idx = cKDTree(xz).query(p2)
    dy = np.median(path[:, 1] - full[idx, 1])
    p90 = np.percentile(dd, 90)
    print(f'median error {score:.2f} m, 90% {p90:.2f} m, mirror={mirror}', file=sys.stderr)
    # x' = R00 x + R01 z + tx, z' = R10 x + R11 z + tz; Bevy Ry(b): x' = cos b x + sin b z
    b = math.atan2(R[0, 1], R[0, 0])
    print(f'yaw={math.degrees(b):.3f} mirror_x={int(mirror)} offset={t[0]:.3f},{dy:.3f},{t[1]:.3f}')


if __name__ == '__main__':
    main()
