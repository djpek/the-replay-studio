#!/usr/bin/env python3
"""Print size, ground height, wheel centres and licence of car .glb files (for cars.txt)."""
import json, struct, sys, numpy as np, os
sys.path.insert(0, os.path.dirname(__file__))
from align_track import node_matrix
for g in sys.argv[1:]:
    d = open(g, 'rb').read(); n = struct.unpack_from('<I', d, 12)[0]; j = json.loads(d[20:20 + n])
    lo, hi = np.full(3, 1e9), np.full(3, -1e9); wheels = {}
    def walk(i, M, tag):
        global lo, hi
        nd = j['nodes'][i]; M = M @ node_matrix(nd); nm = nd.get('name', '').upper()
        for k in ('WHEEL_LF', 'WHEEL_RF', 'WHEEL_LR', 'WHEEL_RR'):
            if nm.startswith(k): tag = k
        if 'mesh' in nd:
            for p in j['meshes'][nd['mesh']]['primitives']:
                a = j['accessors'][p['attributes']['POSITION']]
                c = np.array([[x, y, z] for x in (a['min'][0], a['max'][0]) for y in (a['min'][1], a['max'][1]) for z in (a['min'][2], a['max'][2])])
                w = (M[:3, :3] @ c.T).T + M[:3, 3]
                lo = np.minimum(lo, w.min(0)); hi = np.maximum(hi, w.max(0))
                if tag: wheels.setdefault(tag, []).append(w.mean(0))
        for c in nd.get('children', []): walk(c, M, tag)
    for r in j['scenes'][j.get('scene', 0)]['nodes']: walk(r, np.eye(4), None)
    ex = j['asset'].get('extras', {})
    print(os.path.basename(g), 'size', (hi - lo).round(3), 'min', lo.round(3))
    print('   ', ex.get('author', '?'), '|', ex.get('license', '?'))
    for k, v in sorted(wheels.items()): print('   ', k, np.mean(v, 0).round(3))
