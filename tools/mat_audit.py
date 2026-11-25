#!/usr/bin/env python3
"""List a .glb's materials: triangle count, base colour factor/texture, alpha.
usage: mat_audit.py model.glb"""
import json
import struct
import sys
from collections import Counter

d = open(sys.argv[1], 'rb').read()
n = struct.unpack_from('<I', d, 12)[0]
j = json.loads(d[20:20 + n])
tris = Counter()
for m in j.get('meshes', []):
    for p in m['primitives']:
        k = p.get('material', -1)
        c = j['accessors'][p['indices']]['count'] // 3 if 'indices' in p else 0
        tris[k] += c
for i, m in enumerate(j.get('materials', [])):
    pb = m.get('pbrMetallicRoughness', {})
    t = pb.get('baseColorTexture', {}).get('index')
    img = ''
    if t is not None:
        src = j['textures'][t].get('source')
        im = j['images'][src] if src is not None else {}
        img = im.get('name') or im.get('uri') or f'image{src}'
    f = pb.get('baseColorFactor')
    print(f"{tris[i]:>8} tris  {m.get('name','')[:34]:34} tex={img[:40]:40} "
          f"factor={[round(x, 2) for x in f] if f else '-'} metal={pb.get('metallicFactor', 1)} "
          f"alpha={m.get('alphaMode', 'OPAQUE')}")
