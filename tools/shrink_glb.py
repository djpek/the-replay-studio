#!/usr/bin/env python3
"""Downscale the textures embedded in a .glb (geometry untouched).

usage: shrink_glb.py in.glb out.glb [--max 2048]

Textures larger than --max are resized; opaque ones are stored as JPEG,
ones with real transparency as PNG. Cuts RAM/VRAM a lot for 4K car models.
"""
import io
import json
import struct
import sys

from PIL import Image

KEEP_ATTRS = {'POSITION', 'NORMAL', 'TANGENT', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'JOINTS_0', 'WEIGHTS_0'}


def strip_unused(j):
    """Drop vertex attributes the live view never uses (extra UV sets, second
    colour set) and the accessors only they used."""
    for m in j.get('meshes', []):
        for p in m['primitives']:
            p['attributes'] = {k: v for k, v in p['attributes'].items() if k in KEEP_ATTRS}
            for t in p.get('targets', []):
                for k in list(t):
                    if k not in KEEP_ATTRS:
                        del t[k]
    for mat in j.get('materials', []):
        def fix(t):
            if isinstance(t, dict) and t.get('texCoord', 0) > 1:
                t['texCoord'] = 0
        for k in ('normalTexture', 'occlusionTexture', 'emissiveTexture'):
            fix(mat.get(k))
        pb = mat.get('pbrMetallicRoughness', {})
        for k in ('baseColorTexture', 'metallicRoughnessTexture'):
            fix(pb.get(k))
    used = set()
    for m in j.get('meshes', []):
        for p in m['primitives']:
            used.update(p['attributes'].values())
            if 'indices' in p:
                used.add(p['indices'])
            for t in p.get('targets', []):
                used.update(t.values())
    for sk in j.get('skins', []):
        if 'inverseBindMatrices' in sk:
            used.add(sk['inverseBindMatrices'])
    for an in j.get('animations', []):
        for smp in an.get('samplers', []):
            used.update((smp['input'], smp['output']))
    acc = j.get('accessors', [])
    remap = {}
    new = []
    for i, a in enumerate(acc):
        if i in used:
            remap[i] = len(new)
            new.append(a)
    j['accessors'] = new
    for m in j.get('meshes', []):
        for p in m['primitives']:
            p['attributes'] = {k: remap[v] for k, v in p['attributes'].items()}
            if 'indices' in p:
                p['indices'] = remap[p['indices']]
            p['targets'] = [{k: remap[v] for k, v in t.items()} for t in p.get('targets', [])] or None
            if p['targets'] is None:
                del p['targets']
    for sk in j.get('skins', []):
        if 'inverseBindMatrices' in sk:
            sk['inverseBindMatrices'] = remap[sk['inverseBindMatrices']]
    for an in j.get('animations', []):
        for smp in an.get('samplers', []):
            smp['input'], smp['output'] = remap[smp['input']], remap[smp['output']]


def used_views(j):
    v = {a['bufferView'] for a in j.get('accessors', []) if 'bufferView' in a}
    v |= {im['bufferView'] for im in j.get('images', []) if 'bufferView' in im}
    return v


def main():
    args = sys.argv[1:]
    mx = 2048
    if '--max' in args:
        i = args.index('--max')
        mx = int(args[i + 1])
        del args[i:i + 2]
    strip = '--strip' in args
    if strip:
        args.remove('--strip')
    src, dst = args
    d = open(src, 'rb').read()
    jl = struct.unpack_from('<I', d, 12)[0]
    j = json.loads(d[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack_from('<I', d, off)[0]
    binc = d[off + 8:off + 8 + bl]
    if strip:
        strip_unused(j)
    views = j['bufferViews']
    image_views = {im['bufferView']: k for k, im in enumerate(j.get('images', [])) if 'bufferView' in im}

    out = bytearray()
    new_views = []
    before = after = 0
    keep = used_views(j)
    remap = {}
    for vi, bv in enumerate(views):
        if vi not in keep:
            continue
        remap[vi] = len(new_views)
        s = bv.get('byteOffset', 0)
        blob = binc[s:s + bv['byteLength']]
        if vi in image_views:
            im_meta = j['images'][image_views[vi]]
            before += len(blob)
            try:
                im = Image.open(io.BytesIO(blob))
                im.load()
                if max(im.size) > mx:
                    k = mx / max(im.size)
                    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
                    alpha = im.mode in ('RGBA', 'LA') and im.getchannel('A').getextrema()[0] < 250
                    b = io.BytesIO()
                    if alpha:
                        im.convert('RGBA').save(b, 'PNG', optimize=True)
                        im_meta['mimeType'] = 'image/png'
                    else:
                        im.convert('RGB').save(b, 'JPEG', quality=90)
                        im_meta['mimeType'] = 'image/jpeg'
                    blob = b.getvalue()
            except Exception as e:  # noqa: BLE001
                print(f'kept image {vi} as is: {e}', file=sys.stderr)
            after += len(blob)
        while len(out) % 4:
            out.append(0)
        nb = dict(bv)
        nb['byteOffset'] = len(out)
        nb['byteLength'] = len(blob)
        nb['buffer'] = 0
        out += blob
        new_views.append(nb)
    while len(out) % 4:
        out.append(0)
    j['bufferViews'] = new_views
    for a in j.get('accessors', []):
        if 'bufferView' in a:
            a['bufferView'] = remap[a['bufferView']]
    for im in j.get('images', []):
        if 'bufferView' in im:
            im['bufferView'] = remap[im['bufferView']]
    j['buffers'] = [{'byteLength': len(out)}]
    js = json.dumps(j).encode()
    js += b' ' * ((-len(js)) % 4)
    with open(dst, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(out)))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(struct.pack('<I4s', len(out), b'BIN\0'))
        f.write(bytes(out))
    print(f'{src}: images {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
