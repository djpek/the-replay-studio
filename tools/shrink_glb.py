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


def main():
    args = sys.argv[1:]
    mx = 2048
    if '--max' in args:
        i = args.index('--max')
        mx = int(args[i + 1])
        del args[i:i + 2]
    src, dst = args
    d = open(src, 'rb').read()
    jl = struct.unpack_from('<I', d, 12)[0]
    j = json.loads(d[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack_from('<I', d, off)[0]
    binc = d[off + 8:off + 8 + bl]
    views = j['bufferViews']
    image_views = {im['bufferView']: k for k, im in enumerate(j.get('images', [])) if 'bufferView' in im}

    out = bytearray()
    new_views = []
    before = after = 0
    for vi, bv in enumerate(views):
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
