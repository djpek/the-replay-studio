#!/usr/bin/env python3
"""Convert unencrypted Assetto Corsa .kn5 files into one .glb.

usage: kn5_to_glb.py out.glb file1.kn5 [file2.kn5 ...] [--max-tex 2048]

- Meshes are merged per material in world space (far fewer draw calls).
- Invisible meshes and AC_ helper objects are skipped.
- DDS/PNG textures are decoded with Pillow, downscaled to --max-tex and
  stored as JPEG (opaque) or PNG (with alpha).
- AC is left-handed (DirectX); X is negated so the result is a normal
  right-handed glTF with correct face winding.

Only for mods you're allowed to convert (free / your own). Encrypted kn5s
can't be read and are reported as such.
"""
import io
import json
import struct
import sys
from collections import defaultdict

import numpy as np
from PIL import Image


class R:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def take(self, n):
        b = self.d[self.p:self.p + n]
        if len(b) < n:
            raise EOFError
        self.p += n
        return b

    def u8(self):
        return self.take(1)[0]

    def i32(self):
        return struct.unpack('<i', self.take(4))[0]

    def f32(self):
        return struct.unpack('<f', self.take(4))[0]

    def s(self):
        return self.take(self.i32()).decode('utf-8', 'replace')


def read_kn5(path):
    d = open(path, 'rb').read()
    r = R(d)
    if r.take(6) != b'sc6969':
        raise ValueError('not a kn5 (or encrypted)')
    ver = r.i32()
    if ver > 5:
        r.i32()
    textures = {}
    for _ in range(r.i32()):
        r.i32()
        name = r.s()
        textures[name] = r.take(r.i32())
    materials = []
    for _ in range(r.i32()):
        name = r.s()
        shader = r.s()
        blend = r.u8()
        alpha_test = r.u8()
        r.i32()
        props = {}
        for _ in range(r.i32()):
            pn = r.s()
            props[pn] = r.f32()
            r.take(36)
        samplers = {}
        for _ in range(r.i32()):
            sn = r.s()
            r.i32()
            samplers[sn] = r.s()
        materials.append(dict(name=name, shader=shader, blend=blend, alpha_test=alpha_test, props=props, samplers=samplers))

    meshes = []  # (material id, world positions, normals, uvs, indices)

    def node(parent):
        typ = r.i32()
        name = r.s()
        nchild = r.i32()
        r.u8()
        world = parent
        if typ == 1:
            m = np.array(struct.unpack('<16f', r.take(64)), dtype=np.float64).reshape(4, 4)
            world = m @ parent  # row-vector convention
        elif typ in (2, 3):
            r.u8()
            visible = r.u8()
            r.u8()
            if typ == 3:
                for _ in range(r.i32()):
                    r.s()
                    r.take(64)
            nv = r.i32()
            stride = 44 if typ == 2 else 76
            vb = np.frombuffer(r.take(nv * stride), dtype='<f4').reshape(nv, stride // 4)
            ni = r.i32()
            idx = np.frombuffer(r.take(ni * 2), dtype='<u2').astype(np.uint32)
            mat = r.i32()
            r.i32()
            r.take(8)
            if typ == 2:
                r.take(16)
                r.u8()
            if visible and not name.upper().startswith('AC_') and nv and ni:
                pos = np.c_[vb[:, 0:3], np.ones(nv)] @ parent
                nrm = vb[:, 3:6] @ parent[:3, :3]
                meshes.append((mat, pos[:, :3], nrm, vb[:, 6:8].copy(), idx))
        for _ in range(nchild):
            node(world)

    node(np.eye(4))
    return textures, materials, meshes


def encode_tex(raw, max_size):
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:  # noqa: BLE001
        return None, False
    if max(im.size) > max_size:
        k = max_size / max(im.size)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
    has_alpha = im.mode in ('RGBA', 'LA') and im.getchannel('A').getextrema()[0] < 250
    out = io.BytesIO()
    if has_alpha:
        im.convert('RGBA').save(out, 'PNG', optimize=True)
        return (out.getvalue(), 'image/png'), True
    im.convert('RGB').save(out, 'JPEG', quality=88)
    return (out.getvalue(), 'image/jpeg'), False


def main():
    args = sys.argv[1:]
    max_tex = 2048
    if '--max-tex' in args:
        i = args.index('--max-tex')
        max_tex = int(args[i + 1])
        del args[i:i + 2]
    out_path, files = args[0], args[1:]

    # material key -> merged geometry
    groups = defaultdict(lambda: {'pos': [], 'nrm': [], 'uv': [], 'idx': [], 'n': 0})
    mat_info = {}
    tex_raw = {}
    for f in files:
        try:
            textures, materials, meshes = read_kn5(f)
        except Exception as e:  # noqa: BLE001
            print(f'skip {f}: {e}', file=sys.stderr)
            continue
        tex_raw.update(textures)
        tris = 0
        for mat, pos, nrm, uv, idx in meshes:
            m = materials[mat] if mat < len(materials) else {'name': 'default', 'samplers': {}, 'blend': 0, 'alpha_test': 0, 'shader': ''}
            key = m['name']
            mat_info.setdefault(key, m)
            g = groups[key]
            g['pos'].append(pos)
            g['nrm'].append(nrm)
            g['uv'].append(uv)
            g['idx'].append(idx + g['n'])
            g['n'] += len(pos)
            tris += len(idx) // 3
        print(f'{f}: {len(meshes)} meshes, {tris} triangles, {len(textures)} textures', file=sys.stderr)

    bin_parts = []
    offset = 0

    def add(blob, align=4):
        nonlocal offset
        pad = (-offset) % align
        if pad:
            bin_parts.append(b'\0' * pad)
            offset += pad
        start = offset
        bin_parts.append(blob)
        offset += len(blob)
        return start, len(blob)

    gl = {'asset': {'version': '2.0', 'generator': 'lmu-replay-studio kn5_to_glb'},
          'buffers': [], 'bufferViews': [], 'accessors': [], 'meshes': [], 'nodes': [],
          'materials': [], 'textures': [], 'images': [], 'samplers': [{'wrapS': 10497, 'wrapT': 10497}],
          'scenes': [{'nodes': []}], 'scene': 0}

    def view(blob, target=None):
        s, n = add(blob)
        bv = {'buffer': 0, 'byteOffset': s, 'byteLength': n}
        if target:
            bv['target'] = target
        gl['bufferViews'].append(bv)
        return len(gl['bufferViews']) - 1

    def accessor(arr, typ, comp, target, minmax=False):
        bv = view(arr.tobytes(), target)
        a = {'bufferView': bv, 'componentType': comp, 'count': len(arr), 'type': typ}
        if minmax:
            a['min'] = arr.min(0).tolist()
            a['max'] = arr.max(0).tolist()
        gl['accessors'].append(a)
        return len(gl['accessors']) - 1

    tex_index = {}

    def texture(name):
        if name in tex_index:
            return tex_index[name]
        raw = tex_raw.get(name)
        if raw is None:
            tex_index[name] = (None, False)
            return tex_index[name]
        enc, alpha = encode_tex(raw, max_tex)
        if enc is None:
            tex_index[name] = (None, False)
            return tex_index[name]
        blob, mime = enc
        bv = view(blob)
        gl['images'].append({'bufferView': bv, 'mimeType': mime, 'name': name})
        gl['textures'].append({'source': len(gl['images']) - 1, 'sampler': 0})
        tex_index[name] = (len(gl['textures']) - 1, alpha)
        return tex_index[name]

    total = 0
    for key, g in groups.items():
        m = mat_info[key]
        pos = np.concatenate(g['pos']).astype(np.float32)
        nrm = np.concatenate(g['nrm']).astype(np.float32)
        uv = np.concatenate(g['uv']).astype(np.float32)
        idx = np.concatenate(g['idx']).astype(np.uint32)
        pos[:, 0] *= -1
        nrm[:, 0] *= -1
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-6), np.array([0, 1, 0], np.float32))
        total += len(idx) // 3
        attrs = {'POSITION': accessor(pos, 'VEC3', 5126, 34962, True),
                 'NORMAL': accessor(nrm, 'VEC3', 5126, 34962),
                 'TEXCOORD_0': accessor(uv, 'VEC2', 5126, 34962)}
        ind = accessor(idx, 'SCALAR', 5125, 34963)
        mat = {'name': key, 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 0.85}}
        diff = m['samplers'].get('txDiffuse')
        if diff:
            ti, alpha = texture(diff)
            if ti is not None:
                mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': ti}
                if m.get('alpha_test') or (alpha and m.get('blend') == 0 and 'tree' in key.lower()):
                    mat['alphaMode'] = 'MASK'
                    mat['alphaCutoff'] = 0.4
                    mat['doubleSided'] = True
                elif m.get('blend'):
                    mat['alphaMode'] = 'BLEND'
                    mat['doubleSided'] = True
        ksd = m['props'].get('ksDiffuse')
        if ksd is not None and not diff:
            v = min(1.0, max(0.0, ksd))
            mat['pbrMetallicRoughness']['baseColorFactor'] = [v, v, v, 1.0]
        gl['materials'].append(mat)
        gl['meshes'].append({'name': key, 'primitives': [{'attributes': attrs, 'indices': ind, 'material': len(gl['materials']) - 1}]})
        gl['nodes'].append({'name': key, 'mesh': len(gl['meshes']) - 1})
        gl['scenes'][0]['nodes'].append(len(gl['nodes']) - 1)

    binary = b''.join(bin_parts)
    binary += b'\0' * ((-len(binary)) % 4)
    gl['buffers'].append({'byteLength': len(binary)})
    js = json.dumps(gl).encode()
    js += b' ' * ((-len(js)) % 4)
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(struct.pack('<I4s', len(binary), b'BIN\0'))
        f.write(binary)
    print(f'wrote {out_path}: {len(groups)} materials, {total} triangles, {len(gl["images"])} textures, {len(binary) / 1e6:.0f} MB', file=sys.stderr)


if __name__ == '__main__':
    main()
