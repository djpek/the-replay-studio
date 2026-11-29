#!/usr/bin/env python3
"""Minimal GIMP .xcf reader (GIMP 2.10 / 3.x, 8-bit RGB(A)/gray, RLE or zlib)
that composites chosen layers into RGBA images.

  layers(path) -> list of Layer (top to bottom, with group paths)
  composite(path, keep) -> HxWx4 uint8, of the visible layers keep(layer) accepts

Normal / pass-through modes are composited exactly; other blend modes are
treated as normal (logged). Layer masks are applied.
"""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

TILE = 64

_RLE_C = r'''
#include <stdint.h>
#include <stddef.h>
/* XCF tile RLE: bpp planes of n bytes each, written interleaved into out */
int xcf_rle(const uint8_t *src, size_t srclen, uint8_t *out, int n, int bpp) {
    size_t i = 0;
    for (int c = 0; c < bpp; c++) {
        int k = 0;
        while (k < n) {
            if (i >= srclen) return -1;
            int op = src[i++];
            if (op >= 128) {
                int cnt;
                if (op == 128) { if (i + 2 > srclen) return -1; cnt = (src[i] << 8) | src[i+1]; i += 2; }
                else cnt = 256 - op;
                if (k + cnt > n || i + cnt > srclen) return -1;
                for (int j = 0; j < cnt; j++) out[(size_t)(k + j) * bpp + c] = src[i + j];
                i += cnt; k += cnt;
            } else {
                int cnt;
                if (op == 127) { if (i + 2 > srclen) return -1; cnt = (src[i] << 8) | src[i+1]; i += 2; }
                else cnt = op + 1;
                if (k + cnt > n || i >= srclen) return -1;
                uint8_t v = src[i++];
                for (int j = 0; j < cnt; j++) out[(size_t)(k + j) * bpp + c] = v;
                k += cnt;
            }
        }
    }
    return (int)i;
}
'''
_lib = None


def _rle_lib():
    global _lib
    if _lib is not None:
        return _lib or None
    try:
        d = os.path.join(tempfile.gettempdir(), "xcf_rle_%d" % os.getuid())
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, "xcf_rle.so")
        if not os.path.exists(so):
            src = os.path.join(d, "xcf_rle.c")
            open(src, "w").write(_RLE_C)
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", so, src], check=True, capture_output=True)
        lib = ctypes.CDLL(so)
        lib.xcf_rle.restype = ctypes.c_int
        lib.xcf_rle.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _lib = lib
    except Exception:  # noqa: BLE001
        _lib = False
    return _lib or None


def _rle_py(src, n, bpp):
    out = bytearray(n * bpp)
    i = 0
    for c in range(bpp):
        k = 0
        while k < n:
            op = src[i]
            i += 1
            if op >= 128:
                if op == 128:
                    cnt = (src[i] << 8) | src[i + 1]
                    i += 2
                else:
                    cnt = 256 - op
                out[k * bpp + c:(k + cnt) * bpp + c:bpp] = src[i:i + cnt]
                i += cnt
            else:
                if op == 127:
                    cnt = (src[i] << 8) | src[i + 1]
                    i += 2
                else:
                    cnt = op + 1
                out[k * bpp + c:(k + cnt) * bpp + c:bpp] = bytes([src[i]]) * cnt
                i += 1
            k += cnt
    return bytes(out)


class Layer:
    def __init__(self):
        self.name = ""
        self.w = self.h = 0
        self.type = 1
        self.visible = True
        self.opacity = 1.0
        self.mode = 28
        self.x = self.y = 0
        self.group = False
        self.path = ()
        self.hier = 0
        self.mask = 0
        self.apply_mask = False
        self.parents = []  # enclosing group layers (outermost first)

    def __repr__(self):
        return f"Layer({self.name!r} {self.w}x{self.h}+{self.x}+{self.y} vis={self.visible} group={self.group} path={self.path})"


class Xcf:
    def __init__(self, path):
        self.f = open(path, "rb").read()
        f = self.f
        if not f.startswith(b"gimp xcf "):
            raise ValueError("not an xcf file")
        ver = f[9:13]
        self.ver = 0 if ver == b"file" else int(ver[1:])
        self.w, self.h, self.base = struct.unpack(">III", f[14:26])
        pos = 26
        self.precision = 150
        if self.ver >= 4:
            self.precision = struct.unpack(">I", f[26:30])[0]
            pos = 30
        if self.precision not in (100, 150, 0, 1):  # 8-bit linear / gamma (old codes 0/1)
            raise ValueError(f"only 8-bit xcf files are supported (precision {self.precision}); "
                             "in GIMP use Image > Precision > 8 bit integer")
        self.ptr = 8 if self.ver >= 11 else 4
        props, pos = self._props(pos)
        self.compression = props.get(17, b"\x00")[0]
        self.layers = []
        ptrs = []
        while True:
            p, pos = self._rp(pos)
            if p == 0:
                break
            ptrs.append(p)
        for p in ptrs:
            self.layers.append(self._layer(p))
        # group membership from item paths (top-level items carry no path:
        # they are numbered in order)
        top = 0
        for l in self.layers:
            if not l.path:
                l.path = (top,)
                top += 1
        by_path = {l.path: l for l in self.layers}
        for l in self.layers:
            l.parents = [by_path[l.path[:i]] for i in range(1, len(l.path)) if l.path[:i] in by_path]

    def _rp(self, pos):
        if self.ptr == 8:
            return struct.unpack(">Q", self.f[pos:pos + 8])[0], pos + 8
        return struct.unpack(">I", self.f[pos:pos + 4])[0], pos + 4

    def _props(self, pos):
        out = {}
        while True:
            t, ln = struct.unpack(">II", self.f[pos:pos + 8])
            pos += 8
            out[t] = self.f[pos:pos + ln]
            pos += ln
            if t == 0:
                return out, pos

    def _string(self, pos):
        n = struct.unpack(">I", self.f[pos:pos + 4])[0]
        return self.f[pos + 4:pos + 4 + n].rstrip(b"\0").decode("utf8", "replace"), pos + 4 + n

    def _layer(self, p):
        l = Layer()
        l.w, l.h, l.type = struct.unpack(">III", self.f[p:p + 12])
        l.name, pos = self._string(p + 12)
        props, pos = self._props(pos)
        u32 = lambda k, d=0: struct.unpack(">I", props[k][:4])[0] if k in props else d
        l.visible = bool(u32(8, 1))
        l.opacity = u32(6, 255) / 255.0
        if 33 in props:
            l.opacity = struct.unpack(">f", props[33][:4])[0]
        l.mode = u32(7, 0)
        if 15 in props:
            l.x, l.y = struct.unpack(">ii", props[15][:8])
        l.group = 29 in props
        if 30 in props:
            b = props[30]
            l.path = tuple(struct.unpack(">%dI" % (len(b) // 4), b))
        l.apply_mask = bool(u32(11, 0))
        l.hier, pos = self._rp(pos)
        l.mask, pos = self._rp(pos)
        return l

    def _hierarchy_pixels(self, hp):
        """-> (h, w, bpp) uint8 array of the hierarchy's top level."""
        f = self.f
        w, h, bpp = struct.unpack(">III", f[hp:hp + 12])
        lp, _ = self._rp(hp + 12)
        lw, lh = struct.unpack(">II", f[lp:lp + 8])
        pos = lp + 8
        tiles = []
        while True:
            t, pos = self._rp(pos)
            if t == 0:
                break
            tiles.append(t)
        out = np.zeros((lh, lw, bpp), np.uint8)
        tx = (lw + TILE - 1) // TILE
        lib = _rle_lib()
        for i, t in enumerate(tiles):
            x0, y0 = (i % tx) * TILE, (i // tx) * TILE
            tw, th = min(TILE, lw - x0), min(TILE, lh - y0)
            n = tw * th
            end = tiles[i + 1] if i + 1 < len(tiles) else min(len(f), t + n * bpp * 2 + 1024)
            src = f[t:end]
            if self.compression == 0:
                raw = src[:n * bpp]
            elif self.compression == 1:
                if lib:
                    buf = np.empty(n * bpp, np.uint8)
                    if lib.xcf_rle(src, len(src), buf.ctypes.data, n, bpp) < 0:
                        raise ValueError("bad RLE tile")
                    raw = buf
                else:
                    raw = _rle_py(src, n, bpp)
            elif self.compression == 2:
                raw = zlib.decompress(src)[:n * bpp]
            else:
                raise ValueError(f"unsupported compression {self.compression}")
            out[y0:y0 + th, x0:x0 + tw] = np.frombuffer(bytes(raw) if not isinstance(raw, np.ndarray) else raw,
                                                       np.uint8).reshape(th, tw, bpp)
        return out

    def rgba(self, l):
        px = self._hierarchy_pixels(l.hier)
        bpp = px.shape[2]
        if bpp == 4:
            img = px
        elif bpp == 3:
            img = np.dstack([px, np.full(px.shape[:2], 255, np.uint8)])
        elif bpp == 2:
            img = np.dstack([px[..., 0]] * 3 + [px[..., 1]])
        elif bpp == 1:
            img = np.dstack([px[..., 0]] * 3 + [np.full(px.shape[:2], 255, np.uint8)])
        else:
            raise ValueError(f"layer {l.name}: {bpp} bytes per pixel (indexed images aren't supported)")
        if l.mask and l.apply_mask:
            mp = l.mask
            mw, mh = struct.unpack(">II", self.f[mp:mp + 8])
            _, pos = self._string(mp + 8)
            _, pos = self._props(pos)
            hp, _ = self._rp(pos)
            m = self._hierarchy_pixels(hp)[..., 0]
            img = img.copy()
            img[..., 3] = (img[..., 3].astype(np.uint16) * m // 255).astype(np.uint8)
        return img

    def shown(self, l):
        return l.visible and all(p.visible for p in l.parents)

    def composite(self, keep, log=print):
        """Composite the visible, non-group layers keep(layer, xcf) accepts."""
        canvas = np.zeros((self.h, self.w, 4), np.float32)
        for l in reversed(self.layers):  # bottom first
            if l.group or not self.shown(l) or not keep(l, self):
                continue
            if l.mode not in (0, 28, 61):
                log(f"  {l.name}: blend mode {l.mode} treated as normal")
            img = self.rgba(l).astype(np.float32) / 255.0
            op = l.opacity
            for p in l.parents:
                op *= p.opacity
            x0, y0 = max(l.x, 0), max(l.y, 0)
            x1, y1 = min(l.x + l.w, self.w), min(l.y + l.h, self.h)
            if x1 <= x0 or y1 <= y0:
                continue
            src = img[y0 - l.y:y1 - l.y, x0 - l.x:x1 - l.x]
            dst = canvas[y0:y1, x0:x1]
            a = src[..., 3:4] * op
            da = dst[..., 3:4]
            oa = a + da * (1 - a)
            rgb = (src[..., :3] * a + dst[..., :3] * da * (1 - a)) / np.maximum(oa, 1e-6)
            canvas[y0:y1, x0:x1, :3] = rgb
            canvas[y0:y1, x0:x1, 3:4] = oa
        return (np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)


def layers(path):
    return Xcf(path).layers


if __name__ == "__main__":
    x = Xcf(sys.argv[1])
    print(f"{x.w}x{x.h} v{x.ver} compression {x.compression}")
    for l in x.layers:
        print("  " * len(l.parents), l)
