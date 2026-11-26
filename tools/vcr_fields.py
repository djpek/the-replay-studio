#!/usr/bin/env python3
"""Look for hidden channels (rpm, gear, throttle...) in the first 41 bytes of
LMU car-state events, by correlating each byte/word with the car's speed.
usage: vcr_fields.py replay.Vcr [car id]"""
import struct
import sys

import numpy as np

path = sys.argv[1]
want = int(sys.argv[2]) if len(sys.argv) > 2 else None
d = open(path, "rb").read()
p = d.index(b"IRSR") + 4
fmt, trailer, _ = struct.unpack_from("<III", d, p)
p += 12
rows = {}
end = trailer if 0 < trailer < len(d) else len(d)
while p + 6 <= end:
    t, n = struct.unpack_from("<fH", d, p)
    p += 6
    ok = True
    for _ in range(n):
        if p + 5 > len(d):
            ok = False
            break
        h = struct.unpack_from("<I", d, p)[0]
        p += 5
        drv, size, typ, cls = h & 0xFF, (h >> 8) & 0x1FF, (h >> 17) & 0x3F, h >> 30
        pl = d[p:p + size]
        p += size
        if cls == 0 and 7 <= typ <= 16 and size == 65 and (want is None or drv == want):
            pos = struct.unpack_from("<3f", pl, 41)
            if all(abs(v) < 1e6 for v in pos):
                rows.setdefault(drv, []).append((t, pl))
    if not ok:
        break
cid = want if want is not None else max(rows, key=lambda k: len(rows[k]))
r = rows[cid]
t = np.array([x[0] for x in r])
raw = np.frombuffer(b"".join(x[1] for x in r), dtype=np.uint8).reshape(len(r), 65)
pos = np.frombuffer(raw[:, 41:53].tobytes(), dtype="<f4").reshape(-1, 3)
sp = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
sp = np.convolve(sp, np.ones(9) / 9, mode="same")
acc = np.gradient(sp, t)
print(f"car {cid}: {len(r)} samples, speed max {sp.max():.0f} m/s")
print("byte  min  max  distinct  corr(speed) corr(accel)")
for b in range(41):
    col = raw[:, b].astype(float)
    if col.std() == 0:
        continue
    c1 = np.corrcoef(col, sp)[0, 1]
    c2 = np.corrcoef(col, acc)[0, 1]
    print(f"{b:4} {col.min():4.0f} {col.max():4.0f} {len(np.unique(col)):6}   {c1:+.2f}       {c2:+.2f}")
print("u16/f32 words:")
for o in range(0, 40):
    for kind, sz in (("<u2", 2), ("<f4", 4)):
        if o + sz > 41:
            continue
        col = np.frombuffer(raw[:, o:o + sz].tobytes(), dtype=kind).astype(float)
        if not np.isfinite(col).all() or col.std() == 0 or (kind == "<f4" and np.abs(col).max() > 1e6):
            continue
        c1 = np.corrcoef(col, sp)[0, 1]
        c2 = np.corrcoef(col, acc)[0, 1]
        if abs(c1) > 0.5 or abs(c2) > 0.4:
            print(f"  off {o:2} {kind}: range {col.min():.1f}..{col.max():.1f}  corr speed {c1:+.2f} accel {c2:+.2f}")
np.save("/tmp/vcr_raw.npy", raw)
np.save("/tmp/vcr_t.npy", t)
np.save("/tmp/vcr_sp.npy", sp)
