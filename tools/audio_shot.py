#!/usr/bin/env python3
"""Audio-only test shot: a fixed trackside microphone at the hardest braking
zone of one car, for engine_audio.py (no rendering).

  tools/audio_shot.py replay.Vcr <vehicle substring> out_dir [seconds] [side_m]
"""
import json
import math
import os
import re
import struct
import subprocess
import sys

import numpy as np
import places

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VCRDUMP = os.path.join(REPO, "target", "release", "vcrdump")


def read_states(path):
    d = open(path, "rb").read()
    p = d.index(b"IRSR") + 4
    _, trailer, _ = struct.unpack_from("<III", d, p)
    p += 12
    end = trailer if 0 < trailer < len(d) else len(d)
    cars = {}
    while p + 6 <= end:
        t, n = struct.unpack_from("<fH", d, p)
        p += 6
        for _ in range(n):
            if p + 5 > len(d):
                return cars
            h = struct.unpack_from("<I", d, p)[0]
            p += 5
            drv, size, typ, cls = h & 0xFF, (h >> 8) & 0x1FF, (h >> 17) & 0x3F, h >> 30
            pl = d[p:p + size]
            p += size
            if cls == 0 and 7 <= typ <= 16 and size == 65:
                x, y, z = struct.unpack_from("<3f", pl, 41)
                if max(abs(x), abs(y), abs(z)) > 1e6:
                    continue
                raw = struct.unpack_from("<H", pl, 6)[0]
                cars.setdefault(drv, []).append(
                    (t, x, y, -z, raw / 2.89 if raw > 1000 else 0.0, min(pl[5] / 250, 1), min(pl[36] / 192, 1)))
    return cars


def main():
    rep, want, out = sys.argv[1], sys.argv[2].upper(), sys.argv[3]
    secs = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
    side = float(sys.argv[5]) if len(sys.argv) > 5 else 14.0
    flyby = len(sys.argv) > 6 and sys.argv[6] == "flyby"  # fastest point, this car only
    idx = places.load(os.path.join(REPO, "models/lmu/index.json"))["vehicles"]
    listing = subprocess.run([VCRDUMP, rep], capture_output=True, text=True).stdout
    veh = {}
    for line in listing.splitlines():
        m = re.match(r"\s*\[\s*(\d+)\]\s+#\S+\s+.*?\s{2,}.*?\s{2,}(\S+)\s+samples", line)
        if m:
            veh[int(m.group(1))] = m.group(2).upper()
    states = read_states(rep)
    target = None
    for cid, v in veh.items():
        e = idx.get(v)
        if e and (want in v or want in e["car"].upper()) and cid in states and len(states[cid]) > 2000:
            target = cid
            break
    if target is None:
        sys.exit(f"no car matching {want}")
    a = np.array(states[target])
    t, pos = a[:, 0], a[:, 1:4]
    sp = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
    sp = np.convolve(sp, np.ones(9) / 9, mode="same")
    dec = -np.gradient(sp, t)
    ok = (sp > 30) & (sp < 100) & (a[:, 6] > 0.5)
    i = int(np.argmax(np.where(ok, dec, -1)))
    if flyby:
        # flat-out and steady: fastest sample whose speed barely changes around it
        steady = (np.abs(dec) < 2.0) & (sp < 100) & (a[:, 5] > 0.9)
        i = int(np.argmax(np.where(steady, sp, -1)))
    t_brake = t[i]
    fwd = pos[min(i + 5, len(pos) - 1)] - pos[max(i - 5, 0)]
    fwd /= np.linalg.norm(fwd) + 1e-9
    right = np.array([fwd[2], 0.0, -fwd[0]])
    mic = pos[i] + right * side + np.array([0, 1.5, 0])
    # camera looks at the braking point (quaternion only matters for panning)
    look = pos[i] - mic
    yaw = math.atan2(-look[0], -look[2])
    q = [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]
    fps = 30
    t0 = t_brake - secs * (0.5 if flyby else 0.45)
    times = t0 + np.arange(int(secs * fps)) / fps
    cars = []
    for cid, v in veh.items():
        e = idx.get(v)
        if not e or cid not in states or (flyby and cid != target):
            continue
        s = np.array(states[cid])
        if s[0, 0] > times[-1] or s[-1, 0] < times[0]:
            continue
        frames, engine, brake = [], [], []
        P = np.stack([np.interp(times, s[:, 0], s[:, k]) for k in (1, 2, 3)], axis=1)
        live = (times >= s[0, 0]) & (times <= s[-1, 0])
        spd = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1) * fps]
        spd = np.where(spd < 150, spd, 0)
        for k in range(len(times)):
            frames.append(list(P[k]) + [0, 0, 0, 1, 0] if live[k] else None)
            engine.append([float(np.interp(times[k], s[:, 0], s[:, 4])),
                           float(np.interp(times[k], s[:, 0], s[:, 5])), float(spd[k])])
            brake.append(float(np.interp(times[k], s[:, 0], s[:, 6])))
        d = np.linalg.norm(P[live] - mic, axis=1) if live.any() else [1e9]
        if min(d) > 300:
            continue
        cars.append({"vehicle": v, "livery": e["livery_json"], "frames": frames, "engine": engine, "brake": brake})
    os.makedirs(out, exist_ok=True)
    shot = {"fps": fps, "frame_count": len(times), "camera": [list(mic) + q + [50.0]] * len(times), "cars": cars}
    json.dump(shot, open(os.path.join(out, "shot.json"), "w"))
    print(f"car {target} {veh[target]} brakes hardest at t={t_brake:.1f}s from {sp[i] * 3.6:.0f} km/h; "
          f"mic {side:.0f} m to the side; {len(cars)} cars within 300 m")


if __name__ == "__main__":
    main()
