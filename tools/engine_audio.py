#!/usr/bin/env python3
"""Engine audio for an exported shot, from each car's own LMU sound setup.

  tools/engine_audio.py shot.json out.wav

For every car in the shot that uses an extracted LMU model, reads its
Vehicles/<car>/Extracted/**/*-snd.json, takes the outside-camera bank and plays
each engine loop the way the game does: volume and pitch curves keyed on
engineRPM / filteredThrottle, mixed per car, then placed in stereo around the
camera with distance falloff and Doppler shift.
RPM and throttle come from the replay (estimated from speed when missing).
"""
import glob
import json
import math
import os
import re
import sys
import wave

import numpy as np

SR = 48000
LMU = os.path.expanduser(os.environ.get("LMU_ASSETS", "~/lmu-analysis"))
VEH = os.path.join(LMU, "batch_output", "Vehicles")
SPEED_OF_SOUND = 343.0


# ------------------------------------------------------------------ sound setup

def load_json_loose(path):
    t = open(path, errors="replace").read()
    t = re.sub(r"//[^\n]*", "", t)
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    return json.loads(t)


def curve(spec, env):
    """Piecewise-linear curve [[x, y, shape], ...] keyed on env[key]."""
    if not isinstance(spec, dict) or "value" not in spec:
        return None
    key = spec.get("key")
    pts = spec["value"]
    if key not in env or not pts:
        return None
    x = env[key]
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(x, xs, ys)


def find_car_dir(car):
    if car.get("livery"):
        p = os.path.normpath(car["livery"]).split(os.sep)
        if "Liveries" in p:
            return os.sep.join(p[:p.index("Liveries")])
    m = car.get("model") or ""
    p = os.path.normpath(m).split(os.sep)
    if "Vehicles" in p:
        return os.sep.join(p[:p.index("Vehicles") + 2])
    return None


_wavs = {}


def load_wav(car_dir, name):
    base = name.replace("\\", "/").split("/")[-1].lower()
    key = (car_dir, base)
    if key in _wavs:
        return _wavs[key]
    hit = None
    for f in glob.glob(os.path.join(car_dir, "Extracted", "**", "*.wav"), recursive=True):
        if os.path.basename(f).lower() == base:
            hit = f
            break
    data = None
    if hit:
        try:
            w = wave.open(hit)
            n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(n)
            a = np.frombuffer(raw, dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[sw]).astype(np.float32)
            a = (a - 128) / 128 if sw == 1 else a / float(2 ** (8 * sw - 1))
            a = a.reshape(-1, ch).mean(axis=1)
            data = (a, sr)
        except Exception as e:  # noqa: BLE001
            print(f"  can't read {hit}: {e}")
    _wavs[key] = data
    return data


def engine_loops(node, out, gate=None):
    """Flatten the engine part of a bank into [(sample, vol_specs, pitch_spec)]."""
    if isinstance(node, list):
        for n in node:
            engine_loops(n, out, gate)
        return
    if not isinstance(node, dict):
        return
    for kind in ("multi", "crossfade", "bank"):
        if kind in node:
            n = node[kind]
            g = list(gate or [])
            if isinstance(n, dict) and "volume" in n:
                g.append(n["volume"])
            engine_loops(n.get("events", []), out, g)
            return
    if "loop" in node:
        lp = node["loop"]
        if "sample" in lp:
            out.append((lp["sample"], list(gate or []) + ([lp["volume"]] if "volume" in lp else []),
                        lp.get("pitch"), lp.get("loopSample")))


def outside_engine(snd):
    """The engine loops of the outside-camera bank (the bank whose loops sound
    from outside: '_ext' samples)."""
    best = []
    for ev in snd.get("events", []):
        bank = ev.get("bank", {})
        for e in bank.get("events", []):
            m = e.get("multi") if isinstance(e, dict) else None
            if not m or m.get("name") != "engine":
                continue
            loops = []
            engine_loops(e, loops)
            ext = sum("_ext" in s.lower() or "ext_" in s.lower() for s, *_ in loops)
            if ext > sum("_ext" in s.lower() or "ext_" in s.lower() for s, *_ in best):
                best = loops
    return best


# ------------------------------------------------------------------ synthesis

def synth_car(loops, car_dir, rpm, thr, n_out):
    """Mono engine signal at SR for per-sample rpm / throttle arrays."""
    out = np.zeros(n_out, dtype=np.float32)
    env = {"engineRPM": rpm, "filteredThrottle": thr, "throttle": thr}
    for sample, vols, pitch, loop_start in loops:
        w = load_wav(car_dir, sample)
        if w is None:
            continue
        data, sr = w
        vol = np.ones(n_out)
        for v in vols:
            c = curve(v, env)
            if c is not None:
                vol = vol * c
        if vol.max() < 1e-3:
            continue
        p = curve(pitch, env) if pitch else None
        rate = (p if p is not None else np.ones(n_out)) * (sr / SR)
        rate = np.maximum(rate, 0.05)
        # loop region: from loopSample (if given) to the end
        ls = int(loop_start or 0)
        if ls >= len(data) - 64:
            ls = 0
        pos = np.cumsum(rate)
        L = len(data) - ls
        idx = np.where(pos < len(data), pos, ls + np.mod(pos - ls, L))
        i0 = idx.astype(np.int64)
        fr = (idx - i0).astype(np.float32)
        i1 = np.where(i0 + 1 < len(data), i0 + 1, ls)
        out += (data[i0] * (1 - fr) + data[i1] * fr) * vol.astype(np.float32)
    return out


def estimate_rpm(speed, redline=7500.0):
    """No rpm in the replay: fake a 6-speed gearbox from speed."""
    gears = [32.0, 46.0, 58.0, 70.0, 82.0, 95.0]  # top speed (m/s) per gear at redline
    rpm = np.zeros_like(speed)
    for i, v in enumerate(speed):
        g = next((k for k, top in enumerate(gears) if v < top * 0.97), len(gears) - 1)
        rpm[i] = max(1800.0, redline * v / gears[g])
    return rpm


def main():
    shot_path, out_path = sys.argv[1], sys.argv[2]
    shot = json.load(open(shot_path))
    fps = shot["fps"]
    nf = shot["frame_count"]
    n = int(nf / fps * SR)
    tf = np.arange(nf) / fps
    ts = np.arange(n) / SR
    cam = np.array([c[0:3] for c in shot["camera"]], dtype=np.float64)
    camq = np.array([c[3:7] for c in shot["camera"]], dtype=np.float64)  # x y z w (Bevy)

    def cam_right(q):
        x, y, z, w = q
        # rotate +X by quaternion
        return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])

    right = np.array([cam_right(q) for q in camq])
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)
    snd_cache = {}
    used = 0
    for car in shot["cars"]:
        car_dir = find_car_dir(car)
        if not car_dir:
            continue
        if car_dir not in snd_cache:
            js = sorted(glob.glob(os.path.join(car_dir, "Extracted", "**", "*-snd.json"), recursive=True))
            loops = []
            if js:
                try:
                    loops = outside_engine(load_json_loose(js[-1]))
                except Exception as e:  # noqa: BLE001
                    print(f"  {js[-1]}: {e}")
            snd_cache[car_dir] = loops
        loops = snd_cache[car_dir]
        if not loops:
            continue
        frames = car["frames"]
        eng = car.get("engine") or [[0, 0, 0]] * nf
        present = np.array([f is not None for f in frames])
        if not present.any():
            continue
        pos = np.array([f[0:3] if f is not None else [1e6, 1e6, 1e6] for f in frames], dtype=np.float64)
        dist = np.linalg.norm(pos - cam, axis=1)
        if dist[present].min() > 400:
            continue
        rpm_f = np.array([e[0] for e in eng], dtype=np.float64)
        thr_f = np.array([e[1] for e in eng], dtype=np.float64)
        spd_f = np.array([e[2] for e in eng], dtype=np.float64)
        if (rpm_f > 500).mean() < 0.5:
            rpm_f = estimate_rpm(spd_f)
            acc = np.gradient(spd_f) * fps
            thr_f = np.clip((acc + 1.0) / 4.0, 0, 1)
        # Doppler: emitted time = receive time - distance / c
        d_s = np.interp(ts, tf, dist)
        t_emit = np.clip(ts - d_s / SPEED_OF_SOUND, 0, tf[-1])
        rpm = np.interp(t_emit, tf, rpm_f)
        thr = np.interp(t_emit, tf, thr_f)
        mono = synth_car(loops, car_dir, rpm, thr, n)
        # Doppler pitch: resample the mono signal along emitted time
        src = t_emit * SR
        i0 = np.clip(src.astype(np.int64), 0, n - 2)
        fr = (src - i0).astype(np.float32)
        mono = mono[i0] * (1 - fr) + mono[i0 + 1] * fr
        # distance falloff + stereo pan
        gain = np.interp(ts, tf, np.where(present, 1.0 / np.maximum(dist, 4.0) * 4.0, 0.0)).astype(np.float32)
        side = np.einsum("ij,ij->i", (pos - cam) / np.maximum(dist, 1e-3)[:, None], right)
        pan = np.interp(ts, tf, np.clip(side, -1, 1))
        L += mono * gain * np.sqrt(0.5 * (1 - pan)).astype(np.float32)
        R += mono * gain * np.sqrt(0.5 * (1 + pan)).astype(np.float32)
        used += 1
    mix = np.stack([L, R], axis=1)
    peak = np.abs(mix).max()
    if peak > 0:
        mix = mix / peak * 0.89
    w = wave.open(out_path, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
    w.close()
    print(f"engine audio: {used} cars, {n / SR:.1f} s -> {out_path}")


if __name__ == "__main__":
    main()
