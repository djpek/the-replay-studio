#!/usr/bin/env python3
"""Short seamless engine loops per car model for the studio's live sound.

  tools/live_audio.py [car folder name ...]     (default: every car)

For each car (Vehicles/<car>/), renders its outside engine bank (same synth
as tools/engine_audio.py) at a few engine speeds, on and off throttle:
  models/lmu/audio/<car>/r<rpm>_on.wav / r<rpm>_off.wav   (48 kHz mono, 1.6 s loops)
  models/lmu/audio/<car>/meta.json                        {"rpms": [...]}
plus models/lmu/audio/wind.wav (a wind loop). The studio crossfades them by
the replay's rpm and throttle and pitches them in between.
"""
import glob
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine_audio as ea  # noqa: E402

OUT = os.path.join(HERE, "..", "models", "lmu", "audio")
VEH = os.path.expanduser("~/lmu-analysis/batch_output/Vehicles")
RPMS = (3000, 5500, 8000)
SR = ea.SR
LOOP = 1.6
FADE = 0.25


def write(path, x):
    w = wave.open(path, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    w.close()


def seamless(x):
    """Loop of LOOP s: the tail crossfaded into the head."""
    n, f = int(LOOP * SR), int(FADE * SR)
    start = int(0.3 * SR)
    seg = x[start:start + n + f].copy()
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    head = seg[:f] * ramp + seg[n:n + f] * (1 - ramp)
    return np.concatenate([head, seg[f:n]])


def render_car(car_dir):
    name = os.path.basename(car_dir)
    js = sorted(glob.glob(os.path.join(car_dir, "Extracted", "**", "*-snd.json"), recursive=True))
    if not js:
        return False
    loops, _ = ea.outside_engine(ea.load_json_loose(js[-1]))
    if not loops:
        return False
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    n = int((LOOP + FADE + 0.5) * SR)
    out = {}
    for rpm in RPMS:
        for thr in (1.0, 0.0):
            c = lambda v: np.full(n, v, dtype=np.float64)
            env = {
                "engineRPM": c(rpm), "filteredThrottle": c(thr), "throttle": c(thr),
                "velocity": c(0.0), "brake": c(0.0), "wheelRPM_Avg": c(0.0),
                "slipSpeedAvg": c(0.0), "availForceAvg": c(6000.0), "suspensionMax": c(0.3),
                "kerb": c(0.0), "dirtAvg": c(0.0), "waterDepthAvg": c(0.0),
                "tractionControlCut": c(0.0), "pitLimiterCut": c(0.0),
            }
            out[(rpm, thr)] = seamless(ea.synth_car(loops, car_dir, env, n))
    peak = max(float(np.abs(x).max()) for x in out.values()) or 1.0
    for (rpm, thr), x in out.items():
        write(os.path.join(d, f"r{rpm}_{'on' if thr else 'off'}.wav"), x / peak * 0.9)
    json.dump({"rpms": list(RPMS)}, open(os.path.join(d, "meta.json"), "w"))
    return True


def wind():
    global LOOP
    p = os.path.join(OUT, "wind.wav")
    if os.path.exists(p):
        return
    n = int((LOOP * 2 + FADE + 0.5) * SR)
    cam = np.zeros((int(n / SR * 30) + 2, 3))
    cam[:, 2] = np.arange(len(cam)) * (70.0 / 30)  # 70 m/s
    w = ea.wind_noise(cam, 30, n, 1.0, 0.3)[:, 0]
    old = LOOP
    LOOP = old * 2
    x = seamless(w)
    LOOP = old
    write(p, x / (np.abs(x).max() or 1) * 0.9)


def main():
    os.makedirs(OUT, exist_ok=True)
    wind()
    names = sys.argv[1:] or sorted(os.listdir(VEH))
    done = 0
    for nm in names:
        d = os.path.join(VEH, nm)
        if os.path.exists(os.path.join(OUT, nm, "meta.json")):
            continue
        try:
            if render_car(d):
                done += 1
                print(f"  {nm}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {nm}: {e}", flush=True)
    print(f"live audio: {done} cars -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
