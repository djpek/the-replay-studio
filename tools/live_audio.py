#!/usr/bin/env python3
"""Short seamless engine loops per car model for the studio's live sound.

  tools/live_audio.py [car folder name ...]     (default: every car)

For each car (Vehicles/<car>/), renders its outside engine bank (same synth
as tools/engine_audio.py) at a few engine speeds, on and off throttle:
  models/lmu/audio/<car>/r<rpm>_on.wav / r<rpm>_off.wav   (48 kHz mono, 1.6 s loops)
  models/lmu/audio/<car>/meta.json                        {"rpms": [...]}
plus models/lmu/audio/wind.wav (a wind loop). The studio crossfades them by
the replay's rpm and throttle and pitches them in between.
Cars with a cockpit ('inside') bank also get r<rpm>_on_in.wav / _off_in.wav
(the cockpit recording with the onboard camera mic EQ) for onboard cameras.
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


def _loops(loops, car_dir, eq=None):
    from scipy.signal import lfilter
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
                # gearbox whine at a mid road speed (cockpit banks)
                "transmissionRPM": c(rpm * 0.8), "transmissionTorque": c(110.0 if thr else -35.0),
            }
            x = ea.synth_car(loops, car_dir, env, n).astype(np.float64)
            for kind, f0, g, q in (eq or []):
                if kind == "low" and f0 >= SR / 2:
                    continue
                b, a = ea._biquad(kind, f0, g, q)
                x = lfilter(b, a, x)
            out[(rpm, thr)] = seamless(x.astype(np.float32))
    return out


def _write_set(d, out, suffix=""):
    peak = max(float(np.abs(x).max()) for x in out.values()) or 1.0
    for (rpm, thr), x in out.items():
        write(os.path.join(d, f"r{rpm}_{'on' if thr else 'off'}{suffix}.wav"), x / peak * 0.9)


def render_car(car_dir, inside_only=False):
    name = os.path.basename(car_dir)
    js = sorted(glob.glob(os.path.join(car_dir, "Extracted", "**", "*-snd.json"), recursive=True))
    if not js:
        return False
    bank = ea.load_json_loose(js[-1])
    loops, _ = ea.outside_engine(bank)
    if not loops:
        return False
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    if not inside_only:
        _write_set(d, _loops(loops, car_dir))
    ins = ea.inside_engine(bank)
    has_in = False
    if ins and ins[0]:
        # engine + whine only (wind comes from the studio's own wind loop)
        il = [l for l in ins[0] if "wind" not in l[0].lower()]
        _write_set(d, _loops(il, car_dir, ea.MIC_EQ_COCKPIT), "_in")
        has_in = True
    json.dump({"rpms": list(RPMS), "inside": has_in}, open(os.path.join(d, "meta.json"), "w"))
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
        meta = os.path.join(OUT, nm, "meta.json")
        inside_only = False
        if os.path.exists(meta):
            if "inside" in json.load(open(meta)):
                continue
            inside_only = True  # older pack: add the cockpit loops only
        try:
            if render_car(d, inside_only):
                done += 1
                print(f"  {nm}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {nm}: {e}", flush=True)
    print(f"live audio: {done} cars -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
