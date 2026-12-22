"""Fit each car's onboard mic colour to a real onboard recording of that car.

  python3 mic_fit.py OURS_DIR REAL_DIR     (<name>.wav in both; OURS made with LMU_CAR_MIC=0)

Writes models/lmu/mic_eq.json, which engine_audio.onboard_mic uses. The long-term spectrum is
compared in 1/3 octaves and smoothed over about an octave: single engine notes depend on the
gears of a track, the colour of cabin and microphone doesn't.
"""
import json
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import welch

CARS = {"porsche_992": "911GT3R", "genesis_gmr001": "GENESIS_GMR001", "bmw_m4": "BMW_M4", "ferrari_296": "FERRARI_296",
        "corvette_z06": "CORVETTE_Z06", "lexus_rcf": "LEXUSRCF", "mercedes_amg": "MERCEDES_AMG", "aston_vantage": "VANTAGE_AMR_GT3",
        "ford_mustang": "FORD_MUSTANG", "lambo_huracan": "LAMBORGHINI_HURACAN", "cadillac_v": "CADILLAC_V", "porsche_963": "PORSCHE_963",
        "bmw_hybrid": "BMW_M_HYBRID", "toyota_gr010": "TOYOTA_GR10", "peugeot_9x8": "PEUGEOT_9X8", "alpine_a424": "ALPINE_A424",
        "valkyrie": "ASTON_MARTIN_VALKYRIE", "ferrari_499p": "FERRARI_499P"}
FC = 1000 * 2 ** (np.arange(-14, 11) / 3)            # 40 Hz .. 10 kHz (above, the uploads are cut off)


def spectrum(path):
    sr, x = wavfile.read(path)
    x = x.astype(float).reshape(len(x), -1)
    if len(x) > 60 * sr:
        x = x[5 * sr:-7 * sr]                        # title card / end card
    # louder-than-median half seconds: on the throttle, the same in both
    n = sr // 2
    e = np.array([(x[i:i + n] ** 2).mean() for i in range(0, len(x) - n, n)])
    x = np.concatenate([x[i * n:(i + 1) * n] for i in np.where(e >= np.median(e))[0]])
    f, p = welch(x, sr, nperseg=16384, axis=0)
    b = np.array([p[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum(0) for c in FC]) + 1e-20
    s = 10 * np.log10(b.mean(1))
    return s - s[(FC > 100) & (FC < 5000)].mean(), 10 * np.log10(b[:, 0].sum() / b[:, -1].sum())


def smooth(d, w=1.3):
    k = np.exp(-0.5 * (np.arange(len(d))[:, None] - np.arange(len(d))[None]) ** 2 / w ** 2)
    return k @ d / k.sum(1)


if __name__ == "__main__":
    ours, real = sys.argv[1:3]
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "mic_eq.json")
    eq = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for n, key in CARS.items():
        a, b = os.path.join(ours, n + ".wav"), os.path.join(real, n + ".wav")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        (so, _), (sr_, left) = spectrum(a), spectrum(b)
        d = np.clip(smooth(sr_ - so), -14, 12)
        d[FC > 7000] = np.minimum(d[FC > 7000], 4)   # no hiss
        d[FC < 80] = np.minimum(d[FC < 80], 8)       # no boom
        eq[key] = {"hz": FC.round(1).tolist(), "db": d.round(2).tolist(), "left_db": round(float(np.clip(left, -6, 6)), 1)}
        w = (FC > 60) & (FC < 6000)
        print(f"{n:15s} off by {np.abs(smooth(sr_ - so)[w]).mean():4.1f} dB before, {np.abs(smooth(sr_ - so - d)[w]).mean():4.1f} dB after | "
              + " ".join(f"{c:.0f}:{v:+.0f}" for c, v in zip(FC[1::3], d[1::3])))
    json.dump(eq, open(out_p, "w"), indent=1)
