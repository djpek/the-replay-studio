"""Fit each car's onboard mic colour to a real onboard recording of that car.

  python3 mic_fit.py DUMP_DIR REAL_DIR [NAME ...]     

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
        "valkyrie": "ASTON_MARTIN_VALKYRIE", "ferrari_499p": "FERRARI_499P", "mclaren_720s": "MCLAREN_720SGT3EVO"}
WHINE = {"mclaren_720s": 0.45}                      # make its dump with LMU_CAR_WHINE set to this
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


# cylinders, and the rpm range the real car can be in on the throttle
ENGINE = {"porsche_992": (6, 6000, 9500), "genesis_gmr001": (8, 5500, 8600), "bmw_m4": (6, 4500, 7300), "ferrari_296": (6, 4500, 8000),
          "corvette_z06": (8, 5000, 8500), "lexus_rcf": (8, 4500, 7600), "mercedes_amg": (8, 4500, 7900), "aston_vantage": (8, 4500, 7600),
          "ford_mustang": (8, 5000, 8500), "lambo_huracan": (10, 5500, 8800), "cadillac_v": (8, 5500, 9000), "porsche_963": (8, 5000, 8500),
          "bmw_hybrid": (8, 5000, 8500), "toyota_gr010": (6, 4500, 8600), "peugeot_9x8": (6, 5000, 8600), "alpine_a424": (6, 5500, 9300),
          "valkyrie": (12, 5500, 9000), "ferrari_499p": (6, 5000, 8800), "mclaren_720s": (8, 4500, 8200)}
ORD = np.arange(.5, 13.1, .5)


def note_levels(sr, x, cyl, lo, hi, rpm=None):
    """Level of every engine note (multiple of crank speed) in dB relative to the whole sound, on the
    throttle. `rpm` per sample when known, else found: the speed whose notes stick out most."""
    from scipy.signal import stft
    x = x.mean(1) if x.ndim > 1 else x
    f, t, Z = stft(x, sr, nperseg=8192, noverlap=4096)
    P = np.abs(Z[:3000]) ** 2
    e = P[(f[:3000] > 80) & (f[:3000] < 4000)].sum(0)
    keep = e > np.percentile(e, 40)
    P = P[:, keep] / P[8:, keep].sum(0)
    df, T = f[1], P.shape[1]
    if rpm is not None:
        c = np.interp(t, np.arange(len(rpm)) / sr, rpm)[keep] / 60
        ok = (c * 60 > lo) & (c * 60 < hi * 1.08)
        P, c, T = P[:, ok], c[ok], int(ok.sum())
    else:
        D = 10 * np.log10(P[:2000] + 1e-12)
        k = np.ones(41) / 41
        W = np.clip(D - np.stack([np.convolve(np.pad(d, 20, mode="edge"), k, "valid") for d in D.T], 1), -6, 15)
        g = np.arange(lo, hi, 20) / 60
        O = np.arange(.5, 16.5, .5)
        wt = np.where(O % (cyl / 2) == 0, 2.5, np.where(O % 1 == 0, 1.0, .5))
        S = np.array([sum(w * W[min(int(round(o * q / df)), 1999)] for o, w in zip(O, wt) if o * q < 2500) for q in g])
        pen = np.minimum(0.35 * np.abs(np.arange(len(g))[:, None] - np.arange(len(g))[None]), 25)
        C, B = S[:, 0].copy(), np.zeros(S.shape, int)
        for j in range(1, T):
            M = C[None] - pen
            B[:, j] = M.argmax(1)
            C = M.max(1) + S[:, j]
        q = [int(C.argmax())]
        for j in range(T - 1, 0, -1):
            q.append(B[q[-1], j])
        c = g[np.array(q[::-1])]
    idx = np.arange(T)
    note = []
    for o in ORD:
        i = np.clip(np.round(o * c / df).astype(int), 3, 2990)
        note.append(np.median(sum(P[i + d, idx] for d in (-2, -1, 0, 1, 2))))
    return 10 * np.log10(np.array(note) + 1e-9), np.median(c) * 60, np.percentile(c, [10, 90]) * 60


def tidy(d):
    d = np.clip(d, -14, 12)
    d[FC > 7000] = np.minimum(d[FC > 7000], 4)       # no hiss
    d[FC < 80] = np.minimum(d[FC < 80], 8)           # no boom
    return d


if __name__ == "__main__":
    import tempfile
    dumps, real = sys.argv[1:3]                      # DUMPS: engine_audio.py with LMU_DUMP_MIX=<name>.npz
    os.environ["LMU_CAR_MIC"] = "0"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import engine_audio as ea
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "mic_eq.json")
    eq = json.load(open(out_p)) if os.path.exists(out_p) else {}
    names = sys.argv[3:] or list(CARS)
    for n in names:
        a, b = os.path.join(dumps, n + ".npz"), os.path.join(real, n + ".wav")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        z = np.load(a)
        rpm, thr, spd, mix = z["rpm"], z["thr"], z["spd"], z["mix"].astype(float)
        cyl, lo, hi = ENGINE[n]
        sr, x = wavfile.read(b)
        x = x.astype(float).reshape(len(x), -1)
        want, mid, rng_ = note_levels(sr, x[5 * sr:-7 * sr], cyl, lo, hi)
        goal, left = spectrum(b)
        mix[:, 1] *= 10 ** ((ea.CAM_LEFT_DB - float(np.clip(left, -6, 6))) / 20)      # the dump has the 720S's lean in it
        tmp = tempfile.mktemp(suffix=".wav")

        def ours(db, notes):
            y = ea.onboard_mic(mix, spd, cockpit=True, car={"hz": FC, "db": db, "notes": notes}, rpm=rpm, thr=thr)
            wavfile.write(tmp, ea.SR, y.astype(np.float32))
            return note_levels(ea.SR, y, cyl, lo, hi, rpm=rpm)[0], spectrum(tmp)[0]
        db, amp = np.zeros(len(FC)), np.full(len(ORD), -99.0)
        have0 = None
        for it in range(6):
            notes = [[float(o), round(float(v), 1)] for o, v in zip(ORD, amp) if v > -45]
            have, sp = ours(db, notes)
            if it == 0:
                have0 = have.copy()
            db = tidy(db + smooth(goal - sp))
            if it == 5:
                break
            # raise only notes that are clearly missing; the rest is left as the game has it
            miss = want - have
            for i in range(len(ORD)):
                add = 10 ** (want[i] / 10) - 10 ** (have[i] / 10)
                if amp[i] < -90:
                    if miss[i] > 2.5 and want[i] > -32:
                        amp[i] = 10 * np.log10(add)
                else:
                    amp[i] = np.clip(amp[i] + np.clip(miss[i], -6, 6) * 0.8, -60, 0)
        w = (FC > 60) & (FC < 6000)
        key = CARS.get(n, n)
        eq[key] = {"hz": FC.round(1).tolist(), "db": db.round(2).tolist(), "left_db": round(float(np.clip(left, -6, 6)), 1), "notes": notes, **({"whine": WHINE[n]} if n in WHINE else {})}
        top = np.argsort(-want)[:8]
        print(f"{n:15s} real {rng_[0]:.0f}-{rng_[1]:.0f} rpm | main notes off by {np.abs(want - have0)[top].mean():4.1f} -> {np.abs(want - have)[top].mean():3.1f} dB, tone {np.abs(smooth(goal - sp)[w]).mean():3.1f} dB | added "
              + " ".join(f"{o:g}x:{v:.0f}" for o, v in notes), flush=True)
    json.dump(eq, open(out_p, "w"), indent=1)
