"""Pit stops you can hear: the game's own wheel guns at the moments the crew uses them (the same clock as pitcrew.py), the air jacks,
the car coming down on its wheels, the fuel coupling, and the murmur of the pit lane when the camera is in it.   LMU_PIT_SOUND=0..2"""
import math, os
import numpy as np

GUNS = ((-.10, .52), (2.82, 3.22), (5.50, 5.90), (8.18, 8.62))   # (as in pitcrew.pair, in parts of a 9.4 s stop)
C = 343.0


def band(rng, n, sr, lo, hi):
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(2, [lo, hi], "band", fs=sr, output="sos"), rng.normal(size=n + 256))[256:]
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def gun(rng, wavs, secs, sr):
    """one burst of the gun, as long as it's on the nut"""
    w = wavs[int(rng.integers(len(wavs)))] if wavs else band(rng, int(.7 * sr), sr, 300, 5000) * .6
    n = int((secs + .12) * sr)
    r = rng.uniform(.95, 1.06)
    x = np.interp(np.arange(int(len(w) / r)) * r, np.arange(len(w)), w).astype(np.float32)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    x = x[:n].copy()
    k = min(len(x), int(.03 * sr))
    x[-k:] *= np.linspace(1, 0, k)
    return x / (np.abs(x).max() + 1e-9)


def hiss(rng, secs, sr, lo=900, hi=9000, fall=.35):
    n = int(secs * sr)
    t = np.arange(n) / sr
    return band(rng, n, sr, lo, hi) * np.minimum(1, t / .012).astype(np.float32) * np.exp(-t / (secs * fall)).astype(np.float32)


def thump(rng, sr, f=62.0):
    t = np.arange(int(.35 * sr)) / sr
    x = np.sin(2 * math.pi * (f * t + 14 * (1 - np.exp(-t / .03)) * .03 * 10)) * np.exp(-t / .055) + .35 * band(rng, len(t), sr, 180, 1400) * np.exp(-t / .03)
    return (x / np.abs(x).max()).astype(np.float32)


def clunk(rng, sr):
    t = np.arange(int(.12 * sr)) / sr
    x = sum(a * np.sin(2 * math.pi * f * t) * np.exp(-t / d) for f, a, d in ((410, 1, .02), (1270, .7, .012), (2650, .4, .007))) + .4 * band(rng, len(t), sr, 600, 6000) * np.exp(-t / .008)
    return (x / np.abs(x).max()).astype(np.float32)


def events(stops, rng, wavs, sr):
    """[(when, how far back in the car's length, how loud, sound)] of a car's stops (car_health: stops)"""
    out = []
    for s in stops:
        ups = s[2]
        for i, (a, b) in enumerate(ups):
            out += [(a - .12, 2.2, .50, hiss(rng, .55, sr)), (b - .02, 2.2, .42, hiss(rng, .8, sr, 600, 7000, .25)), (b + .05, 0.0, .95, thump(rng, sr))]
        U, D = ups[-1]
        if D - U > 6:
            k = min((D - U) / 9.4, 1.25)
            for end, late in ((-1.4, 0.0), (1.4, rng.uniform(.08, .22))):
                for a, b in GUNS:
                    out.append((U + (a + late) * k, end, .85 * rng.uniform(.85, 1.1), gun(rng, wavs, (b - a) * k, sr)))
        a = (ups[0][1] if len(ups) > 1 else s[0] + .6) + .9
        b = U - (5.2 if D - U > 6 else .9)
        if b - a > 3:
            out += [(a, 1.0, .30, clunk(rng, sr)), (b, 1.0, .24, clunk(rng, sr)), (b + .03, 1.0, .10, hiss(rng, .3, sr, 1500, 8000))]
    return out


def add(shot, cam, right, inside, n, sr, core_sound, wav_file, ref):
    """(left, right) to add to the mix. cam, right: per frame (studio axes); ref: how loud the cars are (their level at 4 m)"""
    k = float(os.environ.get("LMU_PIT_SOUND", "1"))
    L, R = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if k <= 0:
        return None
    import car_health
    P = car_health.pits(shot)
    if not P:
        return None
    H = car_health.get(shot)
    t0, fps = float(shot.get("start_time") or 0), float(shot["fps"])
    near = min(float(np.linalg.norm(cam[::max(1, len(cam) // 60)] - np.array(v["box"]), axis=1).min()) for v in P.values())
    if near > 150:
        return None
    wavs = [wav_file(p) for p in (core_sound(f"wheelguns_{i}.wav") for i in (1, 2, 3)) if p]
    rng = np.random.default_rng(12)
    count = 0
    for cid, v in P.items():
        stops = (H.get(cid) or {}).get("stops") or []
        box = np.array(v["box"], float)
        if not stops or np.linalg.norm(cam[::max(1, len(cam) // 60)] - box, axis=1).min() > 150:
            continue
        for when, back, loud, x in events(stops, rng, wavs, sr):
            f = int(np.clip((when - t0) * fps, 0, len(cam) - 1))
            d = box - cam[f]
            D = float(np.linalg.norm(d))
            at = int((when - t0 + D / C) * sr)
            if at + len(x) <= 0 or at >= n:
                continue
            g = loud * k * ref * 4.0 / max(D, 3.0) * 10 ** (-.02 * D / 20) * (.22 if inside else 1.0)
            pan = float(np.clip(d @ right[f] / max(D, 1e-3), -1, 1)) * .85
            y = x[max(0, -at):][:n - max(0, at)]
            if inside or D > 25:                                 # through the body, or far off: the top goes
                from scipy.signal import butter, sosfilt
                y = sosfilt(butter(1, 900 if inside else max(1800, 9000 - 60 * D), "low", fs=sr, output="sos"), y).astype(np.float32)
            a = max(0, at)
            L[a:a + len(y)] += y * g * math.sqrt(.5 * (1 - pan))
            R[a:a + len(y)] += y * g * math.sqrt(.5 * (1 + pan))
            count += 1
    # the lane itself: generators, talk, tools (the game's own recording of it, very low)
    if near < 40 and not inside:
        tr = str(shot.get("track_name") or "").split("_")[0].lower()
        p = core_sound(f"{tr}_pitgarage_working.wav") or core_sound("pitgarage_working.wav")
        if p:
            w = wav_file(p)
            w = w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
            m = np.tile(w, n // len(w) + 2)
            o = int(t0 * sr) % len(w)
            q = np.interp(np.arange(n) / sr * fps, np.arange(len(cam)), [min(1.0, 8.0 / max(8.0, min(float(np.linalg.norm(c - np.array(v["box"]))) for v in P.values()))) for c in cam]) * .035 * ref * k
            L += (m[o:o + n] * q).astype(np.float32)
            R += (np.roll(m, sr // 7)[o:o + n] * q).astype(np.float32)
    if not count and near >= 40:
        return None
    print(f"  pit lane: {count} sounds of pit stops, {len(wavs)} wheel guns", flush=True)
    return L, R
