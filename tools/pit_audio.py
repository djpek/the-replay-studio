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


def snap(rng, sr):
    """a quarter-turn catch, or a clip that lets go"""
    t = np.arange(int(.07 * sr)) / sr
    f = rng.uniform(.88, 1.15)
    x = sum(a * np.sin(2 * math.pi * q * f * t) * np.exp(-t / d) for q, a, d in ((1850, 1, .006), (3300, .7, .004), (760, .5, .010))) + .6 * band(rng, len(t), sr, 1500, 9000) * np.exp(-t / .004)
    k = int(rng.uniform(.018, .040) * sr)                        # (it opens, then it stops)
    x[k:] += .6 * x[:len(x) - k].copy()
    return (x / np.abs(x).max()).astype(np.float32)


def shell(rng, sr, soft=False):
    """a big carbon part that's pulled off, put on or laid down: a hollow knock and the rattle after it"""
    t = np.arange(int(.38 * sr)) / sr
    x = 1.0 * band(rng, len(t), sr, 160, 900) * np.exp(-t / .040) + .45 * band(rng, len(t), sr, 900, 4200) * np.exp(-t / .018)
    for _ in range(int(rng.integers(2, 5))):
        k = int(rng.uniform(.04, .22) * sr)
        n = len(t) - k
        x[k:] += rng.uniform(.12, .35) * band(rng, n, sr, 350, 2600) * np.exp(-t[:n] / .012)
    if soft:
        x = x * np.minimum(1, t / .03)
    return (x / np.abs(x).max()).astype(np.float32)


def whir(rng, secs, sr):
    """a cordless driver: the motor comes up, its gears whine, the clutch rattles at the end"""
    n = int(secs * sr)
    t = np.arange(n) / sr
    f = 330 * rng.uniform(.92, 1.1) * (1 - np.exp(-t / .06)) * np.where(t > secs - .12, .55, 1.0)
    ph = 2 * math.pi * np.cumsum(f) / sr
    x = .5 * np.sin(ph) + .35 * np.sin(2 * ph + 1) + .28 * np.sin(5 * ph) + .16 * np.sin(11 * ph + 2) + .20 * band(rng, n, sr, 1200, 6000)
    rat = (np.sin(2 * math.pi * 26 * t) > .6) * (t > secs - .16)
    x = x + rat * band(rng, n, sr, 700, 5000) * .9
    return (x * np.minimum(1, t / .02) * np.minimum(1, (secs - t) / .02) / 1.6).astype(np.float32)


def seen(path, rng, wavs, sr):
    """what the crew in the scene really does (pitcrew.py wrote it down): [(when, where in studio axes, how loud, sound)], and which cars"""
    import json
    d = json.load(open(path))
    out, cars = [], set()
    for kind, a, b, x, y, z, car in d["events"]:
        cars.add(str(car))
        at = (x, z, -y)
        put = lambda when, loud, w: out.append((when, at, loud * rng.uniform(.88, 1.1), w))
        if kind == "gun":
            put(a, .85, gun(rng, wavs, b - a, sr))
        elif kind == "up":
            put(a, .50, hiss(rng, .55, sr))
        elif kind == "down":
            put(a, .42, hiss(rng, .8, sr, 600, 7000, .25))
            put(a + .07, .95, thump(rng, sr))
        elif kind == "eased":
            put(a, .34, hiss(rng, 1.1, sr, 600, 6000, .4))
        elif kind == "wheel":
            put(a, .34, thump(rng, sr, 88.0))
            put(a + .01, .10, clunk(rng, sr))
        elif kind == "couple":
            put(a, .30, clunk(rng, sr))
        elif kind == "uncouple":
            put(a, .24, clunk(rng, sr))
            put(a + .03, .10, hiss(rng, .3, sr, 1500, 8000))
        elif kind == "clips":
            q = a + rng.uniform(0, .12)
            while q < b:
                put(q, rng.uniform(.10, .20), snap(rng, sr))
                q += rng.uniform(.16, .42)
        elif kind in ("off", "seat", "laid", "lid"):
            put(a, dict(off=.26, seat=.34, laid=.32, lid=.20)[kind], shell(rng, sr, kind == "off"))
            if kind == "seat":                                   # a slap or two, until it sits
                put(a + .28, .26, shell(rng, sr))
        elif kind == "driver":
            q = a
            while q < b - .5:
                n = rng.uniform(.45, 1.1)
                put(q, .12, whir(rng, n, sr))
                q += n + rng.uniform(.5, 2.4)
    return out, cars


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


def engine_runs(shot, car, t, car_dir, load, sr, riding):
    """(how much of the engine is to be heard, 0..1, the starter's own sound) over the times t (s of the replay), or None. They switch it
    off when it stands and start it when it's down on its wheels again; the game leaves it running."""
    if os.environ.get("LMU_PIT_ENGINE_OFF", "1") == "0":
        return None
    import glob
    import car_health
    stops = [q for q in (car_health.get(shot).get(car.get("id")) or {}).get("stops") or [] if q[1] > t[0] - 3 and q[0] < t[-1] + 3 and q[1] - q[0] > 4]
    if not stops:
        return None
    n, on, more = len(t), np.ones(len(t), np.float32), np.zeros(len(t), np.float32)
    F = sorted(os.path.basename(f) for f in glob.glob(os.path.join(car_dir, "**", "*starter*"), recursive=True) if f.lower().endswith(".wav"))
    F = [f for f in F if ("ext" in f.lower()) != riding] or F
    w = None
    for f in F:
        got = load(car_dir, f)
        if got is not None:
            w, q = got
            w = np.interp(np.arange(int(len(w) * sr / q)) * q / sr, np.arange(len(w)), w).astype(np.float32)[:int(2.6 * sr)]
            break
    for q in stops:
        off = q[0] + .7
        ups = [u for u in q[2] if u[1] - u[0] > 3.4]
        go = max(off + 1.5, min(ups[-1][1] + .1, q[1] - 1.3)) if ups else max(off + 1.5, q[1] - 1.9)
        crank = min(.85, .6 * len(w) / sr) if w is not None else .3
        on *= np.clip(np.interp(t, [off, off + .30, go + crank, go + crank + .18], [1, 0, 0, 1]), 0, 1).astype(np.float32)
        if w is not None:
            i = int(np.searchsorted(t, go))
            if 0 < i < n:
                y = w[:n - i] * .55
                k = min(len(y), int(.25 * sr))
                y = y.copy()
                y[-k:] *= np.linspace(1, 0, k, dtype=np.float32)
                more[i:i + len(y)] += y
    return on, more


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
    known, mine = os.path.join(str(shot.get("out_dir") or ""), "pit_events.json"), set()
    L_ = []                                                      # [(when, where, how loud, sound)]
    if os.path.exists(known):
        try:
            L_, mine = seen(known, rng, wavs, sr)
        except Exception as e:  # noqa: BLE001
            print(f"  pit events: {type(e).__name__} {e}")
    for cid, v in P.items():
        if str(cid) in mine:
            continue
        stops = (H.get(cid) or {}).get("stops") or []
        box = np.array(v["box"], float)
        if not stops or np.linalg.norm(cam[::max(1, len(cam) // 60)] - box, axis=1).min() > 150:
            continue
        L_ += [(when, box, loud, x) for when, _back, loud, x in events(stops, rng, wavs, sr)]
    for when, where, loud, x in L_:
        f = int(np.clip((when - t0) * fps, 0, len(cam) - 1))
        d = np.asarray(where, float) - cam[f]
        D = float(np.linalg.norm(d))
        at = int((when - t0 + D / C) * sr)
        if at + len(x) <= 0 or at >= n or D > 150:
            continue
        g = loud * k * ref * 4.0 / max(D, 2.5) * 10 ** (-.02 * D / 20) * (.22 if inside else 1.0)
        pan = float(np.clip(d @ right[f] / max(D, 1e-3), -1, 1)) * .85
        y = x[max(0, -at):][:n - max(0, at)]
        if inside or D > 25:                                     # through the body, or far off: the top goes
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
