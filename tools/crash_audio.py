"""Crashes you can hear, made of the game's own recordings of them (another car, a wall; five strengths), as loud and as long as in the
real crash videos: against another car or a hard wall a crack that's over in a tenth of a second, with splinters and parts coming down
after it; into tyres only a dull thump below 300 Hz, far quieter (Lamborghini into the tyre wall at Raidillon: +18 dB at 40-120 Hz,
+10 dB at 120-300, nothing above; half a second long).
What was hit: crash_events.json (written by the render: crash.py), else the contacts in the replay.   LMU_IMPACT_GAIN=0.. louder"""
import json, math, os
import numpy as np

STEP = (4.0, 7.0, 11.0, 16.0)                                   # m/s into it: from here on the next stronger recording


def events(shot, car):
    """[(frame, m/s into it, what: car | rail | wall | tyres)] of one car, or None if nobody knows"""
    f = os.path.join(str(shot.get("out_dir") or ""), "crash_events.json")
    if os.path.exists(f):
        try:
            J = json.load(open(f))
            got = [(int(h["frame"]), float(h["speed"]), h["what"]) for h in J["hits"] if h["car"] == car.get("id")]
            if got:
                return got
        except Exception as e:  # noqa: BLE001
            print(f"crash sounds: {type(e).__name__} {e}", flush=True)
    try:
        import car_health
        T = (car_health.get(shot).get(int(car.get("id", -1))) or {}).get("touch")
    except Exception:  # noqa: BLE001
        return None
    if T is None:
        return None
    out = []
    for x in sorted(T, key=lambda q: -q[4]):
        if x[4] > 300 and all(abs(x[0] - q[0]) > .25 * float(shot["fps"]) for q in out):
            out.append((int(x[0]), min(x[4] / 170, 30.0), "car" if x[5] >= 0 else "rail"))
    return sorted(out)


def make(ev, fps, n, sr, inside, seed, find, load):
    """the sound, 1 = as loud as the engine flat out. find(name) -> file or None, load(file) -> samples"""
    from scipy.signal import butter, sosfilt, fftconvolve
    out = np.zeros(n + 6 * sr, np.float64)
    bank = {}

    def rec(*names):
        for q in names:
            if q not in bank:
                p = find(q.lower())
                x = load(p) if p else None
                bank[q] = None if x is None or not len(x) else x / (np.abs(x).max() + 1e-9)
            if bank[q] is not None:
                return bank[q]
        return np.zeros(1)

    def at(x, r):
        return np.interp(np.arange(max(2, int(len(x) / r))) * r, np.arange(len(x)), x)

    def put(x, t, g):
        a = int(t * sr)
        if a >= 0 and a < len(out):
            m = min(len(x), len(out) - a)
            out[a:a + m] += x[:m] * g
    flt = lambda x, f, kind, o=2: sosfilt(butter(o, f, kind, fs=sr, output="sos"), x)
    for f, v, what in ev:
        if v < 1.2:
            continue
        rng = np.random.default_rng(int(f) * 7 + seed)
        k = float(np.clip((v - 1.0) / 16.0, .05, 1.25))
        i = 1 + sum(v > s for s in STEP)
        t = f / fps
        r = lambda s=.06: float(rng.uniform(1 - s, 1 + s))
        if what == "tyres":
            x = at(rec(f"GT3_EXT_CRASH_{i}_wall.wav", "hit3_wall.wav"), .86 * r())
            x = np.pad(x, (0, int(.7 * sr)))
            tail = np.arange(int(.55 * sr)) / sr
            smear = rng.standard_normal(len(tail)) * np.exp(-tail / .13)              # (rubber gives: no edge to it at all)
            y = fftconvolve(x, smear / np.sqrt((smear ** 2).sum()))[:len(x)]
            y = flt(flt(y, 210, "low", 3), 34, "high") + .10 * flt(y, [210, 480], "band")
            y /= np.abs(y).max() + 1e-9
            put(y, t - .01, .55 + 1.5 * k)
            put(at(rec(f"GT3_EXT_CRASH_{i}_car.wav", "hit3_vehicle.wav"), .95 * r()), t, .10 + .35 * k)      # (its own bodywork, a little)
            for _ in range(int(3 + 8 * k)):                      # tyres that knock against each other
                put(flt(at(rec(f"GT3_EXT_CRASH_{int(rng.integers(1, 4))}_object.wav", "h_hit_object.wav"), r(.25)), 700, "low"), t + rng.exponential(.28) + .05, rng.uniform(.05, .16) * (.4 + k))
        else:
            kind = "car" if what == "car" else "wall"
            y = at(rec(f"GT3_EXT_CRASH_{i}_{kind}.wav", f"hit{i}_{'vehicle' if kind == 'car' else 'wall'}.wav"), r())
            g = (1.0 + 4.6 * k) * (1.0 if kind == "car" else .85)
            put(y, t - .004, g)
            if i >= 3:                                           # and what's behind it: the whole car goes with a thud, carbon tears
                z = at(rec(f"GT3_HIT{i}_car.wav", f"hit{i}_vehicle.wav"), r(.08))
                put(z, t + rng.uniform(.004, .02), g * (.38 if i == 3 else .55))
            if what == "rail":                                   # the rail rings and scrapes
                z = at(rec("scrape_barrier_ex.wav", "scrape.wav"), r(.1))
                m = int((.35 + .5 * k) * sr)
                a = int(rng.integers(0, max(1, len(z) - m)))
                z = z[a:a + m] * np.minimum(1, np.arange(len(z[a:a + m])) / (.02 * sr)) * np.exp(-np.arange(len(z[a:a + m])) / sr / (.16 + .22 * k))
                put(z, t + .02, g * .30)
        if v > 5:                                                # splinters, then the parts come down one by one
            soft = .35 if what == "tyres" else 1.0
            for _ in range(int(np.clip(5 * (v - 4), 5, 70))):
                late = rng.random() < .6
                d = .06 + rng.exponential(.12) if not late else rng.uniform(.4, .9 + .11 * min(v, 20))
                x = at(rec(f"GT3_EXT_CRASH_{int(rng.integers(1, 6))}_object.wav", "h_hit_object.wav"), rng.uniform(1.5, 3.4))
                x = flt(x, 900, "high") * 3 + .25 * x
                put(x, t + d, soft * rng.lognormal(-3.0, .55) * (.5 + k))
    out = out[:n]
    if inside:                                                   # heard through the seat and the helmet
        out = flt(out, 2600, "low") * 1.25
    return out
