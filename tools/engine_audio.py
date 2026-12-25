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

# numpy's math libraries otherwise start a thread per core; next to a running
# render they fight for the CPU and a 2-minute mix took over 35 minutes
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np

SR = 48000
LMU = os.path.expanduser(os.environ.get("LMU_ASSETS", "~/lmu-analysis"))
VEH = os.path.join(LMU, "batch_output", "Vehicles")
SPEED_OF_SOUND = 343.0
FIXED = float(os.environ.get("LMU_AUDIO_FIXED") or 0)     # how loud a car at 4 m is taken to be, instead of listening to it
CORE_SOUNDS = os.path.expanduser(os.environ.get(
    "LMU_CORE_SOUNDS",
    "~/lmu-analysis/analysis/sky_audit_2026-11-26/core_all_runtime_capture_2026-11-26/all_core_remaining/Sounds"))
_core_index = None


def core_sound(base):
    global _core_index
    if _core_index is None:
        _core_index = {}
        for f in glob.glob(os.path.join(CORE_SOUNDS, "**", "*"), recursive=True):
            if f.lower().endswith(".wav"):
                _core_index.setdefault(os.path.basename(f).lower(), f)
    return _core_index.get(base)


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
    for f in glob.glob(os.path.join(car_dir, "Extracted", "**", "*.wav"), recursive=True) + \
            glob.glob(os.path.join(car_dir, "Extracted", "**", "*.WAV"), recursive=True):
        if os.path.basename(f).lower() == base or base.startswith("_") and os.path.basename(f).lower().endswith(base):
            hit = f
            break
    hit = hit or core_sound(base)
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


ENGINE_SIDES = ("coastfront", "coastrear", "powerfront", "powerrear")


KERB_GAIN = [2.0]      # in the car; from the fence a kerb is a rattle under the engine (outside_engine)


def engine_loops(node, out, gate=None):
    """Flatten the engine part of a bank into [(sample, vol_specs, pitch_spec)]."""
    if isinstance(node, list):
        for n in node:
            engine_loops(n, out, gate)
        return
    if not isinstance(node, dict):
        return
    if "template" in node and isinstance(node["template"], dict):
        # per-wheel templates (tyre skid / scrub / road): "XX" -> FL FR RL RR.
        # We only have whole-car values, so play it once keyed on the averages
        # (slipSpeedAvg, availForceAvg ...). Skipped before: no tyre sounds at all.
        tp = node["template"]
        ev = tp.get("event")
        if ev is not None:
            ev = json.loads(json.dumps(ev).replace(tp.get("find", "XX"), "Avg"))
            engine_loops(ev, out, gate)
        return
    for kind in ("multi", "crossfade", "bank"):
        if kind in node:
            n = node[kind]
            g = list(gate or [])
            if isinstance(n, dict) and "volume" in n:
                g.append(n["volume"])
            if isinstance(n, dict) and n.get("direction") and (n.get("cone") or n.get("name") in ENGINE_SIDES):
                # heard from the front or from behind: full inside the first angle, fading to the last
                # number at the second (whole angles, so half each side)
                a0, a1, far = n.get("cone") or (180, 270, 0.0)
                a0, a1 = a0 / 2.0, max(a1, a0 + 1) / 2.0
                pts = [[0, 1, 0], [a0, 1, 0], [a1, far, 0], [180.1, far, 0]]
                if abs(n["direction"][0]) > 90:
                    pts = [[180 - x, y, 0] for x, y, _ in reversed(pts)]
                g.append({"key": "aspect", "value": pts})
            evs = n.get("events", [])
            if kind == "crossfade" and n.get("bankKey", "").startswith("terrain"):
                # One branch per surface, in a different order per bank: play the
                # "road" branch always, the rumble (kerb) branches only on kerbs.
                def nm(e):
                    x = next(iter(e.values()), None) if isinstance(e, dict) else None
                    return (x.get("name", "") if isinstance(x, dict) else "").lower()
                road = [e for e in evs if nm(e) == "road"] or evs[-1:]
                engine_loops(road, out, g)
                if os.environ.get("LMU_DEBUG_KERB"):
                    print("  terrain branches:", [nm(e) for e in evs], flush=True)
                for e in evs:
                    if nm(e).startswith("rumble"):
                        # the game mixes its rumble samples quietly (under the
                        # in-game engine); on video they were close to silent
                        kg = float(os.environ.get("LMU_KERB_GAIN", KERB_GAIN[0]))
                        engine_loops(e, out, g + [{"key": "kerb", "value": [[0, 0, 0], [1, kg, 0]]}])
                return
            engine_loops(evs, out, g)
            return
    if "loop" in node:
        lp = node["loop"]
        if "sample" in lp:
            out.append((lp["sample"], list(gate or []) + ([lp["volume"]] if "volume" in lp else []),
                        lp.get("pitch"), lp.get("loopSample")))


LAYERS = ("engine", "MGU", "transmission", "brakes", "skid", "scrub", "suspension", "road", "windNoise")


def outside_engine(snd):
    """Loops of the outside-camera bank (the one whose engine uses '_ext'
    samples): engine, wind, tyres, road, brakes, suspension. Also returns
    the shift samples."""
    best, best_ext, shifts = [], -1, {}
    was, KERB_GAIN[0] = KERB_GAIN[0], 0.2
    for ev in snd.get("events", []):
        bank = ev.get("bank", {})
        loops, sh = [], {}
        for e in bank.get("events", []):
            if not isinstance(e, dict):
                continue
            node = next(iter(e.values()), None)
            name = node.get("name") if isinstance(node, dict) else None
            if name in LAYERS and name not in MUTED:
                engine_loops(e, loops)
            elif name in ("shiftUp", "shiftDown"):
                found = []
                engine_bursts(e, found)
                sh[name] = found
        ext = sum("_ext" in l[0].lower() or "ext_" in l[0].lower() for l in loops)
        if ext > best_ext:
            best, best_ext, shifts = loops, ext, sh
    KERB_GAIN[0] = was
    return best, shifts


INSIDE_LAYERS = tuple(l for l in LAYERS if l != "MGU")       # (hybrid_whine plays the motor inside)
# LMU_MUTE_LAYERS=road,brakes: leave some of the game's sound layers out (for tracking down a sound)
MUTED = set(x.strip() for x in os.environ.get("LMU_MUTE_LAYERS", "").split(",") if x.strip())


def inside_engine(snd):
    """Loops of the cockpit bank ('inside': engine recorded in the car,
    gearbox whine, inside wind) and its shift samples, or None."""
    for ev in snd.get("events", []):
        bank = ev.get("bank", {})
        if str(bank.get("name", "")).lower() != "inside":
            continue
        loops, sh = [], {}
        for e in bank.get("events", []):
            if not isinstance(e, dict):
                continue
            node = next(iter(e.values()), None)
            name = node.get("name") if isinstance(node, dict) else None
            if name in INSIDE_LAYERS and name not in MUTED:
                engine_loops(e, loops)
            elif name in ("shiftUp", "shiftDown"):
                found = []
                engine_bursts(e, found)
                sh[name] = found
        if loops:
            # the gearbox whine sits further back in real onboard footage
            # (this 0.4 default never applied: plain numbers were skipped; the
            # whine people liked was at 1.0)
            tg = float(os.environ.get("LMU_WHINE", "1.0"))
            # quieter still at low / mid speed; fast it's right (user, Dec 7)
            lo = float(os.environ.get("LMU_WHINE_LOW", "0.75"))
            by_speed = {"key": "wheelRPM_Avg", "value": [[0, lo, 0], [700, lo, 0], [1550, 1.0, 0], [5000, 1.0, 0]]}
            gain = {"key": "wheelRPM_Avg", "value": [[0, tg, 0], [1e9, tg, 0]]}
            loops = [(sm, list(v) + [gain, by_speed] if "tranny" in sm.lower() or "transmission" in sm.lower() else v, p, ls)
                     for sm, v, p, ls in loops]
            return loops, sh
    return None


def engine_bursts(node, out):
    if isinstance(node, list):
        for n in node:
            engine_bursts(n, out)
    elif isinstance(node, dict):
        for k, v in node.items():
            if k == "sample" and isinstance(v, str):
                out.append(v)
            else:
                engine_bursts(v, out)


# ------------------------------------------------------------------ synthesis

def synth_car(loops, car_dir, env, n_out):
    """Mono signal at SR from the bank's loops, curves keyed on env arrays."""
    out = np.zeros(n_out, dtype=np.float32)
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


# ------------------------------------------------------------------ extra layers

_rng = np.random.default_rng(397)


def onepole(x, a):
    """Simple one-pole low-pass (a = 0..1, per-sample smoothing)."""
    from scipy.signal import lfilter
    return lfilter([a], [1, -(1 - a)], x).astype(np.float32)


def band(x, lo, hi):
    from scipy.signal import butter, sosfilt
    sos = butter(2, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def noise(n):
    return _rng.standard_normal(n).astype(np.float32)


def find_car_wav(car_dir, pattern):
    hits = sorted(glob.glob(os.path.join(car_dir, "Extracted", "**", pattern), recursive=True))
    return hits[0] if hits else None


def wav_file(path):
    w = wave.open(path)
    n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[sw]).astype(np.float32)
    a = (a - 128) / 128 if sw == 1 else a / float(2 ** (8 * sw - 1))
    a = a.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        a = np.interp(np.arange(int(len(a) * SR / sr)) * sr / SR, np.arange(len(a)), a).astype(np.float32)
    return a


LMP3 = ("Ligier", "Duqueine", "Ginetta")
HYPER = ("Ferrari_499P", "Toyota", "Peugeot", "Porsche_963", "Cadillac", "BMW_M_Hybrid", "Alpine",
         "Lamborghini_SC63", "Isotta", "Genesis", "Aston_Martin_Valkyrie", "SGC", "Vandervell")


# Spectrum of real downshift cracks (Ligier LMP3, Road America, measured from
# the user's recording): Hz -> dB relative to the peak.
CRACK_EQ = [(30, -18), (41, -8), (57, -8), (79, -10), (109, -6), (128, 0), (150, -1.5), (176, -8),
            (207, -6.6), (243, -14), (286, -21), (394, -20), (544, -18), (751, -18), (1036, -20.7),
            (1430, -21), (1973, -27), (2722, -30), (3757, -38.5), (5184, -46.6), (7153, -62), (9871, -75),
            (16000, -80)]


POP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sounds")
_POPS = None


def recorded_pops():
    """Real backfire pops cut from the user's Road Atlanta pit-exit clip:
    one ~10 ms broadband bang, ~8x louder than the engine, almost no tail."""
    global _POPS
    if _POPS is None:
        _POPS = []
        for nm in ("pop_rh_1.wav", "pop_rh_2.wav"):
            path = os.path.join(POP_DIR, nm)
            if not os.path.exists(path):
                continue
            d = wav_file(path)
            _POPS.append((d / (np.abs(d).max() + 1e-9)).astype(np.float32))
    return _POPS


def shift_crack(strength):
    """A single loud backfire pop. Uses the recorded pops when present,
    otherwise a short synthetic bang. No second bang, no long echoes."""
    pops = recorded_pops()
    if pops:
        pop = pops[np.random.randint(len(pops))].copy()
        # small pitch variation so repeated pops don't sound identical
        r = 0.9 + 0.2 * np.random.rand()
        pop = np.interp(np.arange(0, len(pop) - 1, r), np.arange(len(pop)), pop).astype(np.float32)
    else:
        n = int(SR * 0.04)
        t = np.arange(n) / SR
        pop = (band(noise(n), 300, 6000) * np.exp(-t * 300.0)
               + np.where(t < 0.004, np.sin(np.pi * t / 0.004), 0.0)).astype(np.float32)
    # one faint wall slap so it sits in the space
    out = np.zeros(len(pop) + int(SR * 0.06), dtype=np.float32)
    out[: len(pop)] += pop
    d = int(SR * 0.045)
    out[d: d + len(pop)] += onepole(pop, 0.3) * 0.12
    return (out / (np.abs(out).max() + 1e-9) * strength).astype(np.float32)


def shift_events(rpm_f, thr_f, spd_f, brk_f, fps):
    """Frame indices of upshifts (rpm falls fast under power) and downshifts
    (rpm jumps up while braking / lifting and slowing) in the replay data."""
    ups, downs = [], []
    n, gap = len(rpm_f), max(1, int(0.3 * fps))
    last = -gap
    for i in range(2, n - 2):
        # (the replay logs the ignition cut itself: throttle 0 for a frame at
        # the shift, so look at the throttle around it)
        if rpm_f[i + 1] - rpm_f[i - 1] < -600 and thr_f[max(0, i - 4):i + 4].max() > 0.4 and spd_f[i] > 8 \
                and i - last > gap:
            ups.append(i)
            last = i
    last = -gap
    for i in range(2, n - 2):
        slowing = spd_f[i - 2] - spd_f[min(n - 1, i + 2)] > 0.3
        if rpm_f[i + 1] - rpm_f[i - 1] > 350 and (brk_f[i] > 0.15 or thr_f[i] < 0.2) and slowing and i - last > gap:
            downs.append(i)
            last = i
    return ups, downs


def car_extras(car_dir, rpm, thr, speed, brake, shifts, n, down_at=None):
    """Gear shifts: the game's shift sample on every shift, plus one loud
    backfire pop per shift, loudest on LMP3s and GT3s."""
    out = np.zeros(n, dtype=np.float32)
    v = speed
    name = os.path.basename(car_dir)
    crack_gain = 1.8 if name.startswith(LMP3) else 0.7 if name.startswith(HYPER) else 1.3
    samples = {}
    for kind, names in (shifts or {}).items():
        for nm in names:
            w = load_wav(car_dir, nm)
            if w is not None:
                d, sr = w
                if sr != SR:
                    d = np.interp(np.arange(int(len(d) * SR / sr)) * sr / SR, np.arange(len(d)), d).astype(np.float32)
                samples[kind] = d * 0.5
                break
    def put(d, k):
        if d is None:
            return
        e = min(n, k + len(d))
        out[k:e] += d[: e - k]

    # upshifts: a clear rpm drop under power
    step = int(SR * 0.08)
    k = step
    while k < n - step:
        if v[k] > 8 and rpm[k] - rpm[k - step] < -700 and thr[k] > 0.5:
            put(shift_crack(crack_gain * 0.8), k)
            put(samples.get("shiftUp"), k)
            k += int(SR * 0.3)
        else:
            k += step // 4
    # downshifts: while braking, one every ~25 km/h of speed lost (replay rpm
    # for other cars is too coarse to see them directly)
    if down_at:
        # downshifts seen in the rpm data: pop + shift sample right on the blip
        for k in down_at:
            if 0 <= k < n:
                put(shift_crack(crack_gain * (0.85 + 0.3 * np.random.rand())), k)
                put(samples.get("shiftDown"), k)
        return out
    lost, last, k = 0.0, -SR, 0
    hop = int(SR * 0.02)
    while k < n - hop:
        braking = brake[k] > 0.15 or (thr[k] < 0.1 and v[k] - v[min(n - 1, k + hop * 10)] > 0.6)
        if braking and v[k] > 12:
            lost += max(0.0, v[k] - v[k + hop])
            if lost > 7.0 and k - last > int(SR * 0.22):
                put(shift_crack(crack_gain * (0.85 + 0.3 * np.random.rand())), k)
                put(samples.get("shiftDown"), k)
                lost, last = 0.0, k
        else:
            lost = 0.0
        k += hop
    return out


def reverb(stereo, wet=0.18, length=0.9):
    """Short outdoor-ish reverb: decaying filtered noise impulse, per channel."""
    from scipy.signal import fftconvolve
    n_ir = int(SR * length)
    t = np.arange(n_ir) / SR
    out = np.zeros_like(stereo)
    for ch in range(2):
        ir = noise(n_ir) * np.exp(-t * 5.5)
        ir = onepole(ir, 0.25)
        ir[: int(SR * 0.025)] = 0  # pre-delay
        ir /= np.sqrt((ir ** 2).sum()) + 1e-9
        out[:, ch] = fftconvolve(stereo[:, ch], ir, mode="full")[: len(stereo)]
    return (stereo * (1 - wet) + out * wet).astype(np.float32)


def agc(stereo, amount=0.6, thr_db=-24.0, att=0.01, rel=0.3):
    """A camera's automatic gain: loud passages pulled down, quiet ones up a
    little, with the slow release that makes it 'pump' (GoPro)."""
    from scipy.signal import lfilter
    m = np.sqrt(np.mean(stereo ** 2, axis=1) + 1e-12)
    a_a, a_r = math.exp(-1 / (SR * att)), math.exp(-1 / (SR * rel))
    env = lfilter([1 - a_r], [1, -a_r], m)          # slow follower (release)
    env = np.maximum(env, lfilter([1 - a_a], [1, -a_a], m))
    ref = 10 ** (thr_db / 20) * float(np.percentile(m, 99) + 1e-9)
    g = np.where(env > ref, (env / ref) ** (-amount), 1.0)
    return (stereo * g[:, None]).astype(np.float32)


def mic_profile(mix, prof):
    """Colouring of the recording device: 'phone' (the iPhone look, as is),
    'tv' (broadcast shotgun mics: full range, wide), 'gopro' (small action-cam
    mic: no bass, bright, narrow, pumping auto-gain)."""
    from scipy.signal import butter, sosfilt
    if prof == "tv":
        mid, side = (mix[:, 0] + mix[:, 1]) / 2, (mix[:, 0] - mix[:, 1]) / 2
        mix = np.stack([mid + 1.25 * side, mid - 1.25 * side], axis=1)
        mix = agc(mix, amount=0.25, thr_db=-18.0, att=0.02, rel=0.5)
    elif prof == "gopro":
        for ch in range(2):
            x = sosfilt(butter(2, 110, "high", fs=SR, output="sos"), mix[:, ch])
            pres = sosfilt(butter(2, [2300, 4800], "band", fs=SR, output="sos"), x)
            x = x + 0.6 * pres                             # ~+4 dB presence bump
            x = sosfilt(butter(2, 13000, "low", fs=SR, output="sos"), x)
            mix[:, ch] = x
        mid, side = (mix[:, 0] + mix[:, 1]) / 2, (mix[:, 0] - mix[:, 1]) / 2
        mix = np.stack([mid + 0.4 * side, mid - 0.4 * side], axis=1)
        mix = agc(mix, amount=0.6, thr_db=-26.0, att=0.008, rel=0.35)
    return mix.astype(np.float32)


PROFILE = os.environ.get("LMU_MIC_PROFILE", "phone").lower()
PROFILE_WIND = {"phone": 1.0, "tv": 0.3, "gopro": 1.8}
PROFILE_REVERB = {"phone": 1.0, "tv": 0.6, "gopro": 0.8}


def estimate_rpm(speed, redline=7500.0):
    """No rpm in the replay: fake a 6-speed gearbox from speed."""
    gears = [32.0, 46.0, 58.0, 70.0, 82.0, 95.0]  # top speed (m/s) per gear at redline
    rpm = np.zeros_like(speed)
    for i, v in enumerate(speed):
        g = next((k for k, top in enumerate(gears) if v < top * 0.97), len(gears) - 1)
        rpm[i] = max(1800.0, redline * v / gears[g])
    return rpm


KERB_KEYS = ("rmbl", "curb", "kerb", "rumbl")


def kerb_points(shot):
    """Kerb surface points of the shot's track (lite game track, glTF space)."""
    model = (shot.get("track") or {}).get("model") or ""
    loc = os.path.basename(os.path.dirname(model))
    lite = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "tracks", loc + ".lite.glb")
    if not loc or not os.path.exists(lite):
        return None
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from align_track2 import road_samples
        from scipy.spatial import cKDTree
        pts = road_samples(lite, KERB_KEYS, step=0.3)
        # ground plane (x, z): wheel contact patches vs the kerb surface
        return cKDTree(np.asarray(pts)[:, [0, 2]]) if len(pts) else None
    except Exception as e:  # noqa: BLE001
        print(f"  kerbs: {e}")
        return None


def wind_gopro(cam, fps, n, level, ref_rms):
    """Wind on a GoPro-style camera out in the airflow. Not a smooth hiss:
    turbulence hits the mic ports in bursts, so it's a choppy low buffet
    (heavy-tailed 5-40 Hz modulation), occasional thumps that overload the
    tiny mic (soft clipping -> crackle), a faint housing whistle, and each
    mic port gets its own gusts. Returns (wind stereo, buffet envelope 0..1
    for the camera's gain ducking)."""
    from scipy.signal import butter, lfilter, sosfilt
    rng = np.random.default_rng(4321)
    nf = len(cam)
    v = np.zeros(nf)
    if nf > 1:
        step = np.linalg.norm(np.diff(cam, axis=0), axis=1) * fps
        step[step > 120.0] = 0.0
        v[1:] = step
        v[0] = v[1]
    k = max(1, int(fps * 0.25))
    v = np.convolve(v, np.ones(k) / k, mode="same")
    t = np.arange(n) / SR
    vs = np.interp(t, np.arange(nf) / fps, v)
    sp = np.clip(vs / 60.0, 0, 1.6)                 # 1.0 ~ 216 km/h
    amp = sp ** 2

    def smooth_noise(rate_hz, seed_n):
        """Band-limited noise at roughly rate_hz, unit variance."""
        m = max(4, int(t[-1] * rate_hz) + 4) if n > 1 else 4
        g = rng.standard_normal(m)
        x = np.interp(t, np.linspace(0, t[-1] if n > 1 else 1, m), g)
        return x / (x.std() + 1e-9)

    lo_sos = butter(4, [35 / (SR / 2), 420 / (SR / 2)], "band", output="sos")
    mid_sos = butter(2, [500 / (SR / 2), 2500 / (SR / 2)], "band", output="sos")
    hi_sos = butter(2, [3000 / (SR / 2), 9000 / (SR / 2)], "band", output="sos")
    gust = np.exp(0.45 * smooth_noise(0.6, 0))      # slow gusts, shared
    out, env_all = [], []
    for ch in range(2):
        # buffeting: turbulence blobs at 5-40 Hz, log-normal so some hit hard
        chop = np.exp(0.9 * (0.6 * smooth_noise(8.0, ch) + 0.4 * smooth_noise(30.0, ch)))
        chop /= np.mean(chop)
        env = amp * gust * chop
        w = rng.standard_normal(n)
        low = sosfilt(lo_sos, w)
        low /= low.std() + 1e-9
        mid = sosfilt(mid_sos, rng.standard_normal(n))
        mid /= mid.std() + 1e-9
        hi = sosfilt(hi_sos, rng.standard_normal(n))
        hi /= hi.std() + 1e-9
        # thumps: short low bursts, more often the faster it goes
        thump = np.zeros(n)
        rate = 1.5 * sp                              # per second
        pos = np.flatnonzero(rng.random(n) < rate / SR)
        kern = np.exp(-np.arange(int(0.06 * SR)) / (0.012 * SR)) * np.sin(2 * np.pi * 55 * np.arange(int(0.06 * SR)) / SR)
        for p0 in pos:
            seg = kern[: n - p0] * (0.6 + rng.random() * 1.4)
            thump[p0:p0 + len(seg)] += seg
        sig = env * (low * 1.0 + mid * 0.22 * np.sqrt(sp) + hi * 0.08 * sp) + thump * amp * 2.5
        # the little mic overloads on the big buffets: soft clip (crackle)
        drive = 2.2
        sig = np.tanh(drive * sig / (np.percentile(np.abs(sig), 99.5) + 1e-9)) / np.tanh(drive)
        sig *= amp / (np.sqrt(np.mean(amp ** 2)) + 1e-9)
        out.append(sig)
        env_all.append(env)
    wind = np.stack(out, axis=1)
    # faint housing whistle, pitch rising with airspeed, wandering a little
    f0 = 900 + 700 * sp + 60 * smooth_noise(0.3, 9)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    whistle = np.sin(ph) * 0.025 * np.clip(sp - 0.4, 0, None) * np.exp(0.6 * smooth_noise(1.5, 7))
    wind += whistle[:, None]
    e = np.mean(env_all, axis=0)
    e = np.convolve(e, np.ones(int(0.03 * SR)) / int(0.03 * SR), mode="same")
    duck = np.clip(e / (np.percentile(e, 98) + 1e-9), 0, 1.5) if e.max() > 0 else e
    return (wind * (ref_rms * 0.9 * level)).astype(np.float32), duck


def wind_noise(cam, fps, n, level, ref_rms):
    """Wind on the camera's microphone: filtered noise with gusts and a low
    buffet, growing with the square of the camera's speed through the air
    (a camera on the car hears the car's speed, a parked TV camera nothing).
    Stereo (two noise streams). ref_rms: the engine mix's loudness."""
    from scipy.signal import butter, lfilter
    rng = np.random.default_rng(1234)
    nf = len(cam)
    v = np.zeros(nf)
    if nf > 1:
        step = np.linalg.norm(np.diff(cam, axis=0), axis=1) * fps
        step[step > 120.0] = 0.0  # cuts between cameras, not motion
        v[1:] = step
        v[0] = v[1]
    k = max(1, int(fps * 0.25))
    v = np.convolve(v, np.ones(k) / k, mode="same")  # ease in/out
    t = np.arange(n) / SR
    vs = np.interp(t, np.arange(nf) / fps, v)
    amp = np.clip((vs / 70.0) ** 2, 0, 2.5)
    bright = np.clip(vs / 80.0, 0, 1.2)
    # slow gusts (0.2 - 2 Hz) from smoothed noise
    g = rng.standard_normal(n // 2400 + 4)
    gust = np.interp(t, np.linspace(0, t[-1] if n > 1 else 1, len(g)), g)
    gust = 1.0 + 0.35 * np.convolve(gust, np.ones(4800) / 4800, mode="same") * 3
    out = []
    for ch in range(2):
        w = rng.standard_normal(n).astype(np.float32)
        b, a = butter(2, 90 / (SR / 2), "low")
        low = lfilter(b, a, w) * 6.0           # buffeting rumble
        b, a = butter(2, [250 / (SR / 2), 1400 / (SR / 2)], "band")
        mid = lfilter(b, a, w) * 2.2           # roar
        b, a = butter(2, [1500 / (SR / 2), 6000 / (SR / 2)], "band")
        hi = lfilter(b, a, w) * 0.9            # hiss at speed
        sig = low + mid * (0.4 + 0.6 * bright) + hi * bright ** 2
        sig = sig / (np.sqrt(np.mean(sig ** 2)) + 1e-9)
        out.append(sig * amp * gust)
    wind = np.stack(out, axis=1).astype(np.float32)
    return wind * (ref_rms * 0.9 * level)


def _biquad(kind, f0, gain_db=0.0, q=0.707):
    """RBJ cookbook biquad (b, a) at SR."""
    A = 10 ** (gain_db / 40.0)
    w = 2 * math.pi * f0 / SR
    cw, sw = math.cos(w), math.sin(w)
    al = sw / (2 * q)
    if kind == "low":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    elif kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * math.sqrt(A) * al
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
            a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
            a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    return np.array(b) / a[0], np.array(a) / a[0]


# onboard camera mic, matched to real in-car footage (McLaren 720S GT3 Evo,
# Le Mans 2026): chassis boom / rumble under 250 Hz, dull top (cheap capsule +
# housing), squashed dynamics (camera AGC)
MIC_EQ = [("lowshelf", 140.0, 19.0, 0.7), ("peak", 50.0, 6.0, 0.8), ("peak", 190.0, 8.0, 0.9),
          ("peak", 380.0, -3.0, 1.0), ("highshelf", 2500.0, -3.0, 0.7),
          ("low", 11000.0, 0.0, 0.6)]


# the game's cockpit recording already has the boom; matched to real 720S
# onboard (IMSA Road Atlanta 2026): tight low end, punchy 120-250 Hz
MIC_EQ_COCKPIT = [("lowshelf", 135.0, -15.0, 0.7), ("peak", 200.0, 6.5, 0.9), ("peak", 3000.0, 2.5, 0.8),
                  ("highshelf", 2200.0, 2.0, 0.7), ("low", 9000.0, 0.0, 0.6)]


def _velvet(ms, seed, tau_ms, density=2000.0):
    """Sparse random +-1 impulse response with an exponential decay: a cheap,
    smooth decorrelator (each seed gives an independent 'cabin')."""
    rng = np.random.default_rng(seed)
    N = int(SR * ms / 1000)
    taps = np.sort(rng.choice(N, max(8, int(N / SR * density)), replace=False))
    ir = np.zeros(N)
    ir[taps] = rng.choice([-1.0, 1.0], len(taps)) * np.exp(-taps / (SR * tau_ms / 1000))
    return ir / np.sqrt((ir ** 2).sum())


CAM_LEFT_DB = float(os.environ.get("LMU_MIC_LEFT_DB", "5.8"))


def car_mic(vehicle):
    """How this car's real onboard recording differs from the 720S colouring:
    {"hz": [...], "db": [...], "left_db": x} from models/lmu/mic_eq.json
    (fitted by tools/mic_fit.py), or None = the 720S as it is."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu")
    if os.environ.get("LMU_CAR_MIC", "1") == "0":
        return None
    try:
        eq = json.load(open(os.path.join(d, "mic_eq.json")))
        car = json.load(open(os.path.join(d, "index.json")))["vehicles"][str(vehicle).upper()]["car"].upper()
        return next((dict(v, key=k) for k, v in eq.items() if k in car), None)
    except (OSError, KeyError, ValueError):
        return None


def engine_notes(rpm, thr, notes, n, seed=5):
    """The engine notes the game's cockpit recordings lack: tones at multiples ("orders") of the crank
    speed, at the level measured in the car's real onboard. notes = [[order, db], ...] relative to the
    rest of the sound. A real engine never holds a note still, so each wavers a little in level and
    timing; off the throttle they drop back."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    ph = 2 * np.pi * np.cumsum(rpm / 60.0) / SR
    kn = int(SR * 0.03)
    m = n // kn + 3
    at = np.arange(n) / kn
    out = np.zeros((n, 2))
    load = 0.22 + 0.78 * np.clip(thr, 0, 1)
    load = lfilter([1 / 480.0], [1, -(1 - 1 / 480.0)], load)
    for o, db in notes:
        wob = np.interp(at, np.arange(m), np.clip(rng.normal(1, 0.28, m), 0.35, 1.8))
        jit = np.interp(at, np.arange(m), np.cumsum(rng.normal(0, 0.16, m)))
        a = 10 ** (db / 20.0) * math.sqrt(2) * wob * load
        p0, d = rng.uniform(0, 6.28), rng.uniform(-0.5, 0.5)
        out[:, 0] += a * np.sin(o * ph + p0 + jit)
        out[:, 1] += a * np.sin(o * ph + p0 + jit + d)        # nearly the same on both sides
    return out


# The electric motor on the front axle of the hybrids that have one; the straights and the braking are
# made here, the slow corners are the game's own recording. Measured in real
# WEC onboards whose picture shows the speed: "hz" = pitch of multiple 1 per km/h; then multiple: dB under everything
# else heard at that moment. push = on the throttle above the 190 km/h the rules allow it from (a steady whine),
# charge = braking. chop = slower than that and off the throttle: the game's own recording of the uneven chatter
# (file, the km/h it was recorded at, dB under everything else).
HYBRID = {
    "FERRARI_499P": {"hz": 16.3, "push": {0.5: -14, 1: -10, 1.5: -30, 2: -19}, "charge": {0.5: -5, 1: -5, 1.5: -16, 2: -20, 2.5: -32, 3: -23},
                     "chop": ("_in_trans_180_on.wav", 163.0, -7.0)},
    "TOYOTA_GR10": {"hz": 6.25, "push": {1: -17, 2: -23, 3.5: -25}, "charge": {1: -7, 2: -16, 3.5: -21}, "chop": ("_in_trans_100_on.wav", 90.0, -12.0)},
    "PEUGEOT_9X8": {"hz": 6.5, "push": {1: -20}, "charge": {1: -8, 2: -19}, "chop": ("_in_trans_100_on.wav", 90.0, -12.0)},
}


def hybrid_whine(x, speed, brake, thr, car, seed=9):
    """The front motor's whine for the cockpit sound x (samples x 2). LMU_HYBRID scales it (0 = off)."""
    from scipy.signal import butter, medfilt, sosfiltfilt
    h = HYBRID.get((car or {}).get("key"))
    k = float(os.environ.get("LMU_HYBRID", "1"))
    if not h or k <= 0:
        return None
    n = len(x)
    hop = SR // 200                                        # the slow things are worked out 200 times a second
    m = n // hop + 2
    at = np.arange(n) / hop
    pick = np.minimum(np.arange(m) * hop, n - 1)
    slow = lambda y, hz: sosfiltfilt(butter(2, hz, fs=200, output="sos"), y)
    rng = np.random.default_rng(seed)
    kmh = np.maximum(speed[pick] * 3.6, 0)
    e = np.sqrt(np.interp(np.arange(m) * hop, np.arange(0, n, hop) + hop / 2, np.add.reduceat((x ** 2).mean(1), np.arange(0, n, hop)) / hop))
    ref = np.sqrt(np.maximum(slow(e ** 2, 1.2), 1e-10))
    dv = np.gradient(slow(kmh, 3.0)) * 200                 # km/h per second
    b, t = brake[pick], thr[pick]
    # as strong as the braking: a touch of the pedal in a slow corner hardly charges, and the last bit is the discs' alone
    # (the replay's brake jumps to 0.67 for single frames, even on the throttle: those are left out)
    b = medfilt(b, 41)
    hard = np.clip(np.maximum(b / 0.25, (-dv - 25) / 45), 0, 1) * (medfilt(t, 41) < 0.2)
    charge = np.clip(slow(np.where(hard > 0.12, hard, 0.0), 14.0), 0, 1) ** 1.3 * np.clip((kmh - 85) / 60, 0, 1)
    # allowed or not: at the limit it switches on at full strength, and off again with the throttle (15 ms, no fade;
    # gear changes don't interrupt it, and it doesn't chatter when the speed hovers at the limit)
    fast = np.zeros(m)
    for j in range(1, m):
        fast[j] = 1.0 if kmh[j] > (187 if fast[j - 1] else 190) else 0.0
    switch = lambda y: np.convolve(y, np.ones(3) / 3, mode="same")
    power = medfilt(t, 41) > 0.55
    push = switch(fast * power) * (1 - charge)
    # accelerating below the limit it is silent (hence the hard on / off at 190); it only chops off the throttle
    low = switch((1 - fast) * np.where(power, 0.06, 1.0)) * np.clip((kmh - 45) / 25, 0, 1) * (1 - charge)
    # the jolt when it kicks in, and of each gear change, rings through the shafts: the pitch wobbles for a moment
    jolt = np.zeros(m)
    on_at = np.flatnonzero((push[1:] > 0.5) & (push[:-1] <= 0.5)) + 1
    cut_at = np.flatnonzero((t[1:] < 0.4) & (t[:-1] >= 0.4) & (push[1:] > 0.5)) + 1
    w = np.arange(60) / 200.0
    for j, g in [(j, 1.0) for j in on_at] + [(j, 1.4) for j in cut_at]:
        q = np.sin(2 * np.pi * 17 * w) * np.exp(-w / 0.055) * 0.022 * g
        jolt[j:j + 60] += q[:max(0, min(60, m - j))]
    # the wheel it is geared to is never quite steady, least of all when braking hard or at a low speed
    shake = slow(rng.standard_normal(m), 9.0)
    shake *= 0.0035 / (shake.std() + 1e-9) * (1 + 1.6 * charge)
    hz = h["hz"] * kmh * (1 + shake + jolt)
    ph = 2 * np.pi * np.cumsum(np.interp(at, np.arange(m), hz)) / SR
    # gears are rough: a fifth (braking) to two thirds of each tone holds still, the rest is smeared 60 to 300 Hz around it
    def fuzz(width):
        q = SR // 1200
        z = rng.standard_normal((2, n // q + 3))
        z = sosfiltfilt(butter(2, width, fs=1200, output="sos"), z, axis=1)
        z /= z.std() * math.sqrt(2)
        u = np.arange(n) / q
        return np.interp(u, np.arange(z.shape[1]), z[0]) + 1j * np.interp(u, np.arange(z.shape[1]), z[1])
    still = np.interp(at, np.arange(m), np.sqrt(0.68 - 0.48 * charge))
    out = np.zeros((n, 2))
    for o in sorted({*h["push"], *h["charge"]}):
        def lev(q, sd, f):                                 # strength with its own slow swell
            if o not in q:
                return 0.0
            y = slow(rng.standard_normal(m), f)
            return 10 ** (q[o] / 20.0) * np.clip(1 + sd * y / (y.std() + 1e-9), 0.15, 2.2)
        a = ref * (push * lev(h["push"], 0.35, 3.0) + charge * lev(h["charge"], 0.5, 6.0))
        a = np.interp(at, np.arange(m), a)
        a = a * math.sqrt(2) * k
        f = np.interp(at, np.arange(m), hz) * o
        a = a / (1 + (f / 6500.0) ** 4)                    # and the camera's mic hears little that high
        z = still + np.sqrt(1 - still ** 2) * (0.62 * fuzz(28) + 0.66 * fuzz(80) + 0.42 * fuzz(220))
        z = z * np.exp(1j * (o * ph + rng.uniform(0, 6.28)))
        out[:, 0] += a * z.real
        out[:, 1] += a * (z * np.exp(0.25j)).real
    w = load_wav(car["dir"], h["chop"][0]) if car.get("dir") else None
    if w is not None:
        y, sr = w
        y = sosfiltfilt(butter(2, 500, "high", fs=sr, output="sos"), y)
        y = y / np.sqrt(np.mean(y ** 2))
        pos = np.cumsum(np.interp(at, np.arange(m), hz / h["hz"]) / h["chop"][1]) * (sr / SR)
        a = np.interp(at, np.arange(m), ref * slow(low, 8.0).clip(0, 1)) * 10 ** (h["chop"][2] / 20.0) * k
        L = len(y)
        z = np.interp(np.mod(pos, L - 1), np.arange(L), y)
        out += (z * a)[:, None]
    print(f"  hybrid whine: game's chatter {'found' if w is not None else 'MISSING'}, {push.mean() * 100:.0f}% pushing, {charge.mean() * 100:.0f}% charging, {low.mean() * 100:.0f}% pulsing")
    return out


def band_eq(x, hz, db):
    """Linear-phase filter through the (hz, db) points."""
    from scipy.signal import firwin2, fftconvolve
    f = np.linspace(0, SR / 2, 2049)
    g = np.interp(np.log(np.maximum(f, 1.0)), np.log(hz), db)
    taps = firwin2(4097, f, 10 ** (g / 20.0), fs=SR)
    return np.stack([fftconvolve(x[:, c], taps, mode="same") for c in range(x.shape[1])], axis=1)


def _allpass_decor(seed, n=2048):
    """Flat-magnitude, random-phase FIR (~43 ms): decorrelates without
    colouring (random echo patterns gave +10 dB narrow peaks: tinny)."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-np.pi, np.pi, n // 2 + 1)
    phi[0] = phi[-1] = 0.0
    ir = np.fft.irfft(np.exp(1j * phi), n)
    return ir / np.sqrt((ir ** 2).sum())


def stereo_cabin(x):
    """Mono -> stereo like a stereo camera mic in a hard cockpit (target band
    L/R correlations from real 720S onboard: ~0.85 bass, ~0.45 mids, ~0.1
    highs). Each channel gets its own decorrelated reflections, made
    orthogonal to the dry band so nothing cancels or leans to one side (a
    +-copy mid/side version sounded tinny and leaned right)."""
    from scipy.signal import butter, sosfilt, fftconvolve
    bands = [(sosfilt(butter(4, 250, "low", fs=SR, output="sos"), x), 0.9),
             (sosfilt(butter(4, [250, 1000], "band", fs=SR, output="sos"), x), 0.5),
             (sosfilt(butter(4, 1000, "high", fs=SR, output="sos"), x), 0.15)]
    L = np.zeros(len(x))
    R = np.zeros(len(x))
    for k, (b, rho) in enumerate(bands):
        bb = float(np.dot(b, b)) + 1e-12
        outs = []
        for seed in (11 + k, 31 + k):
            d = fftconvolve(b, _allpass_decor(seed))[: len(x)]
            d = d - (np.dot(d, b) / bb) * b
            d *= math.sqrt(bb / (float(np.dot(d, d)) + 1e-12))
            outs.append(math.sqrt(rho) * b + math.sqrt(1 - rho) * d)
        L += outs[0]
        R += outs[1]
    return L.astype(np.float32), R.astype(np.float32)


# cockpit panel / cage / dash modes (Hz, Q, pan): they ring when an engine
# harmonic sweeps through them with the revs
CABIN_MODES = [(88, 14, 0.0), (141, 18, 0.05), (226, 22, -0.1), (312, 20, 0.15), (455, 26, -0.35),
               (680, 30, 0.5), (1040, 28, -0.7), (1580, 24, 0.3), (2350, 20, -0.4)]


def cabin_resonance(x, level=0.3):
    """Parallel high-Q band-passes on the engine: things resonating in the car."""
    from scipy.signal import lfilter
    L = np.zeros(len(x))
    R = np.zeros(len(x))
    for f0, q, pan in CABIN_MODES:
        w = 2 * math.pi * f0 / SR
        al = math.sin(w) / (2 * q)
        b = np.array([al, 0.0, -al]) / (1 + al)
        a = np.array([1 + al, -2 * math.cos(w), 1 - al]) / (1 + al)
        y = lfilter(b, a, x)
        L += y * math.sqrt(0.5 * (1 - pan))
        R += y * math.sqrt(0.5 * (1 + pan))
    k = level * (np.sqrt(np.mean(x ** 2)) + 1e-9) / (np.sqrt(np.mean((L + R) ** 2) / 2) + 1e-9)
    return (L * k).astype(np.float32), (R * k).astype(np.float32)


WHEEL_SPOTS = ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3))  # (right, forward) m


def kerb_contact(kerbs, pos, present, hdg):
    """Per frame 0..1: a tyre's contact patch is on a kerb surface."""
    nf = len(pos)
    out = np.zeros(nf)
    if kerbs is None:
        return out
    fwd = np.stack([np.sin(hdg), np.cos(hdg)], axis=1)       # (x, z) heading
    right = np.stack([fwd[:, 1], -fwd[:, 0]], axis=1)
    xz = pos[:, [0, 2]]
    for r, f in WHEEL_SPOTS:
        w = xz + right * r + fwd * f
        d, _ = kerbs.query(np.where(present[:, None], w, 1e6), distance_upper_bound=2.0)
        out = np.maximum(out, np.clip((0.5 - d) / 0.25, 0, 1))
    return np.convolve(out, np.ones(3) / 3, mode="same")


def telemetry_vert_g(shot, car, times):
    """The player's car vertical G (LMU telemetry, models/telemetry/<replay>.json)
    at `times` (session seconds), if this is that car; else None."""
    try:
        stem = os.path.splitext(shot.get("replay", ""))[0]
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "telemetry", stem + ".json")
        j = json.load(open(p))
        who = (j.get("driver") or "").split("#")[0].strip().lower()
        name = (car.get("name") or "").split("#")[0].strip().lower()
        if not who or not name or (who not in name and name not in who):
            return None
        t = np.array(j["t"], dtype=np.float64)
        g = np.array([np.nan if v is None else v for v in j.get("gvert") or []], dtype=np.float64)
        if len(g) != len(t) or not np.isfinite(g).any():
            return None
        ok = np.isfinite(g)
        return np.interp(times, t[ok], g[ok], left=np.nan, right=np.nan)
    except Exception:  # noqa: BLE001
        return None


def motion_strength():
    """Car-motion strength: LMU_MOTION_SHAKE, else shake.json 'motion', else 1."""
    if os.environ.get("LMU_MOTION_SHAKE"):
        return float(os.environ["LMU_MOTION_SHAKE"])
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "shake.json")
        return float(json.load(open(p)).get("motion", 1.0))
    except Exception:  # noqa: BLE001
        return 1.0


def find_impacts(pos, present, fps):
    """Crashes and contact: the car's speed or direction changes harder than tyres and brakes can
    (a GT3 manages ~2 g, a prototype ~3.5). Returns [(frame, g)]."""
    n = len(pos)
    w = max(1, int(round(0.1 * fps)))
    if n < 8 * w:
        return []
    p = np.where(present[:, None], pos, 0.0)[:, [0, 2]]
    q = np.stack([np.convolve(p[:, j], np.ones(3) / 3, "same") for j in (0, 1)], 1)
    v = (q[w:] - q[:-w]) * fps / w
    g = np.zeros(n)
    g[w:n - w] = np.linalg.norm(v[w:] - v[:-w], axis=1) * fps / w / 9.81
    fast = np.linalg.norm(v, axis=1) > 110                   # a jump in the replay, not a crash
    for i in np.flatnonzero(fast):
        g[max(0, i - w):i + 2 * w + 1] = 0
    for i in np.flatnonzero(~present):
        g[max(0, i - 2 * w):i + 2 * w + 1] = 0
    g[:2 * w] = g[-2 * w:] = 0
    out, i = [], 0
    while i < n:
        if g[i] > 4.0:
            e = min(n, i + int(0.7 * fps))
            m = i + int(g[i:e].argmax())
            out.append((m, float(g[m])))
            i = e
        else:
            i += 1
    return out


def impact_sound(impacts, fps, n, inside, seed=0):
    """What a crash sounds like: a crack that is over in a few ms, the body's boom, carbon and
    fibreglass crunching, then pieces landing. A 4 g nudge is a knock, 15 g+ a bang that overloads
    any microphone. Level 1 = as loud as the engine at full song."""
    from scipy.signal import butter, sosfilt, fftconvolve
    out = np.zeros(n)
    for f, g in impacts:
        rng = np.random.default_rng(int(f) * 7 + seed)
        k = float(np.clip((g - 2.5) / 12.0, 0.08, 1.3))                    # how bad
        m = int(SR * (0.5 + 1.6 * k))
        t = np.arange(m) / SR
        bp = lambda x, lo, hi: sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
        nz = lambda: rng.standard_normal(m)
        crack = bp(nz(), 500, 7000) * np.exp(-t / (0.02 + 0.03 * k)) * (1 - np.exp(-t / 0.006)) * 0.7
        f0 = rng.uniform(52, 70)                                           # the shell: drops in pitch as it gives way
        boom = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 0.9 * np.exp(-t / 0.03))) / SR) * np.exp(-t / (0.10 + 0.12 * k)) * (1 - np.exp(-t / 0.012)) * 3.2
        slap = bp(nz(), 110, 480) * np.exp(-t / (0.05 + 0.07 * k)) * (1 - np.exp(-t / 0.008)) * 3.2
        # crunch: hundreds of little breaks, dense at first
        ev = rng.random(m) < (900 * k * np.exp(-t / (0.10 + 0.22 * k)) + 60 * k * np.exp(-t / 0.5)) / SR
        ex = ev * rng.lognormal(0, 0.8, m)
        crunch = np.zeros(m)
        for lo, hi, dec, w_ in ((280, 900, 0.012, 1.0), (900, 2600, 0.006, 0.9), (2600, 7000, 0.003, 0.6)):
            L = int(SR * dec * 6)
            ir = bp(rng.standard_normal(L + 400), lo, hi)[400:] * np.exp(-np.arange(L) / (SR * dec))
            crunch += fftconvolve(ex, ir / (np.sqrt((ir ** 2).sum()) + 1e-9))[:m] * w_
        crunch *= 1.1 * np.sqrt(np.clip(k, 0.1, 1.2))
        y = crack + boom + slap + crunch
        y = np.tanh(y * (0.7 + 1.1 * k)) * (0.5 + 3.4 * k)                    # the mic and the air both run out of room
        if inside:
            y = y * 1.15
        a = int(f / fps * SR)
        out[a:a + m] += y[:max(0, n - a)]
    return out


BANGS = []         # (sample, strength 0..1.3, bottoming) of the car the cockpit mic rides in
# how far a hard kerb hit sticks out of the rest, per band (Hz lo, hi, dB): ten kerb hits in real GT3
# onboards. Nearly all of it is a deep thud that swells over ~80 ms and rolls away over 200 ms; a fast
# attack or anything much above 1 kHz turns it into a gunshot.
BANG_BANDS = ((36, 110, 13.5), (110, 300, 1.8), (300, 800, 2.6), (800, 2000, 0.8), (2000, 6000, 0.8))


def bangs(mix, hits):
    """The thud through the floor when the car lands on a kerb or bottoms out, added to the finished
    cockpit sound so each band rises as much as in a real onboard, whatever the car."""
    from scipy.signal import butter, sosfiltfilt
    n = len(mix)
    add = np.zeros((n, 2))
    lv = []
    for lo, hi, _ in BANG_BANDS:
        y = sosfiltfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), mix.mean(1))
        lv.append(np.sqrt(np.convolve(y ** 2, np.ones(SR) / SR, "same")))
    rise = int(0.085 * SR)
    m = rise + int(0.75 * SR)
    t = (np.arange(m) - rise) / SR
    for at, k, bottom in hits:
        s0 = at - rise
        if s0 < 0 or s0 + m >= n:
            continue
        rng = np.random.default_rng(at)
        up = np.where(t < 0, 0.5 - 0.5 * np.cos(np.pi * np.clip(1 + t / 0.085, 0, 1)), 1.0)
        env = up * np.where(t > 0, 0.62 * np.exp(-np.maximum(t, 0) / 0.055) + 0.38 * np.exp(-np.maximum(t, 0) / 0.24), 1.0)
        env = env * np.clip((t[-1] - t) / 0.1, 0, 1)
        for (lo, hi, db), l in zip(BANG_BANDS, lv):
            if bottom and 110 <= lo < 800:
                db += 2.0                                           # the floor itself: a little more body
            a = l[at] * math.sqrt(max(0.0, 10 ** (db * min(k, 1.3) / 10) - 1))
            sos = butter(2, [lo, hi], "band", fs=SR, output="sos")
            mid = rng.standard_normal(m)
            for c in (0, 1):
                w = sosfiltfilt(sos, 0.92 * mid + 0.4 * rng.standard_normal(m))
                add[s0:s0 + m, c] += w / (np.sqrt((w ** 2).mean()) + 1e-12) * env * a
    return mix + add


def camera_cuts(cam):
    """Frames where the camera jumps to another place (a cut, not a fast move)."""
    d = np.linalg.norm(np.diff(cam, axis=0), axis=1)
    out = []
    for i in np.flatnonzero(d > 6.0):
        near = [d[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(d) and d[j] <= 6.0]
        if not near or d[i] > 2.5 * max(near):
            out.append(int(i) + 1)
    return out


def cut_interp(ts, tf, v, cuts):
    """np.interp, but at a camera cut the value steps instead of sliding over one frame. Sliding made the
    microphone "fly" to the next spot in 33 ms: a shriek from the Doppler shift at every cut."""
    if not cuts:
        return np.interp(ts, tf, v)
    out = np.empty(len(ts))
    ed = [0] + list(cuts) + [len(tf)]
    for a, b in zip(ed, ed[1:]):
        i0 = 0 if a == 0 else int(np.searchsorted(ts, tf[a]))
        i1 = len(ts) if b == len(tf) else int(np.searchsorted(ts, tf[b]))
        if b - a < 2:
            out[i0:i1] = v[a]
            continue
        x = np.interp(ts[i0:i1], tf[a:b], v[a:b])
        if b < len(tf):                                     # carry on at the same rate up to the cut
            late = ts[i0:i1] > tf[b - 1]
            x[late] = v[b - 1] + (v[b - 1] - v[b - 2]) / (tf[b - 1] - tf[b - 2]) * (ts[i0:i1][late] - tf[b - 1])
        out[i0:i1] = x
    return out


HITS = []          # (sample, strength) of the last chassis_hits call, for chassis_rattle


def chassis_hits(pos, present, fps, n, level, seed=11, gvert=None):
    """Thumps through the chassis on the car's real body hits: sudden
    vertical acceleration (kerb strikes, bumps, landings) from the replay,
    as low, decaying knocks sized by how hard the hit was."""
    k = motion_strength()
    out = np.zeros(n, dtype=np.float32)
    if k <= 0 or len(pos) < 5:
        return out
    dt = 1.0 / fps
    y = np.where(present, pos[:, 1], np.nan)
    acc = np.zeros(len(y))
    acc[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / dt ** 2
    acc = np.nan_to_num(acc)
    acc[np.abs(acc) > 400] = 0.0
    w = max(3, int(0.3 * fps))
    hp = acc - np.convolve(acc, np.ones(w) / w, mode="same")
    if gvert is not None and np.isfinite(gvert).sum() > 10:
        # the player's car: LMU's own vertical G (sharper than replay heights)
        gv = np.nan_to_num(gvert - np.nanmedian(gvert))
        hp = (gv - np.convolve(gv, np.ones(w) / w, mode="same")) * 9.81 * 1.6
    rng = np.random.default_rng(seed)
    m = int(0.12 * SR)
    tt = np.arange(m) / SR
    mag = np.abs(hp)
    if gvert is None and (mag > 0.05).any():
        # other cars' heights are stored ~1 cm coarse, which reads as constant
        # small hits: a real one has to stand out of that
        mag = np.maximum(mag - max(0.0, 4.5 * float(np.median(mag[mag > 0.05])) - 4.0), 0.0)
    peaks = [i for i in np.flatnonzero(mag > 4.0)
             if mag[i] >= mag[max(0, i - 1)] and mag[i] >= mag[min(len(mag) - 1, i + 1)]]
    print(f"  chassis hits: {len(peaks)} (x{k:.2f})")
    HITS.clear()
    BANGS.clear()
    for i in sorted(np.flatnonzero(mag > 4.2), key=lambda i: -mag[i]):
        if all(abs(i * dt * SR - b[0]) > 0.13 * SR for b in BANGS):
            BANGS.append((int(i * dt * SR), float(np.clip((mag[i] - 3.0) / 6.0, 0.2, 1.3)), bool(hp[i] > 6.0)))
    for i in peaks:
        a = min(3.0, (mag[i] - 4.0) / 12.0)
        if a > 0.02 and int(i * dt * SR) < n:
            HITS.append((int(i * dt * SR), a))
        if a <= 0.02:
            continue
        f = 45.0 + 30.0 * rng.random()
        knock = np.exp(-tt / 0.035) * np.sin(2 * np.pi * f * tt) + 0.3 * np.exp(-tt / 0.012) * rng.standard_normal(m)
        p0 = int(i * dt * SR)
        seg = knock[: max(0, n - p0)] * a
        out[p0:p0 + len(seg)] += seg.astype(np.float32)
    return out * (level * 6.0 * k)


def kerb_rumble(speed, kerb, level, n, seed=3):
    """Tyres running over a kerb's ridges: a buzz at speed / ridge spacing
    (~0.9 m: ~50 Hz at 45 m/s), square-ish with a little pitch wander, plus
    gritty band noise; follows how much tyre is on the kerb. Many cars' sound
    banks have no kerb samples at all, so this is what they sound like on one."""
    if not np.any(kerb > 0.02):
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    f = np.clip(speed / 0.9, 12.0, 140.0) * (1.0 + 0.02 * np.sin(np.cumsum(np.full(n, 2 * np.pi * 0.7 / SR))))
    ph = np.cumsum(2 * np.pi * f / SR)
    buzz = np.tanh(2.5 * np.sin(ph)) * 0.7 + 0.25 * np.sin(2 * ph + 0.4) + 0.12 * np.sin(3 * ph + 1.1)
    from scipy.signal import butter, sosfilt
    grit = sosfilt(butter(2, [90, 900], "bandpass", fs=SR, output="sos"), rng.standard_normal(n)) * 0.35
    env = np.convolve(np.clip(kerb, 0, 1.5), np.ones(int(SR * 0.02)) / int(SR * 0.02), mode="same")
    loud = np.clip(speed / 40.0, 0.2, 1.4)
    return ((buzz + grit) * env * loud * level).astype(np.float32)


def susp_velocity(speed, kerb):
    """Average suspension speed (m/s), guessed: a smooth road hardly moves it, a kerb a lot."""
    return 0.055 * np.clip(speed / 60.0, 0, 1.3) + np.clip(kerb, 0, 1.2) * 0.45 * np.clip(speed / 40.0, 0.3, 1.3)


def chassis_rattle(speed, kerb, hits, level, n, seed=7):
    """The car's loose parts knocking: floor and tub, doors, dash and ducts, small clips. Each part
    has its own ring, place and weight, is set off by what the suspension does (kerbs, real hits;
    next to nothing on a smooth road) and bounces a few times. Never the same twice, unlike a loop.
    `hits` = strength 0..3 of body hits per output sample (sparse)."""
    from scipy.signal import fftconvolve, lfilter
    rng = np.random.default_rng(seed + 100)
    x = np.clip((susp_velocity(speed, kerb) - 0.05) / 0.5, 0, 1.2)
    L, R = np.zeros(n), np.zeros(n)
    #        parts, Hz, decay s, knocks/s at full, weight, bounces
    kinds = ((4, (48, 105), 0.055, 12, 5.0, 0),)
    loose = float(os.environ.get("LMU_LOOSE_PARTS", "0"))         # doors, dash, clips: not heard in real onboards
    if loose > 0:
        kinds += ((4, (170, 420), 0.028, 16, 0.3 * loose, 2), (4, (450, 1150), 0.013, 18, 0.3 * loose, 3),
                  (4, (1600, 3800), 0.0045, 14, 0.5 * loose, 3))
    for cnt, (lo, hi), dec, per_s, w, bounce in kinds:
        for _ in range(cnt):
            m = int(SR * dec * 7)
            t = np.arange(m) / SR
            f0 = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            ir = np.zeros(m)
            for k, g in ((1.0, 1.0), (rng.uniform(1.5, 1.9), 0.55), (rng.uniform(2.3, 3.1), 0.3)):
                ir += g * np.sin(2 * math.pi * min(f0 * k, 9000) * t + rng.uniform(0, 6)) * np.exp(-t * k ** 0.7 / dec)
            ir *= 1 - np.exp(-t / 0.0004)                    # soft contact, not a click
            ir /= np.sqrt((ir ** 2).sum()) + 1e-12
            at = np.flatnonzero(rng.random(n) < per_s * x / SR)
            am = x[at] * rng.lognormal(-0.2, 0.55, len(at))
            h = np.flatnonzero(hits > 0)                     # a hit sets most parts off, a little apart
            h = h[rng.random(len(h)) < 0.7]
            at = np.r_[at, np.minimum(h + rng.integers(0, int(0.012 * SR), len(h)), n - 1)]
            am = np.r_[am, hits[h] * rng.uniform(0.5, 1.2, len(h))]
            ex = np.zeros(n)
            gap = rng.uniform(0.010, 0.022)
            for b in range(bounce + 1):                      # drops back and bounces, quicker and softer
                q = at + int(SR * gap * (1 - 0.65 ** b) / 0.35 * 1.0)
                ok = q < n
                np.add.at(ex, q[ok], am[ok] * 0.55 ** b * (1 if b % 2 == 0 else -1))
            y = fftconvolve(ex, ir)[:n] * w * math.sqrt(SR / per_s) * 0.02
            pan = float(np.clip(rng.normal(0, 0.45), -0.9, 0.9)) * (0.3 if hi < 200 else 1.0)
            L += y * math.sqrt(0.5 * (1 - pan))
            R += y * math.sqrt(0.5 * (1 + pan))
    k = level * float(os.environ.get("LMU_RATTLE", "1.0")) * 32.0
    return (L * k).astype(np.float32), (R * k).astype(np.float32)


def cabin_rattles(speed, kerb, level, n, seed=7):
    """Little things moving in the cockpit: short ticks / rattles / creaks at
    random spots in the stereo field, busier with speed and on kerbs, plus a
    low thump on kerb hits."""
    rng = np.random.default_rng(seed)
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)
    rate = (0.2 + 0.8 * np.clip(speed / 60.0, 0, 1.5) + 8.0 * kerb) / SR
    hits = np.where(rng.random(n) < rate)[0]
    for k in hits:
        dur = rng.uniform(0.003, 0.025)
        m = int(SR * dur)
        if k + m >= n:
            continue
        t = np.arange(m) / SR
        f0 = rng.uniform(1200, 5000)
        burst = band(noise(m), f0 * 0.7, min(f0 * 1.4, SR / 2 - 100)) * np.exp(-t / (dur * 0.35))
        if rng.random() < 0.25:  # a rattle: a few quick repeats
            rep_ = int(SR * rng.uniform(0.008, 0.02))
            burst = np.concatenate([burst, np.zeros(rep_ * 3)])
            for r in range(1, 4):
                burst[r * rep_: r * rep_ + m] += burst[:m] * (0.6 ** r)
        amp = level * rng.lognormal(0, 0.6)
        pan = np.clip(rng.normal(0, 0.55), -1, 1)
        e = min(n, k + len(burst))
        L[k:e] += (burst[: e - k] * amp * math.sqrt(0.5 * (1 - pan))).astype(np.float32)
        R[k:e] += (burst[: e - k] * amp * math.sqrt(0.5 * (1 + pan))).astype(np.float32)
    # kerb thumps (chassis)
    on = np.where(np.diff((kerb > 0.5).astype(int)) == 1)[0]
    for k in on:
        m = int(SR * 0.08)
        if k + m >= n:
            continue
        t = np.arange(m) / SR
        th = np.sin(2 * np.pi * rng.uniform(55, 90) * t) * np.exp(-t / 0.03) * level * 14
        L[k:k + m] += th.astype(np.float32)
        R[k:k + m] += th.astype(np.float32)
    return L, R


def onboard_mic(mix, speed, cockpit=False, car=None, rpm=None, thr=None, brake=None):
    """Colour the stereo mix like an onboard camera microphone. `speed` (m/s
    per output sample) drives the body / road rumble."""
    from scipy.signal import lfilter
    out = mix.astype(np.float64)
    ref = float(np.sqrt(np.mean(out ** 2))) or 0.05
    # body / road rumble: low noise that grows with speed
    rng = np.random.default_rng(5)
    rum = rng.standard_normal(len(out))
    b, a = _biquad("low", 160.0, q=0.8)
    rum = lfilter(b, a, lfilter(b, a, rum))
    rum *= ref * (0.06 if cockpit else 0.18) / (np.sqrt(np.mean(rum ** 2)) + 1e-9) * np.clip(speed / 70.0, 0.1, 1.3)
    out = out + rum[:, None]
    for kind, f0, g, q in (MIC_EQ_COCKPIT if cockpit else MIC_EQ):
        b, a = _biquad(kind, f0, g, q)
        out = lfilter(b, a, out, axis=0)
    if cockpit and car and car.get("notes") and rpm is not None:
        out = out + engine_notes(rpm, thr, car["notes"], len(out)) * float(np.sqrt(np.mean(out ** 2)))
    if cockpit and car:                                   # this car's own onboard, not the 720S
        out = band_eq(out, car["hz"], car["db"])
        hy = hybrid_whine(out, speed, brake, thr, car) if brake is not None and thr is not None else None
        if hy is not None:
            out = out + hy
    if cockpit and BANGS and os.environ.get("LMU_BANGS", "1") != "0":
        g = float(os.environ.get("LMU_BANGS", "1"))
        out = bangs(out, [(a, k * g, b) for a, k, b in BANGS])
        print(f"  {len(BANGS)} hard hits through the floor (kerbs, bottoming out)")
    # camera AGC-style compression (RMS envelope, ~3:1 above threshold) + soft clip
    env = np.sqrt(np.convolve((out ** 2).mean(1), np.ones(int(SR * 0.3)) / int(SR * 0.3), mode="same")) + 1e-9
    thr = np.percentile(env, 40)
    gain = np.where(env > thr, (env / thr) ** (1 / 2.0 - 1), 1.0)
    out = out * gain[:, None]
    out = out / (np.abs(out).max() + 1e-9) * 1.15
    out = np.tanh(out) / np.tanh(1.15)
    return out.astype(np.float32)


def ridden_cars(shot):
    """Per frame: the id of the car the camera rides in, or None."""
    cam = np.array([c[:3] for c in shot["camera"]], float)
    who = np.full(len(cam), None, dtype=object)
    for c in shot["cars"]:
        p = np.array([f[:3] if f is not None else [1e9] * 3 for f in c["frames"][:len(cam)]], float)
        near = np.linalg.norm(p - cam[:len(p)], axis=1) < 3.0
        who[:len(p)][near] = c.get("id")
    return who


def phone_level(x, sr):
    """A trackside camera's automatic level (int16 scale, one stretch between cuts): slowly turns quiet parts up,
    ducks quickly when a car passes. Next to an onboard the bare trackside sound is 20 dB too quiet to hear.
    It has already heard cars before the clip starts, so it doesn't lift the first one while that is still far off:
    on real phone / watch recordings (Road America) a car grows by 15-22 dB over its last 2.5 s."""
    h = sr // 50
    m = len(x) // h
    if m < 5:
        return x
    e = np.sqrt(((x[:m * h] / 32768.0) ** 2).reshape(m, -1).mean(1) + 1e-12)
    ref = max(float(np.percentile(e, 97)), 1e-4)
    g, lev = np.empty(m), ref
    for i in range(m):
        lev += (e[i] - lev) * (0.25 if e[i] > lev else 0.0015)
        g[i] = min(2.5, (ref / max(lev, 1e-5)) ** 0.35)
    g *= min(10.0, 0.16 / ref)                       # the same lift for the whole stretch
    y = x / 32768.0 * np.interp(np.arange(len(x)), np.arange(m) * h + h / 2, g).astype(np.float32)[:, None]
    y = np.where(np.abs(y) > 0.7, np.sign(y) * (0.7 + 0.25 * np.tanh((np.abs(y) - 0.7) / 0.25)), y)
    return (y * 32768.0).astype(np.float32)


def split_sound(shot, shot_path, out_path):
    """A video that is onboard in one part and trackside in another needs both sounds, each in its
    own part. (One pass can only be the cockpit or the outside: the whole video got whichever was
    longer.) Runs one pass per microphone and joins them at the cuts. False = nothing to split."""
    import subprocess
    import tempfile
    who = ridden_cars(shot)
    ids = [i for i in {w for w in who} if i is None or (who == i).sum() > 5]
    if len(ids) < 2:
        return False
    fps, n = shot["fps"], len(who)
    print("  sound in parts: " + ", ".join(f"{'trackside' if i is None else 'car ' + str(i)} {(who == i).sum() / fps:.1f} s" for i in ids), flush=True)
    del shot
    out, sr = None, SR
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out_path))) as tmp:
        for i in ids:
            f = os.path.join(tmp, "p.wav")
            env = dict(os.environ, LMU_ONE_PASS="1", LMU_ONBOARD="off" if i is None else "on")
            if i is not None:
                env["LMU_ONBOARD_CAR"] = str(i)
            subprocess.run([sys.executable, os.path.abspath(__file__), shot_path, f], env=env, check=True)
            w = wave.open(f)
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(np.float32)
            w.close()
            if out is None:
                out = np.zeros_like(x)
            on = (who == i)[np.minimum((np.arange(len(x)) * fps / sr).astype(int), n - 1)].astype(np.float32)
            if i is None:
                x = x.copy()
                e = np.flatnonzero(np.diff(np.concatenate([[0], on > 0, [0]]).astype(int)))
                for lo, hi in zip(e[::2], e[1::2]):
                    lo, hi = max(0, lo - sr // 50), min(len(x), hi + sr // 50)
                    x[lo:hi] = phone_level(x[lo:hi], sr)
            k = int(0.012 * sr)
            on = np.convolve(on, np.ones(k) / k, mode="same")          # 12 ms from one to the other
            m = min(len(x), len(out))
            out[:m] += x[:m] * on[:m, None]
    w = wave.open(out_path, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes(np.clip(out, -32767, 32767).astype("<i2").tobytes())
    w.close()
    print(f"engine audio: {len(ids)} parts joined -> {out_path}")
    return True


def shared_out(cars, n):
    """The cars shared out over the processor's cores: (the ones this process does, the file its share goes to or None,
    [(process, file)] of the others). A car's sound is worked out on its own and only added to the mix at the end."""
    want = int(os.environ.get("LMU_AUDIO_WORKERS") or min(8, (os.cpu_count() or 2) // 2))
    try:
        free = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) * 1024
        want = min(want, int(free * 0.4 / (n * 8 * 70 + 1)))         # ~70 numbers a sound sample while a car is being made
    except (OSError, TypeError):
        pass
    want = min(want, len(cars))
    if want < 2 or not hasattr(os, "fork"):
        return cars, None, []
    import tempfile
    sys.stdout.flush()
    kids = []
    for k in range(1, want):
        fd, f = tempfile.mkstemp(suffix=".cars")
        os.close(fd)
        pid = os.fork()
        if not pid:
            return cars[k::want], f, []
        kids.append((pid, f))
    return cars[::want], None, kids


def main():
    shot_path, out_path = sys.argv[1], sys.argv[2]
    shot = json.load(open(shot_path))
    if os.environ.get("LMU_ONBOARD", "synced").lower() == "synced" and os.environ.get("LMU_ONE_PASS") != "1" \
            and os.environ.get("LMU_MIC") != "off" and split_sound(shot, shot_path, out_path):
        return
    # LMU_AUDIO_FOCUS=shot: the trackside mic follows the shot's own focus car
    if os.environ.get("LMU_AUDIO_FOCUS") == "shot":
        if shot.get("focus_car") is not None:
            os.environ["LMU_AUDIO_FOCUS"] = str(shot["focus_car"])
        else:
            os.environ.pop("LMU_AUDIO_FOCUS")
    kerbs = kerb_points(shot)
    # onboard audio: synced (cockpit sound when the camera rides in a car), off
    # (always the trackside sound), on (the focus car's cockpit sound throughout)
    onb = os.environ.get("LMU_ONBOARD", "synced").lower()
    if onb == "off":
        os.environ["LMU_MIC"] = "off"
    _oc = os.environ.get("LMU_ONBOARD_CAR") or (str(shot["focus_car"]) if shot.get("focus_car") is not None else None) \
        or os.environ.get("LMU_FOCUS_CAR")
    onb_car = _oc if onb == "on" and _oc else None
    if onb == "on" and not onb_car:
        print("  onboard sound 'on' but the shot has no focus car: trackside sound")
    # traced sound paths (tools/acoustic_paths.py): occlusion, echoes, reverb
    acou = None
    _ap = os.environ.get("LMU_ACOUSTICS") or os.path.join(os.path.dirname(os.path.abspath(shot_path)), "acoustics.npz")
    if os.environ.get("LMU_ACOUSTICS") != "off" and os.path.exists(_ap):
        acou = np.load(_ap)
        acou_ids = {str(x): i for i, x in enumerate(acou["ids"])}
        print(f"  sound paths: {os.path.basename(_ap)} (enclosure {float(acou['enclosure']):.2f}, "
              f"{acou['patch_pos'].shape[0]} echo patches)")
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
    DIFF = np.zeros(n, dtype=np.float32)          # hidden cars' diffuse sound
    snd_cache = {}
    used = 0
    onboard_speed = None
    cockpit_bank = False
    # does the camera ride in one of the cars (cockpit sound)?
    in_cabin = bool(onb_car) or (os.environ.get("LMU_MIC") != "off" and any(
        np.mean([f is not None and math.dist(f[:3], c_[:3]) < 3.0 for f, c_ in list(zip(c["frames"], shot["camera"]))[::15]]) > 0.5
        for c in shot["cars"]))
    my_mic = my_rpm = None
    cuts = camera_cuts(cam)
    if cuts:
        print(f"  camera cuts at {', '.join(f'{tf[c]:.1f}' for c in cuts)} s")
    my_cars, hand_in, kids = shared_out(shot["cars"], n)
    for car in my_cars:
        if os.environ.get("LMU_SOLO_CAR") and str(car.get("id")) != os.environ["LMU_SOLO_CAR"]:
            continue                                   # debugging: one car only
        car_dir = find_car_dir(car)
        if not car_dir:
            continue
        if car_dir not in snd_cache:
            js = sorted(glob.glob(os.path.join(car_dir, "Extracted", "**", "*-snd.json"), recursive=True))
            loops = inside = None
            if js:
                try:
                    bank = load_json_loose(js[-1])
                    loops = outside_engine(bank)
                    inside = inside_engine(bank)
                except Exception as e:  # noqa: BLE001
                    print(f"  {js[-1]}: {e}")
            snd_cache[car_dir] = (loops, inside)
        loops, inside_bank = snd_cache[car_dir]
        loops, shifts = loops if loops else ([], {})
        # the game mixes tyre skid well under the engine; on TV the squeal of a
        # slide carries (LMU_SKID_GAIN, default 3x)
        _sg = float(os.environ.get("LMU_SKID_GAIN", "3.0"))
        # the "aeroflute" (aero whistle) loops are a near-pure 3-4 kHz tone: at the
        # game's level, Doppler-swept past a trackside camera, they chirped like
        # birdsong (Huracan +30 dB). LMU_AERO_WHISTLE scales them (default 0.15)
        _aw = float(os.environ.get("LMU_AERO_WHISTLE", "0.15"))
        loops = [(sm, list(v) + [{"key": "velocity", "value": [[0, _aw, 0], [1e9, _aw, 0]]}], p_, ls)
                 if "flute" in sm.lower() else (sm, v, p_, ls) for sm, v, p_, ls in loops]
        loops = [(sm, list(v) + [{"key": "slipSpeedAvg", "value": [[0, _sg, 0], [1e9, _sg, 0]]}], p_, ls)
                 if ("skid" in sm.lower() or "scrub" in sm.lower()) else (sm, v, p_, ls)
                 for sm, v, p_, ls in loops]
        # the game's separate front / rear (exhaust) engine recordings, each heard from its side ("aspect"
        # below). LMU_FRONT_SAMPLES=0: as before Dec 23, the exhaust ones only, dulled by the car's body in front
        two_sides = os.environ.get("LMU_FRONT_SAMPLES") != "0"
        if not two_sides:
            loops = [(sm, [g for g in (v or []) if not (isinstance(g, dict) and g.get("key") == "aspect")], p_, ls) for sm, v, p_, ls in loops]
        if acou is not None and not two_sides:
            def _eng(v):
                return any(isinstance(g, dict) and g.get("key") == "engineRPM" for g in (v or []))
            rear_eng = [l for l in loops if _eng(l[1]) and "front" not in l[0].lower()]
            if len(rear_eng) >= 3:
                loops = [l for l in loops if not (_eng(l[1]) and "front" in l[0].lower())]
        # the camera rides in this car: the cockpit recording, not the outside one
        frames = car["frames"]
        _pres = [f is not None for f in frames]
        _pos = np.array([f[0:3] if f is not None else [1e6, 1e6, 1e6] for f in frames], dtype=np.float64)
        _rides = np.array(_pres).any() and (np.linalg.norm(_pos - cam, axis=1)[np.array(_pres)] < 3.0).mean() > 0.5
        _forced = onb_car is not None and str(car.get("id")) == onb_car
        if _forced:
            _rides = True
        if _rides and inside_bank and os.environ.get("LMU_MIC") != "off":
            loops, shifts = inside_bank
            if os.environ.get("LMU_GAME_RATTLE") != "1":     # one looped recording every LMU player knows; ours: chassis_rattle
                # (its kerb rumble loops too: they flutter twice as much as a real 720S at 150-600 Hz)
                loops = [l for l in loops if not re.search(r"chassis_noise|rumble|rmbl", l[0].lower())]
            cockpit_bank = True
            my_mic = car_mic(car.get("vehicle"))
            if my_mic:
                my_mic["dir"] = car_dir
            whine = float(os.environ.get("LMU_CAR_WHINE") or (my_mic or {}).get("whine", 1.0))
            if whine != 1.0:                                  # gearbox whine of this car, against its real onboard
                loops = [(sm, list(v) + [{"key": "velocity", "value": [[0, whine, 0], [1e9, whine, 0]]}], p_, ls)
                         if "tranny" in sm.lower() or "trans" in sm.lower() else (sm, v, p_, ls) for sm, v, p_, ls in loops]
            print(f"  car {car.get('id', '?')}: cockpit sound bank ({len(loops)} loops)")
        if not loops:
            continue
        eng = car.get("engine") or [[0, 0, 0]] * nf
        present = np.array([f is not None for f in frames])
        if not present.any():
            continue
        pos = np.array([f[0:3] if f is not None else [1e6, 1e6, 1e6] for f in frames], dtype=np.float64)
        dist = np.linalg.norm(pos - cam, axis=1)
        if dist[present].min() > 400 and not _forced:
            continue
        if _forced:
            dist = np.full_like(dist, 1.0)       # heard from inside it, wherever the camera is
        rpm_f = np.array([e[0] for e in eng], dtype=np.float64)
        thr_f = np.array([e[1] for e in eng], dtype=np.float64)
        spd_f = np.array([e[2] for e in eng], dtype=np.float64)
        from scipy.signal import medfilt
        spd_f = np.convolve(medfilt(spd_f, 9), np.ones(5) / 5, mode="same")
        if (rpm_f > 500).mean() < 0.5:
            rpm_f = estimate_rpm(spd_f)
            acc = np.gradient(spd_f) * fps
            thr_f = np.clip((acc + 1.0) / 4.0, 0, 1)
        # Doppler: emitted time = receive time - distance / c
        d_s = cut_interp(ts, tf, dist, cuts)
        t_way = np.clip(ts - d_s / SPEED_OF_SOUND, 0, tf[-1])
        t_emit = ts                                # the car's own time (this was the delayed one: far cars came twice as late)
        rpm = np.interp(t_emit, tf, rpm_f)
        # the replay's throttle is coarse (steps of ~1/3) and flickers frame to
        # frame: drive the sound from a filtered throttle like the game's
        # 'filteredThrottle' (no 1-2 frame blips, ~150 ms in / ~100 ms out)
        thr_s = medfilt(thr_f, 5)
        a_up = 1.0 - math.exp(-1.0 / (fps * float(os.environ.get("LMU_THR_ATTACK", "0.22"))))
        a_dn = 1.0 - math.exp(-1.0 / (fps * float(os.environ.get("LMU_THR_RELEASE", "0.10"))))
        acc_t = float(thr_s[0])
        for i in range(len(thr_s)):
            acc_t += (thr_s[i] - acc_t) * (a_up if thr_s[i] > acc_t else a_dn)
            thr_s[i] = acc_t
        thr = np.interp(t_emit, tf, thr_s)
        # lateral acceleration from the path (speed x yaw rate)
        pv = np.where(present[:, None], pos, np.nan)
        vel = np.gradient(pv, axis=0) * fps
        hdg = np.unwrap(np.nan_to_num(np.arctan2(vel[:, 0], vel[:, 2])))
        lat_f = np.nan_to_num(spd_f * np.gradient(hdg) * fps)
        lat_f = np.convolve(lat_f, np.ones(5) / 5, mode="same")
        spd = np.interp(t_emit, tf, spd_f)
        lat = np.interp(t_emit, tf, lat_f)
        brk_f = np.array(car.get("brake") or [0.0] * nf, dtype=np.float64)
        brk = np.interp(t_emit, tf, brk_f)
        # on a kerb: one of the four tyres' contact patches on a kerb surface
        # (the car's centre over a kerb with the wheels either side of it,
        # e.g. straddling one on a straight, isn't)
        kerb_ff = kerb_contact(kerbs, pos, present, hdg)
        # strength and how much speed matters (0 = the same at any speed,
        # 1 = linear, 2 = with the square), relative to ~160 km/h
        kk = float(shot.get("kerb_sound", 1.0))
        kx = float(shot.get("kerb_speed_exp", 0.0))
        kerb_ff = np.clip(kerb_ff * kk * np.clip(spd_f / 45.0, 0.05, 2) ** kx, 0, 1.5)
        if kerb_ff.any():
            print(f"  car {car.get('id', '?')}: tyres on kerbs {100 * (kerb_ff > 0.5).mean():.0f}% of the time")
        kerb_f_emit = np.interp(t_emit, tf, kerb_ff)
        # sharp sequential shifts: the replay's 30 Hz rpm smears an upshift
        # into a slow slide (sounded like an automatic). Rebuild each one as
        # a step with an ignition cut; downshifts get a throttle blip.
        cut = np.ones(n, dtype=np.float32)
        ups, downs = shift_events(rpm_f, thr_f, spd_f, brk_f, fps)
        down_at = []
        for i in ups:
            te = tf[i]
            pre = float(rpm_f[max(0, i - 2):i + 1].max())
            post = float(rpm_f[min(nf - 1, i + 2)])
            w0, w1 = te - 2.0 / fps, te + 2.0 / fps
            m = (t_emit >= w0) & (t_emit < w1)
            if not m.any():
                continue
            tt = t_emit[m]
            r0 = float(np.interp(w0, tf, rpm_f))
            before = r0 + (pre - r0) * np.clip((tt - w0) / max(te - w0, 1e-3), 0, 1)
            after = post + (pre - post) * np.exp(-np.clip(tt - te, 0, None) / 0.022)
            rpm[m] = np.where(tt < te, before, after)
            # the replay's own throttle drop at the shift (one 30 Hz frame,
            # stretched to ~66 ms) made the gap too long: hold the throttle,
            # then a short real-GT3-like ~25 ms cut
            thr[m] = float(thr_f[max(0, i - 4):i + 4].max())
            # a soft dip, not a mute: raised-cosine ~35 ms, about half volume
            u = np.clip((tt - (te - 0.012)) / 0.035, 0, 1)
            g = 0.5 - 0.5 * np.cos(2 * np.pi * u)
            cut[m] = 1.0 - 0.5 * g
            thr[m] = thr[m] * (1.0 - 0.6 * g)
        for i in downs:
            te = tf[i]
            m = (t_emit >= te) & (t_emit < te + 0.35)
            tt = t_emit[m] - te
            rpm[m] = rpm[m] * (1.0 + 0.16 * np.exp(-tt / 0.12) * np.clip(tt / 0.02, 0, 1))
            thr[m] = np.maximum(thr[m], 0.75 * np.exp(-tt / 0.06))
            hit = np.where(m)[0]
            if len(hit):
                down_at.append(int(hit[0]))
        # traction control at work: the replay says when. The engine drops cylinders for a few hundredths of a second at a
        # time: the stutter out of slow corners. LMU_TC scales it (0 = off).
        tc = np.zeros(n)
        k_tc = float(os.environ.get("LMU_TC", "1"))
        for s0, ln, kind in car.get("aids") or []:
            if int(kind) == 2 and k_tc > 0:
                tc[(t_emit >= tf[0] + s0) & (t_emit < tf[0] + s0 + max(ln, 0.03))] = 1.0
        if tc.any():
            tc = np.convolve(tc, np.ones(160) / 160, mode="same")                  # ~3 ms edges
            miss = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.cumsum(np.maximum(rpm, 1500) / 60 * 0.5) / SR))   # every other turn
            cut *= (1.0 - np.clip(0.55 * k_tc, 0, 1) * tc * (0.45 + 0.55 * miss)).astype(np.float32)
            print(f"  car {car.get('id', '?')}: traction control cutting {100 * (tc > 0.5).mean():.1f}% of the time")
        if ups or downs:
            print(f"  car {car.get('id', '?')}: {len(ups)} upshifts, {len(downs)} downshifts sharpened")
        # sideways speed of the car body (nose from its rotation; Bevy nose = q * +Z):
        # a spin rotates the car while its path stays fairly straight, so the
        # path-curvature estimate below misses it
        rot = np.array([f[3:7] if f is not None else [0, 0, 0, 1] for f in frames], dtype=np.float64)
        x, y, z, w = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]
        nose = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
        nose[:, 1] = 0
        nose /= np.maximum(np.linalg.norm(nose, axis=1), 1e-6)[:, None]
        vh = np.nan_to_num(vel.copy())
        vh[:, 1] = 0
        side_f = np.linalg.norm(vh - (vh * nose).sum(1)[:, None] * nose, axis=1)
        side_f = np.convolve(np.where(present, side_f, 0), np.ones(3) / 3, mode="same")
        side = np.interp(t_emit, tf, side_f)
        # tyre squeal only when the car really slides sideways. The old cornering
        # (lateral g) and braking guesses made every car squeal in every corner
        # and braking zone once the tyre sounds actually played (Dec 14)
        # LMU_SLIP_START: sideways m/s where the squeal starts (2.5 = only real slides;
        # ~1.2 also lets a hard-loaded tyre scrub / squeal mid-corner, like on TV)
        slip = np.clip((side - float(os.environ.get("LMU_SLIP_START", "2.5"))) * 1.3, 0, 40)
        # LMU_SQUEAL_G: also a tyre squeal on the hardest cornering (lateral g over
        # this, e.g. 1.8 = only Eau Rouge / Pouhon-type corners), rising over 0.6 g
        if os.environ.get("LMU_SQUEAL_G"):
            sp_f = np.linalg.norm(vh, axis=1)
            hd = np.unwrap(np.arctan2(vh[:, 0], vh[:, 2] + 1e-9))
            yaw = np.gradient(hd) / max(1e-6, float(tf[1] - tf[0]) if len(tf) > 1 else 1.0)
            latg = np.abs(sp_f * yaw) / 9.81
            latg = np.where(present & (sp_f > 15), latg, 0)
            latg = np.convolve(latg, np.ones(7) / 7, mode="same")
            g0 = float(os.environ["LMU_SQUEAL_G"])
            corner = np.interp(t_emit, tf, np.clip((latg - g0) / 0.6, 0, 1)) * 6.0
            slip = np.maximum(slip, corner)
            print(f"  car {car.get('id', '?')}: hard-cornering squeal {100 * (corner > 0.5).mean():.0f}% of the time "
                  f"(max {latg.max():.1f} g)")
        # tyres that spin on the spot: leaving the box, or out of a slow corner (the replay has how fast each wheel turns)
        ws_ = np.array([list(q) if q else [0.0] * 4 for q in (car.get("wheel_speed") or [])[:len(frames)]], float).reshape(-1, 4)
        if len(ws_) == len(frames) and len(ws_) > 5 and os.environ.get("LMU_WHEELSPIN", "1") != "0":
            along_ = np.abs((vh * nose).sum(1))
            fast_ = (along_ > 15) & (ws_.min(1) > 10)
            R_ = np.clip(np.median(along_[fast_, None] / ws_[fast_], 0), .30, .38) if fast_.sum() > 20 else np.full(4, .35)
            lit = np.where(present & (along_ < 45), (ws_ * R_ - along_[:, None]).max(1) - 3.0, 0)
            lit = np.where(lit > 40, 0, lit)                     # (a wheel that's come off its hub: the replay has nonsense then)
            lit = np.where(np.convolve(lit > 0, np.ones(3), "same") > 2.5, np.clip(lit, 0, None), 0)
            if lit.any():
                slip = np.maximum(slip, np.interp(t_emit, tf, np.clip(.45 + lit * .10, 0, 1.7) * (lit > 0)))
                print(f"  car {car.get('id', '?')}: its wheels spin for {(lit > 0).sum()} frames, up to {lit.max() + 3:.0f} m/s")
        if os.environ.get("LMU_SLIP_DEBUG"):
            print(f"  slipdbg car {car.get('id')}: slip>2 {100*(slip>2).mean():.0f}% of time, side>4 {100*(side>4).mean():.0f}%")
        if (side_f > 4).any():
            print(f"  car {car.get('id', '?')}: sliding (sideways > 4 m/s) {(side_f > 4).sum()} frames, max {side_f.max():.0f} m/s")
        # degrees between the car's nose and the way to the listener: 0 = coming at us, 180 = going away
        to_us = cam - pos
        to_us = to_us / np.maximum(np.linalg.norm(to_us, axis=1), 1e-3)[:, None]
        asp = np.degrees(np.arccos(np.clip((to_us * nose).sum(1), -1, 1)))
        aspect = cut_interp(ts, tf, np.where(present, asp, 90.0), cuts)
        # the front motor of the hybrids: turned by the wheels, negative torque while it charges
        chg = np.clip(medfilt(brk_f, 5) / 0.25, 0, 1) * (medfilt(thr_f, 5) < 0.2) * np.clip((spd_f * 3.6 - 85) / 60, 0, 1)
        chg = np.interp(t_emit, tf, np.convolve(chg, np.ones(3) / 3, mode="same"))
        env = {
            "aspect": aspect, "MGU_RPM": spd * 3.6 * 7.1,
            "MGUTorque": np.where(chg > 0.02, -2200.0 * chg, 0.0),
            "engineRPM": rpm, "filteredThrottle": thr, "throttle": thr,
            "velocity": spd, "brake": brk,
            "wheelRPM_Avg": spd / (2 * math.pi * 0.34) * 60.0,
            # gearbox whine keys (cockpit banks): output shaft ~ wheels x final
            # drive, torque + on power / - on the overrun. Missing, the whine
            # played at a fixed pitch (a steady ~2.3 kHz whistle)
            "transmissionRPM": spd / (2 * math.pi * 0.34) * 60.0 * 3.6,
            "transmissionTorque": thr * 110.0 - (1.0 - thr) * 35.0 * (spd > 5.0),
            "slipSpeedAvg": slip,
            "availForceAvg": 6000.0 + spd ** 2 * 1.2,
            "suspensionMax": np.full(n, 0.3),
            # without these two the game's curves were skipped and the sound ran at full
            # volume all the time: the chassis rattle, and the brakes as if stone cold
            "suspVelAvg": susp_velocity(spd, kerb_f_emit),
            "brakeTempAvg": np.full(n, 380.0),
            "kerb": kerb_f_emit,
            "dirtAvg": np.zeros(n), "waterDepthAvg": np.zeros(n),
            "tractionControlCut": tc * k_tc, "pitLimiterCut": np.zeros(n),
        }
        side_l = side_r = None
        if cockpit_bank and _rides:
            my_rpm = (rpm.copy(), thr * cut, brk.copy())
            # the game's separate left / right inside-wind recordings keep their sides
            nm = lambda l: os.path.basename(l[0].replace("\\", "/")).lower()
            ll = [l for l in loops if re.search(r"_l_in|_left", nm(l))]
            rr = [l for l in loops if re.search(r"_r_in|_right", nm(l))]
            center = [l for l in loops if l not in ll and l not in rr]
            # the game's inside wind flutters like something loose: further back than in the game
            kw = float(os.environ.get("LMU_INSIDE_WIND", "0.3"))
            side_l, side_r = synth_car(ll, car_dir, env, n) * kw, synth_car(rr, car_dir, env, n) * kw
            # low wind rumble reaches both sides of the mic alike: share it
            from scipy.signal import butter as _bt, sosfilt as _sf
            _lo = _bt(4, 300, "low", fs=SR, output="sos")
            low_l, low_r = _sf(_lo, side_l), _sf(_lo, side_r)
            shared = (low_l + low_r) * 0.5
            side_l = (side_l - low_l + shared).astype(np.float32)
            side_r = (side_r - low_r + shared).astype(np.float32)
            mono = synth_car(center, car_dir, env, n) * cut
        else:
            mono = synth_car(loops, car_dir, env, n) * cut
        if os.environ.get("LMU_NO_EXTRAS") != "1":
            mono = mono + car_extras(car_dir, rpm, thr, spd, brk, shifts, n, down_at=down_at)
        try:                                                          # the engine is off while they work at it, and started again
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import pit_audio
            runs = pit_audio.engine_runs(shot, car, t_emit + float(shot.get("start_time") or 0.0), car_dir, load_wav, SR, bool(_rides))
            if runs is not None:
                mono = (mono * runs[0] + runs[1]).astype(np.float32)
                print(f"  car {car.get('id', '?')}: engine off for {100 * (runs[0] < .5).mean():.0f}% of the time, in the pits")
        except Exception as e:  # noqa: BLE001
            print(f"  engine off in the pits: {type(e).__name__} {e}")
        # our own tyre squeal on top of the game's (its skid loops are mixed far under
        # the engine and were inaudible on video). Matched to real GT3 squeal
        # (trackside clips, Dec 15): a narrow band at ~1-1.25 kHz with bands at
        # 2x and 3x, each ~100 Hz wide (a scratchy tone, not a pure whistle), the
        # pitch drifting slowly and rising a little with the slide; no broad hiss.
        # LMU_SQUEAL_SYNTH scales it (0 = off).
        sq_k = float(os.environ.get("LMU_SQUEAL_SYNTH", "1.0"))
        if sq_k > 0 and (slip > 0.3).any():
            from scipy.signal import butter as _b2, sosfilt as _s2
            amt = np.clip(slip / 3.0, 0, 1)
            amt = np.convolve(amt, np.ones(2400) / 2400, mode="same")      # ~50 ms swell / fade
            rng_s = np.random.default_rng(int(car.get("id", 0) or 0) + 77)
            tt = np.arange(n) / SR
            # LMU_SQUEAL_HZ: middle pitch (650; ~1 kHz+ starts to sound like brake squeal)
            hz = float(os.environ.get("LMU_SQUEAL_HZ", "650"))   # at racing speed
            f0 = float(rng_s.uniform(hz * 0.85, hz * 1.15))
            knots = np.arange(0, tt[-1] + 0.4, 0.4)
            drift = np.interp(tt, knots, rng_s.normal(0, 1, len(knots)))
            drift = np.convolve(drift, np.ones(9600) / 9600, mode="same") * 0.05
            # pitch follows the sliding speed: sharpest at racing speed, sinking to
            # a lower groan / scrub (x0.75) as the car slows to a stop
            # (the rise in the 650S spin clip is most likely Doppler, the car
            # coming towards the camera)
            slow = np.clip((50.0 - spd) / 42.0, 0, 1)
            slow = np.convolve(slow, np.ones(9600) / 9600, mode="same")
            fr = f0 * (1 + drift - 0.25 * slow)
            ph = 2 * np.pi * np.cumsum(fr) / SR
            lp = _b2(2, 110, "low", fs=SR, output="sos")     # ~200 Hz wide bands like the clips: scrubby, not a whistle
            sq = np.zeros(n)
            for k, g in ((1, 1.0), (2, 0.65), (3, 0.3)):
                a_ = _s2(lp, rng_s.normal(0, 1, n))
                b_ = _s2(lp, rng_s.normal(0, 1, n))
                nrm = float(np.sqrt(np.mean(a_ ** 2 + b_ ** 2)) + 1e-9)
                # narrow noise band round the partial + a little of the pure tone
                sq += g * (a_ * np.cos(k * ph) + b_ * np.sin(k * ph)) / nrm
            sq /= float(np.sqrt(np.mean(sq ** 2)) + 1e-9)
            lvl = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)
            mono = mono + (sq * amt * lvl * 2.2 * sq_k).astype(np.float32)
            print(f"  car {car.get('id', '?')}: squeal {100 * (amt > 0.1).mean():.0f}% of the time", flush=True)
        # kerb rumble: banks without kerb samples get it all from here
        has_rmbl = any(any(isinstance(gg, dict) and gg.get("key") == "kerb" for gg in (lp[1] or [])) for lp in loops) \
            if isinstance(loops, list) else False
        k_lvl = float(np.sqrt(np.mean(mono ** 2)) + 1e-9) * float(os.environ.get("LMU_KERB_SYNTH", "0.8")) * (0.4 if has_rmbl else 1.0)
        if not (cockpit_bank and _rides) or os.environ.get("LMU_GAME_RATTLE") == "1":
            mono = mono + kerb_rumble(spd, kerb_f_emit, k_lvl, n, seed=int(car.get("id", 0)) + 3)
        src_mono = mono
        if os.environ.get("LMU_IMPACTS", "1") != "0":
            new_ = os.environ.get("LMU_CRASH_SOUND", "0") != "0"   # 1: the game's own crash recordings (crash_audio.py)
            imp = None
            if new_:
                import crash_audio
                imp = crash_audio.events(shot, car)
                if imp is None:                                  # nobody knows what it hit: from how it slowed down
                    imp = [(f, .9 * g, "wall") for f, g in find_impacts(pos, present, fps)]
            else:
                imp = find_impacts(pos, present, fps)
            if imp and new_:
                print(f"  car {car.get('id', '?')}: " + ", ".join(f"hits {w} at {f / fps:.1f} s ({v * 3.6:.0f} km/h)" for f, v, w in imp))
                _st = np.sqrt(np.convolve(mono ** 2, np.ones(SR // 4) / (SR // 4), "same")[::SR // 10])
                mono = mono + (crash_audio.make(imp, fps, n, SR, cockpit_bank and _rides, int(car.get("id", 0) or 0), core_sound, wav_file)
                               * float(np.percentile(_st, 85) + 1e-9) * float(os.environ.get("LMU_IMPACT_GAIN", "1.8"))).astype(np.float32)
            elif imp:
                print(f"  car {car.get('id', '?')}: " + ", ".join(f"hit at {f / fps:.1f} s ({g:.0f} g)" for f, g in imp))
                mono = mono + (impact_sound(imp, fps, n, cockpit_bank and _rides, seed=int(car.get("id", 0) or 0))
                               * float(np.sqrt(np.mean(mono ** 2)) + 1e-9) * float(os.environ.get("LMU_IMPACT_GAIN", "2.5"))).astype(np.float32)
        # Doppler pitch: resample the mono signal along emitted time
        src = t_way * SR
        i0 = np.clip(src.astype(np.int64), 0, n - 2)
        fr = (src - i0).astype(np.float32)
        mono = mono[i0] * (1 - fr) + mono[i0 + 1] * fr
        # --- propagation: one 3-band split (<1.2 kHz, 1.2-3.5 kHz, >3.5 kHz) per car,
        # gains per band from real air absorption (ISO 9613-ish, ~20 C / 70 %:
        # ~0.4 / 1.2 / 5 dB per 100 m), the bend over / round whatever blocks the
        # line (Maekawa, from the traced sound paths), and the car's body shadowing
        # its exhaust. Absorption rises with the square of the pitch, so a car
        # 300 m away keeps some rasp, not a 1.8 kHz muffled hum (Dec 15).
        # Everything the car makes (engine, tyres, squeal, kerbs) goes through it.
        from scipy.signal import butter as _bt, sosfilt as _sf
        _ad = float(os.environ.get("LMU_AIR_DAMP", "1.0"))
        d_s = cut_interp(ts, tf, np.where(present, dist, 1e4), cuts)
        if not _rides and not in_cabin:
            # tyres and air tearing past: the rush of a real pass (11 passes on a watch at Road America: 2-8 kHz is
            # 17-20 dB under the whole, ours was 23-26), and the breath left of a car far away
            _rush = float(os.environ.get("LMU_RUSH", "1.0")) * 0.13 * float(np.sqrt(np.mean(mono ** 2)))
            # (low and round, 0.8-2.5 kHz and falling 12 dB an octave: with more top it was a steady rustle of leaves)
            _hs = _sf(_bt(1, [700, 2200], "band", fs=SR, output="sos"), np.random.default_rng(77).normal(size=n))
            _hs = _sf(_bt(2, 3200, "low", fs=SR, output="sos"), _hs)
            _vs = np.interp(ts, tf, np.linalg.norm(np.gradient(pos, axis=0), axis=1) * fps)
            mono = mono + (_hs / _hs.std() * _rush * np.clip(_vs / 70.0, 0, 1.4) ** 2.5).astype(np.float32)
        lo_b = _sf(_bt(2, 1200, "low", fs=SR, output="sos"), mono).astype(np.float32)
        rest = mono - lo_b
        mid_b = _sf(_bt(2, 3500, "low", fs=SR, output="sos"), rest).astype(np.float32)
        hi_b = rest - mid_b
        # the very top goes first in air (~10 dB per 100 m above 7 kHz)
        _top = hi_b - _sf(_bt(2, 7000, "low", fs=SR, output="sos"), hi_b).astype(np.float32)
        hi_b = hi_b - _top * (1 - 10 ** (-0.07 * _ad * np.minimum(d_s, 2000) / 20)).astype(np.float32)
        att = [0.004 * _ad * d_s, 0.012 * _ad * d_s, 0.032 * _ad * d_s]          # dB
        ci_a = acou_ids.get(str(car.get("id"))) if acou is not None else None
        occl = np.zeros(n, dtype=np.float32)
        if ci_a is not None and not _rides:
            tA = acou["frames"] / fps
            occ_k = float(os.environ.get("LMU_OCCLUSION", "1.0"))
            # smooth the traced detour over ~0.25 s so cars don't pump in and out
            dl_f = acou["delta"][ci_a].astype(np.float64)
            w_ = max(1, int(round(0.25 * fps / max(1, int(acou["step"])))))
            dl_f = np.convolve(np.pad(dl_f, w_, mode="edge"), np.ones(2 * w_ + 1) / (2 * w_ + 1), mode="same")[w_:-w_]
            dl = np.interp(ts, tA, dl_f) * occ_k
            rc = np.interp(ts, tA, acou["rear_cos"][ci_a])
            front = np.clip((1 - rc) / 2, 0, 1)
            for b, (f_, sh) in enumerate(((500.0, 1.5), (2000.0, 4.0), (6000.0, 7.0))):
                if two_sides:                      # the front recordings are already what's left of it there
                    sh = 0.0
                N = 2 * dl * f_ / SPEED_OF_SOUND
                att[b] = att[b] + np.minimum(10 * np.log10(3 + 20 * N) - 10 * np.log10(3), 22.0) + sh * front
            occl = np.clip(dl / 6.0, 0, 1).astype(np.float32)        # how hidden: for the diffuse send
            near_ = d_s < 400
            if ((dl > 1) & near_).any():
                print(f"  car {car.get('id', '?')}: blocked {100 * ((dl > 1) & near_).sum() / max(1, near_.sum()):.0f}% of its time in earshot")
        # a hidden car is still heard through the diffuse sound off the hills,
        # trees and stands round it: send that share to a long reverb (below)
        diffuse = (lo_b * 10 ** (-0.004 * _ad * d_s / 20) + 0.3 * mid_b * 10 ** (-0.012 * _ad * d_s / 20)) * occl
        mono = (lo_b * 10 ** (-att[0] / 20) + mid_b * 10 ** (-att[1] / 20) + hi_b * 10 ** (-att[2] / 20)).astype(np.float32)
        # ground reflection: the second path off the track surface, a few ms
        # later; its interference with the direct sound is the "flanging" of a
        # car going past. Only where the direct path is open.
        if os.environ.get("LMU_GROUND_REFLECT", "1") != "0" and not _rides:
            hs = 0.45
            hv = np.abs(cam[:, 1] - pos[:, 1])
            hr = np.maximum(1.5, hv)
            horiz = np.sqrt(np.maximum(dist ** 2 - hv ** 2, 0.0))
            d_dir = np.sqrt(horiz ** 2 + (hr - hs) ** 2)
            d_ref = np.sqrt(horiz ** 2 + (hr + hs) ** 2)
            extra = cut_interp(ts, tf, np.where(present, d_ref - d_dir, 0.0), cuts)
            te = np.clip(t_way - extra / SPEED_OF_SOUND, 0, tf[-1]) * SR
            j0 = np.clip(te.astype(np.int64), 0, n - 2)
            fj = (te - j0).astype(np.float32)
            gref = onepole(src_mono[j0] * (1 - fj) + src_mono[j0 + 1] * fj, 0.45)   # tarmac / grass take the top off
            mono = mono + gref * (0.55 * (1.0 - occl) * 10 ** (-att[0] / 20)).astype(np.float32)
        # distance falloff + stereo pan
        # LMU_AUDIO_FOCUS=<car id>: a trackside effects mic near that car (TV
        # style) -- it's never heard from further than LMU_AUDIO_FOCUS_M (40 m)
        _dist = dist
        if os.environ.get("LMU_AUDIO_FOCUS") == str(car.get("id")):
            _dist = np.minimum(dist, float(os.environ.get("LMU_AUDIO_FOCUS_M", "40")))
        gain = np.maximum(cut_interp(ts, tf, np.where(present, 1.0 / np.maximum(_dist, 4.0) * 4.0, 0.0), cuts), 0).astype(np.float32)
        side = np.einsum("ij,ij->i", (pos - cam) / np.maximum(dist, 1e-3)[:, None], right)
        pan = np.clip(cut_interp(ts, tf, np.clip(side, -1, 1), cuts), -1, 1)
        if _forced:
            pan[:] = 0.0
        if side_l is not None:
            # riding in the car: a stereo cabin instead of a panned point source
            cl, cr = stereo_cabin(mono)
            lvl = float(np.sqrt(np.mean(mono ** 2))) * 0.1
            # real onboards don't tick and rattle: a kerb is a deep thump through the floor
            tk = float(os.environ.get("LMU_CABIN_TICKS", "0"))
            rl, rr_ = cabin_rattles(spd, kerb_f_emit, lvl * tk, n) if tk > 0 else (np.zeros(n, np.float32), np.zeros(n, np.float32))
            ml, mr = cabin_resonance(mono, level=0.15)
            hit = chassis_hits(pos, present, fps, n, lvl,
                               gvert=telemetry_vert_g(shot, car, float(shot.get("start_time", 0.0)) + np.arange(nf) / fps))
            hv_ = np.zeros(n)
            for i_, a_ in HITS:
                hv_[i_] = max(hv_[i_], a_)
            kl, kr = chassis_rattle(spd, kerb_f_emit, hv_, lvl, n, seed=int(car.get("id", 0) or 0))
            if os.environ.get("LMU_DEBUG_RATTLE"):
                for nm_, q_ in (("engine etc", cl), ("rattle", kl), ("ticks", rl), ("hits", hit), ("resonance", ml), ("wind", side_l)):
                    q2 = np.sqrt(np.convolve(np.asarray(q_, float) ** 2, np.ones(4800) / 4800, "same"))
                    print(f"    {nm_:11s} median {20 * np.log10(np.median(q2) + 1e-9):6.1f} dB  loudest 2% {20 * np.log10(np.percentile(q2, 98) + 1e-9):6.1f} dB")
            L += (cl + side_l + rl + ml + hit + kl) * gain
            R += (cr + side_r + rr_ + mr + hit * 0.9 + kr) * gain
            print("  stereo cabin, rattles, panel resonances")
        else:
            if in_cabin:
                # the other cars from inside a closed cockpit: dull and far down. Unmuffled, their kerb
                # rumble and tyres sounded like something rattling in our own car
                from scipy.signal import butter as _bc, sosfilt as _sc
                mono = (_sc(_bc(2, 420, "low", fs=SR, output="sos"), mono) * float(os.environ.get("LMU_OTHERS_INSIDE", "0.25"))).astype(np.float32)
            L += mono * gain * np.sqrt(0.5 * (1 - pan)).astype(np.float32)
            R += mono * gain * np.sqrt(0.5 * (1 + pan)).astype(np.float32)
            if acou is not None:
                DIFF[:] += (diffuse * gain * 0.35 * float(os.environ.get("LMU_REVERB", "1.0"))).astype(np.float32)
            # echoes off the hard surfaces round the camera: each its own path
            # length, so its own delay and Doppler, from where it really is
            echo_k = float(os.environ.get("LMU_ECHO", "1.0"))
            if ci_a is not None and echo_k > 0 and acou["patch_pos"].shape[0]:
                tA = acou["frames"] / fps
                pgain = acou["patch_gain"][ci_a]
                src_lp = onepole(src_mono, 0.35)        # hard surfaces and air: echoes are darker
                for k, Pk in enumerate(acou["patch_pos"]):
                    gk_f = pgain[:, k]
                    if gk_f.max() < 1e-3:
                        continue
                    Lk = np.linalg.norm(pos - Pk, axis=1) + np.linalg.norm(cam - Pk, axis=1)
                    Lk_s = cut_interp(ts, tf, np.where(present, Lk, 1e4), cuts)
                    gk = np.interp(ts, tA, gk_f) * echo_k * 4.0 / np.maximum(Lk_s, 4.0)
                    te = np.clip(ts - Lk_s / SPEED_OF_SOUND, 0, tf[-1]) * SR
                    j0 = np.clip(te.astype(np.int64), 0, n - 2)
                    fj = (te - j0).astype(np.float32)
                    ek = (src_lp[j0] * (1 - fj) + src_lp[j0 + 1] * fj) * gk.astype(np.float32)
                    sd = float(np.clip(np.dot((Pk - cam[0]) / max(1e-3, np.linalg.norm(Pk - cam[0])), right[0]), -1, 1))
                    L += ek * np.float32(math.sqrt(0.5 * (1 - sd)))
                    R += ek * np.float32(math.sqrt(0.5 * (1 + sd)))
        used += 1
        # the camera rides in this car? (onboard mic colouring below)
        inside = (dist[present] < 3.0).mean() if present.any() else 0.0
        if inside > 0.5 and (onboard_speed is None or inside > onboard_speed[0]):
            onboard_speed = (inside, np.interp(ts, tf, spd_f))
    import pickle
    if hand_in:                                                       # one of the helpers: hand over and stop here
        with open(hand_in, "wb") as f:
            pickle.dump((L, R, DIFF, used, onboard_speed, cockpit_bank, my_mic, my_rpm), f, protocol=4)
        sys.stdout.flush()
        os._exit(0)
    for pid, f in kids:
        _pid, how = os.waitpid(pid, 0)
        if how:
            raise RuntimeError("one of the sound helpers stopped (LMU_AUDIO_WORKERS=1 does it without them)")
        l_, r_, d_, u_, sp_, cb_, mm_, mr_ = pickle.load(open(f, "rb"))
        os.remove(f)
        L += l_
        R += r_
        DIFF += d_
        used += u_
        cockpit_bank = cockpit_bank or cb_
        my_mic, my_rpm = my_mic or mm_, my_rpm if my_rpm is not None else mr_
        if sp_ is not None and (onboard_speed is None or sp_[0] > onboard_speed[0]):
            onboard_speed = sp_
    try:                                                              # wheel guns, air jacks, the pit lane
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import pit_audio
        got = pit_audio.add(shot, cam, right, in_cabin or cockpit_bank, n, SR, core_sound, wav_file, FIXED or max(float(np.percentile(np.abs(L + R), 99)), 0.05))
        if got:
            L += got[0]
            R += got[1]
    except Exception as e:  # noqa: BLE001
        print(f"  pit sounds failed: {type(e).__name__} {e}")
    mic = os.environ.get("LMU_MIC", "auto")
    onboard = onboard_speed is not None and mic != "off" or mic == "onboard"
    # inside a car there's no trackside reverb to speak of
    if acou is not None and not onboard:
        enc = float(acou["enclosure"])
        rv_k = float(os.environ.get("LMU_REVERB", "1.0"))
        rv_wet = min(0.6, (0.10 + 0.35 * enc) * rv_k * PROFILE_REVERB.get(PROFILE, 1.0))
        rv_len = float(np.clip(0.6 + float(acou["mean_range"]) / 150.0, 0.7, 2.2))
        print(f"  reverb from the surroundings: wet {rv_wet:.2f}, tail {rv_len:.1f} s")
        mix = reverb(np.stack([L, R], axis=1), wet=rv_wet, length=rv_len)
        if np.abs(DIFF).max() > 0:
            dwet = reverb(np.stack([DIFF, DIFF], axis=1), wet=1.0, length=max(rv_len, 1.6))
            mix = mix + dwet
    else:
        mix = np.stack([L, R], axis=1) if onboard else reverb(np.stack([L, R], axis=1))
    if onboard and cockpit_bank:
        # onboard cameras sit off-centre: the real 720S onboard is ~6 dB left-heavy
        mix[:, 1] *= 10 ** (-(my_mic["left_db"] if my_mic else CAM_LEFT_DB) / 20.0)
    if onboard:
        spd_mic = onboard_speed[1] if onboard_speed is not None else np.full(len(mix), 50.0)
        if os.environ.get("LMU_DUMP_MIX") and my_rpm:         # for tools/mic_fit.py
            np.savez(os.environ["LMU_DUMP_MIX"], mix=mix.astype(np.float32), spd=spd_mic, rpm=my_rpm[0], thr=my_rpm[1])
        mix = onboard_mic(mix, spd_mic, cockpit=cockpit_bank, car=my_mic,
                          rpm=my_rpm[0] if my_rpm else None, thr=my_rpm[1] if my_rpm else None, brake=my_rpm[2] if my_rpm else None)
        print("  onboard mic colouring" + (" (this car's own)" if my_mic else ""))
    level = float(shot.get("wind_noise", 0.0) or 0.0)
    if os.environ.get("LMU_WIND_LEVEL"):           # Sound tab: scales the shot's wind
        level *= float(os.environ["LMU_WIND_LEVEL"])
    level *= PROFILE_WIND.get(PROFILE, 1.0)
    if level > 0:
        ref = float(np.sqrt(np.mean(mix ** 2))) or 0.05
        if os.environ.get("LMU_WIND", "gopro") == "old":
            mix = mix + wind_noise(cam, fps, len(mix), level, ref)
        else:
            wind, duck = wind_gopro(cam, fps, len(mix), level, ref)
            # the camera's automatic gain pulls everything down on big gusts
            mix = mix * (1.0 / (1.0 + 0.6 * level * duck))[:, None] + wind
        print(f"  wind noise x{level:.2f}")
    if PROFILE != "phone" and not onboard:
        mix = mic_profile(mix, PROFILE)
        print(f"  {PROFILE} microphone")
    if cuts and not cockpit_bank:
        g = np.ones(len(mix), dtype=np.float32)
        w_ = int(0.012 * SR)
        ramp = np.r_[np.linspace(1, 0, w_), np.linspace(0, 1, w_)] ** 0.7
        for c in cuts:
            k = int(tf[c] * SR) - w_
            if 0 <= k and k + 2 * w_ <= len(g):
                g[k:k + 2 * w_] = np.minimum(g[k:k + 2 * w_], ramp)
        mix = mix * g[:, None]
    # loudness: scale by a near-peak level (not the single loudest sample: one
    # kerb hit or crash used to pull the whole video ~8 dB down) and round off
    # the few peaks above it with a soft limiter
    ref = float(np.percentile(np.abs(mix), 99.9))
    if os.environ.get("LMU_AUDIO_LEVEL"):
        print(f"  level {ref:.4f}")
    if FIXED:                                          # (pieces of one clip that have to stay as loud as they are beside each other)
        ref = FIXED * 4.0
    if ref > 0:
        mix = mix / ref * 0.7
        mix = (np.tanh(mix / 0.89) * 0.89).astype(np.float32)
    w = wave.open(out_path, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
    w.close()
    print(f"engine audio: {used} cars, {n / SR:.1f} s -> {out_path}")


if __name__ == "__main__":
    _me = os.getpid()
    try:
        main()
    except BaseException:
        if os.getpid() != _me:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        raise
