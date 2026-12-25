"""What the replay itself knows about a car's state (vcrdump --health): what has come off it, flat tyres, brake disc temperatures.
Everything per frame of the shot."""
import json, os, subprocess
import numpy as np

EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "release", "vcrdump")
WHEELS = ("LF", "RF", "LR", "RR")
WING = 32
_C = {}


def get(shot):
    """{car id: {off: [(frame, bits)] (the first is how the shot starts), flat: [(wheel 0-3, frame from, frame to, how much
    smaller it rolls)], discs: frames x 4 deg C or None, stops: [(stands, goes, [[up on its jacks, down], ..], into the pit lane, out of it, what is mended, whose suspension)] (s of the replay)}}"""
    key = (shot.get("replay_path"), shot.get("start_time"), shot.get("frame_count"), shot.get("fps"))
    if key in _C:
        return _C[key]
    out = _C[key] = {}
    rp, t0, n, fps = key
    if not rp or t0 is None or not os.path.exists(rp) or not os.path.exists(EXE):
        return out
    t1 = t0 + n / fps
    try:
        got = subprocess.run([EXE, rp, "--health", f"{t0 - 1:.3f}", f"{t1 + 1:.3f}"], capture_output=True, text=True, timeout=180, check=True).stdout
        J = json.loads(got)
    except Exception as e:  # noqa: BLE001
        print(f"car health: {type(e).__name__} {e}", flush=True)
        return out
    t = t0 + np.arange(n) / fps
    hard = knocks(J)
    for c, d in J.items():
        off, now = [], 0
        for tt, bits in d["off"]:
            if tt <= t0:
                now = int(bits)
            elif tt < t1:
                off.append((int(round((tt - t0) * fps)), int(bits)))
        off = [(0, now)] + off
        T = np.array(d["discs"], float).reshape(-1, 5)
        discs = np.stack([np.interp(t, T[:, 0], T[:, 1 + k]) for k in range(4)], 1) if len(T) > 1 else None
        out[int(c)] = dict(off=off, flat=flats(np.array(d.get("roll") or [], float).reshape(-1, 5), d["off"], t0, t1, fps), discs=discs, stops=[x for x in d.get("stops") or [] if x[4] > t0 and x[3] < t1])
        out[int(c)]["touch"] = [((x[0] - t0) * fps, *x[1:]) for x in d.get("touch") or [] if t0 - .3 < x[0] < t1 + .3]
        out[int(c)]["wing"] = wing_path(d.get("wing") or [], t0, fps)
        mended(out[int(c)], d, hard.get(c, []), t0, any(x.get("touch") for x in J.values()))
    return out


_P = {}


def pits(shot):
    """{car id: {box: its place in the pit lane (studio axes), visits: [(into the lane, stands, goes, out of the lane, longest on
    its jacks)]}}, over the whole replay"""
    rp = shot.get("replay_path")
    if rp not in _P:
        _P[rp] = {}
        if rp and os.path.exists(rp) and os.path.exists(EXE):
            try:
                J = json.loads(subprocess.run([EXE, rp, "--pits"], capture_output=True, text=True, timeout=180, check=True).stdout)
                _P[rp] = {int(k): v for k, v in J.items()}
            except Exception as e:  # noqa: BLE001
                print(f"pit stops: {type(e).__name__} {e}", flush=True)
    return _P[rp]


def tyre_age(shot, car):
    """for how long (s) a car has been on these tyres when the shot starts"""
    t = float(shot.get("start_time") or 0)
    v = [x[2] for x in (pits(shot).get(int(car.get("id", -1))) or {}).get("visits", []) if x[2] <= t and x[4] > 6]
    return max(0.0, t - (max(v) if v else 0.0))


MEND = 15.0


def knocks(J):
    """{car: [(when, to its left, forwards (m/s), speed)]}: hard hits. When many cars have one at the same moment it's the PC that
    recorded the replay that got stuck for a moment."""
    L = sorted((h[0], c) for c, d in J.items() for h in d.get("hits") or [])
    T = np.array([x[0] for x in L])
    many = max(3, int(np.ceil(.25 * len(J))))
    out = {}
    for c, d in J.items():
        for h in d.get("hits") or []:
            i, j = np.searchsorted(T, [h[0] - 1.2, h[0] + 1.2])
            if len({x[1] for x in L[i:j]}) < many:
                out.setdefault(c, []).append(tuple(h))
    return out


def side(h):
    """which end of the car a knock was at"""
    _t, left, fwd = h[:3]
    return "tail" if fwd > .5 * abs(left) else "nose"


def wing_path(L, t0, fps):
    """Where a lost rear wing went, as the replay has it (four times a second for 55 s): (its place on the car or None, rows of frame, x y z in
    Blender's axes, w x y z), or None. The game's axes are x to the left, y up, z backwards."""
    A = np.array(L, float).reshape(-1, 8)
    if len(A) < 3:
        return None
    sat = (np.abs(A[:, 1:4]).max(1) < 4) & (A[:, 4] > .9995)     # (that's where it still sat on the car)
    cut = np.flatnonzero((np.diff(A[:, 0]) > 3) | sat[1:]) + 1
    best = None
    for B in np.split(A, cut):                                   # each time it lost one
        on = None
        if (np.abs(B[0, 1:4]).max() < 4) and B[0, 4] > .9995:
            on, B = B[0, [1, 3, 2]], B[1:]
        B = B[np.abs(B[:, 1:4]).max(1) < 30000]
        if len(B) > 2:
            best = on, np.c_[(B[:, 0] - t0) * fps, B[:, 1], B[:, 3], B[:, 2], B[:, 4], -B[:, 5], -B[:, 7], -B[:, 6]]
    return best


HARD = 900.0            # a contact that bends bodywork: door to door is under 500, a wall at speed some thousands


def ends(T):
    """what the contacts [(when, to its left, up, forwards, force, ..)] have broken: {'nose': force, 'tail': force}"""
    f = {k: max((x[4] for x in T if s * x[3] > (.85 if x[4] < HARD else 1.25)), default=0.0) for k, s in (("nose", 1), ("tail", -1))}
    top = max(f.values())
    return [k for k, v in f.items() if v >= max(HARD, .3 * top)] or ([max(f, key=f.get)] if top > 350 else [])


def sides(T):
    """which sides of the car, between its wheels, took a hard knock"""
    f = {s: max((x[4] for x in T if s * x[1] > .55 and abs(x[3]) < 1.25), default=0.0) for s in (1, -1)}
    return [k for s, k in ((1, "left"), (-1, "right")) if f[s] >= HARD]


def corners(T):
    """the wheels whose suspension took a knock: contacts at a corner of the car, the worst first"""
    f = {}
    for x in T:
        if x[4] >= HARD and abs(x[1]) > .75 and abs(x[3]) > 1.5:
            k = ("L" if x[1] > 0 else "R") + ("F" if x[3] > 0 else "R")
            f[k] = max(f.get(k, 0), x[4])
    return sorted(f, key=lambda k: -f[k])


def dents_of(T):
    """contacts -> [(which way it was pushed: to its left, forwards (m/s), .., where: to its left, forwards)], the worst first"""
    out = []
    for x in sorted(T, key=lambda q: -q[4]):
        if x[4] < 260 or len(out) >= 5:
            break
        if any(np.hypot(x[1] - q[3], x[3] - q[4]) < .7 for q in out):
            continue
        v = float(np.clip(x[4] / 170, 2.5, 34))
        end = np.clip((abs(x[3]) - 1.25) / .8, 0, 1)            # at the corners it's pushed in from both sides
        n = np.array([-np.sign(x[1]) * (1 - .8 * end) * min(1, abs(x[1]) / .8), -np.sign(x[3]) * (.12 + end)])
        n = n / np.linalg.norm(n) * v
        out.append((float(n[0]), float(n[1]), v, x[1], x[3]))
    return out


def mended(got, d, hits, t0, known=False):
    """Adds to each stop what was changed there (its sixth value): the replay has the car on its jacks far longer than new tyres
    take, and the damage is gone after that, so it's whatever was broken since the last time. known: the replay says where every
    contact was; otherwise it's worked out from how the car was knocked about. dents: what nobody has mended before the shot."""
    if known:                                                    # (the session's damage multiplier: at 0 % nothing breaks)
        k_ = float(d.get("damage", 100)) / 100
        hits = [(*x[:4], x[4] * k_, *x[5:]) for x in d.get("touch") or [] if k_ > 0]
    ev = [(h[0], 0, h) for h in hits] + [(m, 1, None) for m in d.get("moved") or []] + [(s[0] + .01, 2, s) for s in d.get("stops_all") or d.get("stops") or []]
    ev += [(x[0], 3, x[1]) for x in d.get("off") or []]
    since, wing = [], False
    keep = {round(s[0], 2): s for s in got["stops"]}
    dents = []
    for tt, k, x in sorted(ev, key=lambda q: (q[0], q[1])):
        if k == 0:
            since.append(x)
        elif k == 1:
            since, wing = [], False
        elif k == 3:
            wing = bool(x & WING) or wing and tt < 0
        elif max((b - a for a, b in x[2]), default=0) >= MEND or known and x[1] - x[0] > 18 and (ends(since) or sides(since)) and any(b - a < 6 for a, b in x[2]):
            # (without new tyres it stands on its wheels while it's repaired, and is only lifted when it's put in its place)
            what = sorted(set(ends(since) + sides(since) if known else {side(h) for h in since}) | ({"wing"} if wing else set())) or ([] if known else ["nose"])
            s = keep.get(round(x[0], 2))
            if s is not None and len(s) == 5 and what:
                s.append(what)
                s.append(corners(since) if known else [])
            if x[1] <= t0:
                since, wing = [], False
            else:
                since = since if tt < t0 else []
        if tt <= t0:
            dents = list(since)
    got["dents"] = dents_of(dents) if known else [h[1:4] for h in sorted(dents, key=lambda h: -np.hypot(h[1], h[2]))[:4]]


def flats(A, off, t0, t1, fps):
    """A tyre without air is smaller, so it turns more per metre than the other three do: 10-25 % (measured in race replays)."""
    if len(A) < 25:
        return []
    W = np.abs(A[:, 1:])
    q = W / np.median(W, 0)
    q = q / np.median(q, 1, keepdims=True)
    gone = np.zeros(len(A), int)
    for tt, b in off:
        gone[A[:, 0] >= tt] = b
    out = []
    for k in range(4):
        hot = (q[:, k] > 1.05) & (q[:, k] < 1.45) & (gone & (1 << k) == 0)
        i = 0
        while i < len(hot):
            if not hot[i]:
                i += 1
                continue
            e = i
            while e + 1 < len(hot) and hot[e + 1] and A[e + 1, 0] - A[e, 0] < 40:
                e += 1
            if e - i >= 2:
                a, b = A[i, 0] - 1, A[e, 0] + 1
                hit = [x[0] for x in off if a - 25 < x[0] < a + 2 and x[1]]            # it went in the hit just before
                a = hit[-1] if hit else a
                if a < t1 and b > t0:
                    out.append((k, int(max(-10**6, (a - t0) * fps)), int(min(10**6, (b - t0) * fps)), float(np.median(q[i:e + 1, k]))))
            i = e + 1
    return out
