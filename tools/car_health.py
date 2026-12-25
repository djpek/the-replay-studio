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
    smaller it rolls)], discs: frames x 4 deg C or None, stops: [(stands, goes, [[up on its jacks, down], ..], into the pit lane, out of it)] (s of the replay)}}"""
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
