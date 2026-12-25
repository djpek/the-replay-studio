"""moments.py REPLAY.Vcr: the pit stops and crashes of a whole replay as JSON, for the studio's Moments window.
[{kind: pit|crash, car, t: the moment itself, t0, t1: what to film, into, stands, goes, out (pit stops, s of the replay), ups: when it's on its
jacks, what: [tyres, nose, tail, wing, suspension LF.., towed] or what broke, force, other: the other car or null}], by time"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import car_health as H

WHEEL = dict(LF="left front", RF="right front", LR="left rear", RR="right rear")


def stops(c, d, known, rp=None):
    got = dict(stops=[list(x[:5]) for x in d.get("stops") or []])
    H.mended(got, d, d.get("hits") or [], -1e9, known, rp, int(c))
    for s in got["stops"]:
        a, b, ups, into, out = s[:5]
        long = max((y - x for x, y in ups), default=0)
        what = (["tyres"] if 5 < long < H.MEND else []) + ([w + " side" if w in ("left", "right") else w for w in s[5]] if len(s) > 5 else []) + ["suspension " + WHEEL[w] for w in (s[6] if len(s) > 6 else [])]
        yield dict(kind="pit", car=int(c), t=a, t0=max(min(into, a - 12.5), a - 16), t1=min(out, b + 6), into=into, stands=a, goes=b, out=out, ups=ups, what=what or ["fuel"], force=0, other=None)


def crashes(c, d, known, hard):
    off = [(t, int(b)) for t, b in d.get("off") or []]
    if known:
        T = [x for x in d.get("touch") or [] if x[4] >= H.HARD]                # (however little the session lets it break)
    else:
        T = [[h[0], -h[1], 0, -h[2], 170 * float(np.hypot(h[1], h[2])), -1] for h in hard if np.hypot(h[1], h[2]) > 9]
    moved = d.get("moved") or []
    i = 0
    while i < len(T):
        e = i
        while e + 1 < len(T) and T[e + 1][0] - T[e][0] < 5:
            e += 1
        G = T[i:e + 1]
        i = e + 1
        top = max(G, key=lambda x: x[4])
        a, b = G[0][0], G[-1][0]
        lost = [w for t, bits in off if a - .5 < t < b + 6 for k, w in enumerate(WHEEL.values()) if bits & (1 << k)]
        what = sorted(set(H.ends(G))) + [s + " side" for s in H.sides(G)] + [f"{w} wheel off" for w in dict.fromkeys(lost)] + (["rear wing off"] if any(bits & H.WING and a - .5 < t < b + 6 for t, bits in off) else [])
        end = min([m for m in moved if m > a] + [b + 7])
        if end - a < 1.5:
            continue
        others = [int(x[5]) for x in G if x[5] >= 0]
        yield dict(kind="crash", car=int(c), t=top[0], t0=a - 5, t1=min(end, b + 7, a + 20), what=what, force=round(float(top[4])), other=others[0] if others else None)


def of(replay):
    J = json.loads(subprocess.run([H.EXE, replay, "--health", "0", "1000000"], capture_output=True, text=True, timeout=300, check=True).stdout)
    hard = H.knocks(J)
    known = any(x.get("touch") for x in J.values())
    out = []
    for c, d in J.items():
        out += list(stops(c, d, known, replay)) + list(crashes(c, d, known, hard.get(c, [])))
    return sorted(out, key=lambda m: m["t"])


if __name__ == "__main__":
    print(json.dumps(of(sys.argv[1])))
