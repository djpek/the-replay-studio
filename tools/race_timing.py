"""Running order and gaps of a shot, frame by frame: the cars' positions from the replay give how far
round each one is, the game's result file (UserData/Log/Results/*.xml) gives the lap it is on.

  python3 race_timing.py SHOT.json RESULT.xml OUT.json
"""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np


def read_result(path):
    """[{name, number, team, laps: [(lap, start time, position at its end, lap time)]}], track length."""
    root = ET.fromstring(re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", re.sub(r"<!DOCTYPE.*?\]>", "", open(path, encoding="utf-8", errors="replace").read(), flags=re.S)))
    rr = root.find("RaceResults")
    out = []
    for d in rr.iter("Driver"):
        g = lambda k: (d.findtext(k) or "").strip()
        laps = []
        for l in d.findall("Lap"):
            try:
                laps.append((int(l.get("num")), float(l.get("et")), int(l.get("p") or 0), float(l.text) if re.match(r"^\s*\d", l.text or "") else None))
            except (TypeError, ValueError):
                pass
        out.append({"minutes": float(rr.findtext("RaceTime") or 0), "name": g("Name"), "number": g("CarNumber"), "team": g("TeamName"), "grid": int(g("GridPos") or 0), "laps": laps, "class": g("CarClass"), "car": g("CarType")})
    return out, float(rr.findtext("TrackLength") or 0), rr.findtext("TrackVenue")


def centre_line(p, fps, line):
    """One lap of a car's path from the start line, a point every ~2 m, and its length."""
    step = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    s = np.cumsum(step)
    near = np.linalg.norm(p - line, axis=1)
    hits = [i for i in range(1, len(p) - 1) if near[i] < 30 and near[i] <= near[i - 1] and near[i] < near[i + 1]]
    if len(hits) < 2 or s[hits[1]] - s[hits[0]] < 1000:
        return None
    a, b = hits[0], hits[1]
    q = np.arange(s[a], s[b], 2.0)
    return np.stack([np.interp(q, s, p[:, k]) for k in (0, 1, 2)], 1), s[b] - s[a], hits


def along(p, line, length):
    """Distance round the lap (0..length) of each position."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(line).query(p)
    return i * length / len(line), d


def build(shot, result):
    fps, n, t0 = float(shot["fps"]), shot["frame_count"], float(shot["start_time"])
    t = t0 + np.arange(n) / fps
    drivers, _, venue = read_result(result)
    by = {d["name"]: d for d in drivers}
    P, D = {}, {}
    for c in shot["cars"]:
        d = by.get(c["name"])
        if d and d["laps"] and len(c["frames"]) >= n and all(c["frames"][:n]):
            P[c["id"]] = np.array([f[:3] for f in c["frames"][:n]], float)
            D[c["id"]] = d
    # the start line: where cars are when a lap begins (many crossings, the median point)
    pts = []
    for i, d in D.items():
        for lap, et, _p, _lt in d["laps"]:
            if t[0] < et < t[-1] and lap > 1:
                k = (et - t0) * fps
                pts.append([np.interp(k, np.arange(n), P[i][:, a]) for a in range(3)])
    if len(pts) < 5:
        raise SystemExit(f"only {len(pts)} line crossings in this shot: is it the right result file ({venue})?")
    pts = np.array(pts)
    line = np.median(pts, 0)
    print(f"{venue}: {len(D)} cars, {len(pts)} line crossings, spread {np.median(np.linalg.norm(pts - line, axis=1)):.1f} m")
    ref = next(filter(None, (centre_line(P[i], fps, line) for i in P)))
    path, length, _h = ref
    print(f"lap {length:.0f} m")
    prog = {}
    for i in P:
        s, off = along(P[i], path, length)
        starts = np.array([et for _l, et, _p, _x in D[i]["laps"]])
        nums = np.array([l for l, *_ in D[i]["laps"]])
        lap = nums[np.clip(np.searchsorted(starts, t, "right") - 1, 0, len(nums) - 1)].astype(float)
        # the crossing time and the nearest point can disagree for a moment at the line
        # (the grid stands behind the line when lap 1 is started)
        lap += np.where((s > length * 0.9) & (_since(t, starts) < np.where(t < starts[min(1, len(starts) - 1)], 25, 3)), -1, 0)
        lap += np.where((s < length * 0.1) & (_until(t, starts) < 3), 1, 0)
        lap += np.where(t < starts[0], np.where(s > length * 0.5, -1, 0), 0)
        gone = t > starts[-1] + 300
        prog[i] = np.where(gone, -1, np.maximum.accumulate(lap + s / length))
    ids = sorted(prog)
    M = np.stack([prog[i] for i in ids])
    order = np.argsort(-M, axis=0, kind="stable")
    lead = M.max(0)
    rows = []
    for f in range(0, n, max(1, int(fps // 2))):
        cur, L = [], lead[f]
        ahead = None
        for r in order[:, f]:
            i = ids[r]
            if M[r, f] < 0:
                continue
            gap = _behind(lead, L, M[r, f], f, fps, D, ids, i, order[0, f])
            it = None if ahead is None else _behind(M[ahead], M[ahead, f], M[r, f], f, fps, D, ids, i, ahead)
            cur.append([i, None if gap is None else round(float(gap), 3), None if it is None else round(float(it), 3), int(M[r, f])])
            ahead = r
        rows.append({"f": f, "t": round(float(t[f]), 2), "o": cur})
    info = {str(i): {"name": D[i]["name"], "number": D[i]["number"], "car": D[i]["car"], "grid": D[i]["grid"]} for i in ids}
    return {"venue": venue, "length": round(float(length)), "fps": fps, "green": min(d["laps"][0][1] for d in drivers if d["laps"]), "race_seconds": 60 * drivers[0]["minutes"], "laps": max((d["laps"][-1][0] for d in drivers if d["laps"]), default=0), "step": max(1, int(fps // 2)), "cars": info, "rows": rows,
            "progress": {str(i): [round(float(v), 5) for v in prog[i][::3]] for i in ids}}


def _since(t, starts):
    k = np.searchsorted(starts, t, "right") - 1
    return np.where(k >= 0, t - starts[np.clip(k, 0, None)], 1e9)


def _until(t, starts):
    k = np.searchsorted(starts, t, "right")
    return np.where(k < len(starts), starts[np.clip(k, None, len(starts) - 1)] - t, 1e9)


def _behind(curve, now, mine, f, fps, D, ids, i, r):
    """Seconds since the car ahead was where this car is now (its own history), else the gap at the last line."""
    if now - mine <= 1e-9:
        return 0.0
    k = np.searchsorted(curve[:f + 1], mine)
    if k > 0:
        a, b = curve[k - 1], curve[k]
        x = k - 1 + (0 if b <= a else (mine - a) / (b - a))
        return (f - x) / fps
    lap = int(mine)
    a = next((et for l, et, *_ in D[ids[r]]["laps"] if l == lap), None)
    b = next((et for l, et, *_ in D[i]["laps"] if l == lap), None)
    return b - a if a is not None and b is not None else None


if __name__ == "__main__":
    out = build(json.load(open(sys.argv[1])), sys.argv[2])
    json.dump(out, open(sys.argv[3], "w"))
    print(f"{len(out['rows'])} rows, {os.path.getsize(sys.argv[3]) // 1024} kB")
