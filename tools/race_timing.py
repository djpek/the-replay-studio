"""Running order, gaps, laps and pit visits of a whole race, from a replay and the game's result file.

  python3 race_timing.py REPLAY.Vcr OUT.json [RESULT.xml]      (finds the result file itself if not given)

The replay gives every car's position (vcrdump --positions), the result file (UserData/Log/Results/*.xml)
when each lap began. Together: how far each car has gone, so who is ahead of whom, and by how much time.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LMU = Path.home() / ".steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData"


def read_result(path):
    txt = re.sub(r"<!DOCTYPE.*?\]>", "", open(path, encoding="utf-8", errors="replace").read(), flags=re.S)
    rr = ET.fromstring(re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", txt)).find("RaceResults")
    out = []
    for d in rr.iter("Driver"):
        if d.find("Name") is None:
            continue
        g = lambda k: (d.findtext(k) or "").strip()
        laps, times = [], []
        for l in d.findall("Lap"):
            try:
                laps.append((int(l.get("num")), float(l.get("et"))))
            except (TypeError, ValueError):
                continue
            try:
                times.append((laps[-1][1] + float(l.text), float(l.text)))
            except (TypeError, ValueError):
                pass                                      # no time set: --.----
        out.append({"name": g("Name"), "number": g("CarNumber"), "team": g("TeamName"), "grid": int(g("GridPos") or 0), "laps": laps, "times": times,
                    "class": g("CarClass"), "car": g("CarType"), "pits": int(g("Pitstops") or 0)})
    kind = next((e for e in rr if e.find("Driver") is not None), None)
    return {"drivers": out, "race": rr.find("Race") is not None, "session_minutes": float((kind.findtext("Minutes") if kind is not None else 0) or 0), "venue": rr.findtext("TrackVenue") or "", "minutes": float(rr.findtext("RaceTime") or 0),
            "set_laps": int(rr.findtext("RaceLaps") or 0)}


def find_result(names, near, kind="R", folder=LMU / "Log/Results"):
    """The result file of that kind of session (R, Q or P) with the same drivers, written closest to the replay's own time."""
    best = None
    for f in folder.glob(f"*-*{kind}?.xml"):
        away = abs(f.stat().st_mtime - near)
        if away > 6 * 3600:
            continue
        try:
            r = read_result(f)
        except ET.ParseError:
            continue
        same = len({d["name"] for d in r["drivers"]} & names) / max(1, len(names))
        if r["race"] == (kind == "R") and same > 0.5 and (best is None or (same, -away) > best[0]):
            best = ((same, -away), f)
    return best and best[1]


def positions(replay, hz=5):
    with tempfile.NamedTemporaryFile(dir=Path.home() / ".cache") as t:
        subprocess.run([str(ROOT / "target/release/vcrdump"), str(replay), "--positions", t.name, str(hz)], check=True)
        b = open(t.name, "rb")
        head = json.loads(b.readline())
        return head, np.frombuffer(b.read(), "<f4").reshape(len(head["cars"]), head["n"], 3).astype(float)


class Nearest:
    """like scipy's cKDTree(points).query(p), for Blender's own Python, which has no scipy"""

    def __init__(self, pts):
        from mathutils.kdtree import KDTree
        pts = np.asarray(pts, float)
        self.dim, self.tree = pts.shape[1], KDTree(len(pts))
        for i, p in enumerate(pts.tolist()):
            self.tree.insert(p if self.dim == 3 else (*p, 0.0), i)
        self.tree.balance()

    def query(self, q):
        q = np.asarray(q, float)
        out = [self.tree.find(p if self.dim == 3 else (*p, 0.0)) if all(v == v for v in p) else (None, 0, math.inf) for p in q.tolist()]
        return np.array([o[2] for o in out]), np.array([o[1] for o in out], int)


def build(replay, result=None):
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = Nearest
    head, P = positions(replay)
    hz, t = head["hz"], head["start"] + np.arange(head["n"]) / head["hz"]
    m = re.search(r'"session"\s*:\s*"(\w)', head.get("event", ""))
    kind = m[1].upper() if m else "R"
    result = result or find_result({c["name"] for c in head["cars"]}, os.stat(replay).st_mtime, kind)
    if not result:
        raise SystemExit("The game has no result file for this session, so there is no timing for it.")
    R = read_result(result)
    if not R["race"]:
        return by_lap_time(head, R, t, result, kind)
    by = {d["name"]: d for d in R["drivers"]}
    cars = [(i, c, by[c["name"]]) for i, c in enumerate(head["cars"]) if c["name"] in by and by[c["name"]]["laps"]]
    # where cars are when a lap begins = the line
    pts = [P[i][int((et - t[0]) * hz)] for i, _c, d in cars for lap, et in d["laps"][1:] if t[0] < et < t[-1] - 1]
    pts = np.array([p for p in pts if np.isfinite(p).all()])
    if len(pts) < 5:
        raise SystemExit(f"{Path(result).name} doesn't fit this replay")
    line = np.median(pts, 0)
    # one clean racing lap: the fastest between two line crossings
    laps = [(b[1] - a[1], i, a[1], b[1]) for i, _c, d in cars for a, b in zip(d["laps"][1:], d["laps"][2:]) if t[0] < a[1] and b[1] < t[-1] and b[1] - a[1] > 20]
    ref = min(laps)
    k0, k1 = int((ref[2] - t[0]) * hz), int((ref[3] - t[0]) * hz)
    q = P[ref[1]][k0:k1 + 1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    L = s[-1]
    way = np.stack([np.interp(np.arange(0, L, 2.0), s, q[:, a]) for a in range(3)], 1)
    tree = cKDTree(way)
    print(f"{Path(result).name}: {R['venue']}, {len(cars)} cars, lap {L:.0f} m, line found from {len(pts)} crossings (within {np.median(np.linalg.norm(pts - line, axis=1)):.0f} m)")
    green = min(d["laps"][0][1] for _i, _c, d in cars)
    M, pit = [], []
    for i, _c, d in cars:
        p = np.where(np.isfinite(P[i]), P[i], 1e6)
        off, j = tree.query(p)
        x = j * 2.0 / L
        x[off > 1e4] = 0
        st = np.array([e for _n, e in d["laps"]])
        nm = np.array([n for n, _e in d["laps"]], float)
        k = np.searchsorted(st, t, "right") - 1
        lap = np.where(k >= 0, nm[np.clip(k, 0, None)], nm[0])
        since = np.where(k >= 0, t - st[np.clip(k, 0, None)], 1e9)
        until = np.where(k + 1 < len(st), st[np.clip(k + 1, None, len(st) - 1)] - t, 1e9)
        lap = lap - ((x > 0.9) & (since < np.where(k <= 0, 25, 4))) + ((x < 0.1) & (until < 4) & (k >= 0))
        lap = np.where(k < 0, nm[0] - (x > 0.5), lap)
        v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * hz
        pit.append((off > 9) & (v < 24) & ((x < 0.12) | (x > 0.88)) & (t > green + 60))
        g = lap + x
        g[~np.isfinite(P[i]).all(1)] = -1
        # a car's distance only grows (a spin or a tow back must not reorder the field)
        M.append(np.where(g < 0, -1, np.maximum.accumulate(np.where(t < green, -9, g))))
        M[-1] = np.where((t < green) & (g >= 0), g, M[-1])
    M, pit = np.array(M), np.array(pit)
    step = max(1, int(hz // 2))
    rows, order = [], np.argsort(-M, axis=0, kind="stable")

    def gap(a, b, f):
        """Seconds car b is behind car a: how long ago a was where b is now. Whole laps count as laps."""
        d = M[a, f] - M[b, f]
        if d <= 0:
            return 0.0, 0
        h = M[a, :f + 1]
        lo = max(0, int((green - t[0]) * hz))
        k = lo + np.searchsorted(h[lo:], M[b, f]) if f > lo else np.searchsorted(h, M[b, f])
        k = min(max(k, 1), f)
        w = 0 if h[k] <= h[k - 1] else (M[b, f] - h[k - 1]) / (h[k] - h[k - 1])
        return max(0.0, (f - (k - 1 + min(1, max(0, w)))) / hz), int(d)

    for f in range(0, len(t), step):
        if t[f] < green - 60:
            continue
        cur, ahead = [], None
        for r in order[:, f]:
            if M[r, f] < 0:
                continue
            g, gl = gap(order[0, f], r, f)
            n, nl = gap(ahead, r, f) if ahead is not None else (0.0, 0)
            cur.append([cars[r][1]["id"], round(float(g), 3), round(float(n), 3), int(M[r, f]), gl, nl, int(pit[r, f])])
            ahead = r
        rows.append([round(float(t[f]), 2), cur])
    info = {str(c["id"]): {"name": d["name"], "number": d["number"], "car": d["car"], "class": d["class"], "team": d["team"], "grid": d["grid"]} for _i, c, d in cars}
    return {"venue": R["venue"], "length": round(float(L)), "green": green, "race_seconds": 60 * R["minutes"], "race_laps": R["set_laps"], "cars": info, "rows": rows}


def by_lap_time(head, R, t, result, kind):
    """Practice and qualifying: the order is by best lap so far."""
    ids = {c["name"]: c["id"] for c in head["cars"]}
    cars = [(ids[d["name"]], d) for d in R["drivers"] if d["name"] in ids]
    first = min((e for _i, d in cars for _n, e in d["laps"]), default=t[0])
    rows = []
    for w in np.arange(t[0], t[-1], 0.5):
        cur = []
        for i, d in cars:
            done = [x for e, x in d["times"] if e <= w]
            cur.append([min(done) if done else 1e9, i, sum(1 for _n, e in d["laps"] if e <= w)])
        cur.sort()
        lead, prev, row = cur[0][0] if cur else 0, None, []
        for b, i, n in cur:
            ok = b < 1e9
            row.append([i, round(b - lead, 3) if ok else 0, round(b - prev, 3) if ok and prev else 0, n, 0, 0, 0, round(b, 3) if ok else 0])
            prev = b if ok else prev
        rows.append([round(float(w), 2), row])
    print(f"{Path(result).name}: {R['venue']}, {len(cars)} cars, {'qualifying' if kind == 'Q' else 'practice'}")
    info = {str(i): {k: d[k] for k in ("name", "number", "car", "class", "team", "grid")} for i, d in cars}
    return {"venue": R["venue"], "session": "QUALIFY1" if kind == "Q" else "PRACTICE1", "length": 0, "green": min(first, t[0]), "race_seconds": 60 * R["session_minutes"], "race_laps": 0,
            "cars": info, "rows": rows}


if __name__ == "__main__":
    out = build(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else None)
    json.dump(out, open(sys.argv[2], "w"), separators=(",", ":"))
    print(f"{len(out['rows'])} rows, {os.path.getsize(sys.argv[2]) // 1024} kB")
