"""The game's trackside TV cameras for the studio: models/lmu/track_cams.json from every layout's .cam file.

  python3 track_cams.py [FOLDER with <Location>/<layout>/*.cam]

Groups (as in the game): 1-4 = the four TV camera sets you switch between, 5 = the moving "drone" shots.
World positions are turned into the studio's axes: x -> -x, height -> -height, z -> z.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "lmu-analysis/track_cams"
OUT = HERE / "models/lmu/track_cams.json"


def parse(path):
    cams, cur = [], None
    for ln in open(path, encoding="latin-1"):
        m = re.match(r"^(\w+)=(\S+)\s*$", ln)
        if m:
            cur = {"kind": m[1], "name": m[2], "act": [], "ctrl": []}
            cams.append(cur)
            continue
        m = re.match(r"^\s+(\w+)=\(?([^()]*)\)?\s*$", ln)
        if not m or cur is None:
            continue
        try:
            v = [float(x) for x in m[2].strip('"\n ').split(",")]
        except ValueError:
            continue
        if m[1] == "ActivationLocation":
            cur["act"].append(v + [10.0])
        elif m[1] == "ActivationRadius" and cur["act"]:
            cur["act"][-1][3] = abs(v[0])          # (one Bahrain spot says -13)
        elif m[1] == "ControlPoint":
            cur["ctrl"].append(v)
        else:
            cur[m[1]] = v
    return cams


def pt(v):
    return [round(-v[0], 2), round(-v[1], 2), round(v[2], 2)]


def heading(o):
    """Look direction of a fixed camera (studio axes) from its pitch / yaw."""
    p, y = o[0], o[1]
    return [round(float(c), 4) for c in (np.sin(y) * np.cos(p) * SX, np.sin(p) * SP, np.cos(y) * np.cos(p) * SZ)]


def fit_axes(cams):
    """Which way the file's angles turn: fixed cameras must look at where they are switched on."""
    global SX, SZ, SP
    best = None
    for sx in (1, -1):
        for sz in (1, -1):
            for sp in (1, -1):
                SX, SZ, SP = sx, sz, sp
                c = []
                for x in cams:
                    if x["act"] and "Orientation" in x:
                        a = np.mean([pt(q) for q in x["act"]], 0) - pt(x["Position"])
                        n = np.linalg.norm(a)
                        if n > 20:
                            c.append(float(np.dot(a / n, heading(x["Orientation"]))))
                s = np.median(c)
                if best is None or s > best[0]:
                    best = (s, sx, sz, sp, len(c))
    _s, SX, SZ, SP, _n = best
    return best


def main():
    files = sorted(SRC.glob("*/*/*.cam"))
    every = {f: [c for c in parse(f) if c["kind"] in ("TrackingCam", "StaticCam") and "Position" in c] for f in files if "howroom" not in str(f)}
    print("look axes:", fit_axes([c for v in every.values() for c in v if c["kind"] == "StaticCam"]))
    out = {}
    for f, cams in every.items():
        rows = []
        for c in cams:
            g = int(c.get("Groups", [0])[0])
            if not c["act"] or not g & 31:
                continue
            r = {"n": c["name"], "g": g & 31, "p": pt(c["Position"]), "fov": round(c["Fov"][1], 2), "min": round(c.get("MinimumFOV", [1])[0], 2),
                 "act": [pt(a) + [a[3]] for a in c["act"]]}
            if c["kind"] == "StaticCam":
                r["dir"] = heading(c["Orientation"])
            else:
                r["rate"] = round(abs(c.get("TrackingRate", [20])[0]), 1)
                r["off"] = [round(v, 2) for v in c.get("PositionOffset", [0, 0, 0])]
                if c["ctrl"] and c.get("MovementRate", [0])[0] > 0:
                    r["mv"] = round(c["MovementRate"][0], 2)
                    r["way"] = [pt(q) for q in c["ctrl"]]
            rows.append(r)
        n = [sum(1 for r in rows if r["g"] >> k & 1) for k in range(5)]
        print(f"{f.stem:28s} TV 1-4: {n[:4]}  drone: {n[4]}")
        out[f.stem] = {"location": f.parts[-3], "layout": f.parts[-2], "cams": rows}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(OUT, OUT.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
