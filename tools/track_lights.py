#!/usr/bin/env python3
"""Night lights of every LMU track, from the layout .scn files (Light= blocks:
Type=Omni Pos=(x,y,z) Range=(near,far) Intensity=(i) Color=(r,g,b)).

Writes models/lmu/track_lights.json: {location: [[x, y, z, range, intensity,
r, g, b], ...]} in the game's (replay) coordinates, all layouts of a location
merged (shared lights only once)."""
import glob
import json
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOC = os.path.expanduser("~/lmu-analysis/batch_output/Locations")
NUM = r"(-?[\d.]+)"
PAT = re.compile(r"^Light=(\S+)\s*\{([^}]*)\}", re.M)


def parse(text):
    out = []
    for name, body in PAT.findall(text):
        if "Active=False" in body:
            continue
        pos = re.search(r"Pos=\(\s*%s,\s*%s,\s*%s\)" % (NUM, NUM, NUM), body)
        rng = re.search(r"Range=\(\s*%s,\s*%s\)" % (NUM, NUM), body)
        inten = re.search(r"Intensity=\(\s*%s\)" % NUM, body)
        col = re.search(r"Color=\(\s*(\d+),\s*(\d+),\s*(\d+)\)", body)
        if not pos:
            continue
        x, y, z = (float(v) for v in pos.groups())
        out.append([round(x, 2), round(y, 2), round(z, 2),
                    float(rng.group(2)) if rng else 50.0,
                    float(inten.group(1)) if inten else 1.0,
                    *([int(v) for v in col.groups()] if col else [255, 255, 255])])
    return out


def main():
    res = {}
    for d in sorted(glob.glob(os.path.join(LOC, "*"))):
        loc = os.path.basename(d)
        seen, lights = set(), []
        for f in glob.glob(os.path.join(d, "**", "*.scn"), recursive=True):
            for l in parse(open(f, errors="ignore").read()):
                k = (round(l[0]), round(l[1]), round(l[2]))
                if k not in seen:
                    seen.add(k)
                    lights.append(l)
        if lights:
            res[loc] = lights
    out = os.path.join(ROOT, "models", "lmu", "track_lights.json")
    json.dump(res, open(out, "w"))
    for k, v in res.items():
        print(f"{k:22s} {len(v)} lights")


if __name__ == "__main__":
    main()
