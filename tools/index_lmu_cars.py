#!/usr/bin/env python3
"""Index extracted LMU car liveries: one JSON line per .veh with its GLB.

usage: index_lmu_cars.py <Vehicles dir> > models/lmu_cars.json
"""
import json
import os
import re
import sys

root = sys.argv[1]
out = []
for car in sorted(os.listdir(root)):
    cdir = os.path.join(root, car)
    glbs = {}
    gd = os.path.join(cdir, "GLB")
    if os.path.isdir(gd):
        for f in os.listdir(gd):
            if f.lower().endswith(".glb"):
                glbs[os.path.splitext(f)[0].lower()] = os.path.join(gd, f)
    for dp, _, fs in os.walk(os.path.join(cdir, "Extracted")):
        for f in fs:
            if not f.lower().endswith(".veh"):
                continue
            stem = os.path.splitext(f)[0]
            text = open(os.path.join(dp, f), errors="replace").read()

            def kv(k):
                m = re.search(rf'^\s*{k}\s*=\s*"?([^"\r\n/]*)', text, re.M | re.I)
                return m.group(1).strip() if m else ""

            out.append({
                "car": car, "veh": stem, "glb": glbs.get(stem.lower()),
                "number": kv("Number"), "team": kv("Team"), "desc": kv("Description"),
                "classes": kv("Classes"), "livery": kv("DefaultLivery"),
            })
json.dump(out, sys.stdout, indent=0)
print(f"{len(out)} liveries, {sum(1 for o in out if o['glb'])} with a GLB", file=sys.stderr)
