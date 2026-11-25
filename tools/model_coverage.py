#!/usr/bin/env python3
"""Which replay vehicles get a model from models/cars.txt (same rule as the
studio: first pattern contained in the upper-cased vehicle string).

usage: model_coverage.py [replay.Vcr ...]   (default: all replays)
"""
import glob
import os
import re
import subprocess
import sys
from collections import Counter

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(here)
pats = []
for line in open(os.path.join(repo, "models", "cars.txt")):
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    pat, rest = line.split("=", 1)
    pats.append((pat.strip().upper(), rest.split("|")[0].strip()))

files = sys.argv[1:] or glob.glob(os.path.expanduser(
    "~/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/Replays/*.Vcr"))
hit, miss = Counter(), Counter()
for f in files:
    out = subprocess.run([os.path.join(repo, "target/release/vcrdump"), f], capture_output=True, text=True).stdout
    for line in out.splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+#\S+\s+(.*?)\s{2,}(.*?)\s{2,}(\S+)\s+samples", line)
        if not m:
            continue
        team, veh = m.group(2), m.group(3)
        model = next((file for p, file in pats if p in veh.upper()), None)
        key = re.sub(r"[0-9A-F]{6,}$", "", veh)  # drop the per-livery hash
        if model and model != "-":
            hit[(key, model)] += 1
        else:
            miss[(key, team)] += 1
print(f"matched {sum(hit.values())}, unmatched {sum(miss.values())}")
print("\nUNMATCHED (vehicle prefix, team, count):")
for (k, t), n in miss.most_common(80):
    print(f"  {n:4}  {k:28} {t}")
print("\nMATCHED:")
for (k, mdl), n in hit.most_common(40):
    print(f"  {n:4}  {k:28} {mdl}")
