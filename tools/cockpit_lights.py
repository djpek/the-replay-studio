#!/usr/bin/env python3
"""LMU's night cockpit lights: every car material carries a CockpitLight block
(colour, intensity, position in car space, range). Collect the active ones per
base model -> models/lmu/cockpit_lights.json  {"<car>__<gen>": [light, ...]}."""
import glob, json, os
import places
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VEH = os.path.join(places.assets(), "batch_output/Vehicles")
out = {}
for f in sorted(glob.glob(os.path.join(VEH, "*", "Base", "*", "base_plan.json"))):
    car = f.split(os.sep)[-4]; gen = f.split(os.sep)[-2]
    plan = json.load(open(f))
    seen = {}
    for m in plan.get("materials", {}).values():
        cl = ((m.get("params") or {}).get("cbParameters") or {}).get("CockpitLight")
        if not cl or float(cl.get("Intensity", 0)) <= 0:
            continue
        c = cl.get("Colour", [1, 1, 1, 1])
        key = (round(c[0], 3), round(c[1], 3), round(c[2], 3), round(float(cl["Intensity"]), 2),
               round(cl.get("PositionX", 0), 3), round(cl.get("PositionY", 0), 3), round(cl.get("PositionZ", 0), 3),
               round(cl.get("Range", 1), 3))
        seen[key] = seen.get(key, 0) + 1
    lights = [{"color": list(k[:3]), "intensity": k[3], "pos": list(k[4:7]), "range": k[7], "materials": n}
              for k, n in sorted(seen.items(), key=lambda kv: -kv[1])]
    if lights:
        out[f"{car}__{gen}"] = lights
json.dump(out, open(os.path.join(ROOT, "models", "lmu", "cockpit_lights.json"), "w"), indent=1)
print(f"{len(out)} base models with cockpit lights")
for k, v in out.items():
    print(" ", k, [(l["color"], l["intensity"], l["pos"], l["range"]) for l in v[:2]])
