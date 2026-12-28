#!/usr/bin/env python3
"""Per car model: how far its tyres reach below the model origin (the game's
road-level reference), from the tyre meshes in the base .glb. The studio
lowers each car by its ride height; tyres modelled a few cm below the origin
(static squash) then sank into the road. Writes models/lmu/wheel_bottom.json
{car folder: metres (negative = below origin)}."""
import json, os, struct
import places
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
idx = places.load(os.path.join(REPO, "models/lmu/index.json"))["vehicles"]
out = {}
for v in idx.values():
    car = v["car"]
    if car in out or not os.path.exists(v["base_glb"]):
        continue
    with open(v["base_glb"], "rb") as f:
        head = f.read(20)
        n = struct.unpack_from("<I", head, 12)[0]
        j = json.loads(f.read(n))
    bottoms = []
    for nd in j["nodes"]:
        name = nd.get("name", "").upper()
        if not nd.get("extras", {}).get("lmu_wheel") or "mesh" not in nd:
            continue
        if not ("TIRE" in name or "TYRE" in name):
            continue
        a = j["accessors"][j["meshes"][nd["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        ty = nd.get("translation", [0, 0, 0])[1]
        bottoms.append(ty + a["min"][1])
    if bottoms:
        out[car] = round(min(bottoms), 3)
json.dump(out, open(os.path.join(REPO, "models/lmu/wheel_bottom.json"), "w"), indent=1)
for k, b in sorted(out.items()):
    print(f"{k:34} {b:+.3f}")
