#!/usr/bin/env python3
"""Extract the dash-screen background textures named in tools/dash_layouts.json
from the car models (models/lmu/bases/*.lite.glb) to models/lmu/dash/<MATERIAL>.png
(the studio and Blender draw live values on top of these)."""
import glob, io, json, os, struct
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
lay = {k for k in json.load(open(os.path.join(ROOT, "tools", "dash_layouts.json"))) if not k.startswith("_")}
out = os.path.join(ROOT, "models", "lmu", "dash")
os.makedirs(out, exist_ok=True)
done = set()
for f in sorted(glob.glob(os.path.join(ROOT, "models", "lmu", "bases", "*.lite.glb"))):
    b = open(f, "rb").read()
    l = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20:20 + l])
    binoff = 20 + l + 8
    for m in g.get("materials", []):
        if m["name"] not in lay or m["name"] in done:
            continue
        bt = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if not bt:
            continue
        im = g["images"][g["textures"][bt["index"]]["source"]]
        bv = g["bufferViews"][im["bufferView"]]
        o = binoff + bv.get("byteOffset", 0)
        src = Image.open(io.BytesIO(b[o:o + bv["byteLength"]])).convert("RGBA")
        flat = Image.new("RGBA", src.size, (0, 0, 0, 255))
        flat.alpha_composite(src)
        flat.convert("RGB").save(os.path.join(out, m["name"] + ".png"))
        done.add(m["name"])
        print(m["name"], "<-", os.path.basename(f))
missing = lay - done
if missing:
    print("no texture found for:", sorted(missing))
