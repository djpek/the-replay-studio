"""PNG copies of the LMU colour maps that only exist as DDS (BC7 and friends,
which Blender can't open), for the trackside props the render textures from
other builds (fill_untextured_props): trucks, cars, RVs, tents, trailers...

Writes models/lmu/tex_cache/<dds file stem>.png for every alb/alba/albr .dds
in models/lmu/texture_index.json (skips ones already converted).

python3 tools/dds_cache.py [name filter ...]
"""
import json, os, sys
import places
import numpy as np
import imagecodecs
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LMU = os.path.join(HERE, "..", "models", "lmu")
OUT = os.path.join(LMU, "tex_cache")


def cache_path(dds):
    return os.path.join(OUT, os.path.splitext(os.path.basename(dds))[0] + ".png")


def main():
    idx = places.load(os.path.join(LMU, "texture_index.json"))
    filt = [a.lower() for a in sys.argv[1:]]
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for fam, maps in idx.items():
        if filt and not any(f in fam for f in filt):
            continue
        for k in ("alb", "alba", "albr"):
            p = maps.get(k)
            if p and p.lower().endswith(".dds") and os.path.exists(p):
                todo.append(p)
    done = fail = skip = 0
    for p in sorted(set(todo)):
        out = cache_path(p)
        if os.path.exists(out):
            skip += 1
            continue
        try:
            a = imagecodecs.dds_decode(open(p, "rb").read())
            a = np.asarray(a)
            if a.ndim == 4:          # array/cube: first slice
                a = a[0]
            if a.dtype != np.uint8:
                a = (np.clip(a.astype(np.float32), 0, 1) * 255).astype(np.uint8) if a.dtype.kind == "f" else (a >> 8).astype(np.uint8)
            mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[a.shape[2] if a.ndim == 3 else 1]
            Image.fromarray(a if a.ndim == 3 else a, mode).save(out, optimize=False, compress_level=3)
            done += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print("fail", os.path.basename(p), e)
    print(f"converted {done}, already there {skip}, failed {fail} -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
