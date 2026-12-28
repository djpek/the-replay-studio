#!/usr/bin/env python3
"""Convert the game's cloud sprites (BC7 .DDS, offline_Sky_nolimit) to PNGs
Blender can read, into models/clouds/.

Each cloud has three textures (six-way lighting, like the game's sky shader):
  <name>_cloud_ov : G = opacity
  <name>_tlr_ov   : R/G/B = light from the top / left / right
  <name>_bbf_ov   : R/G/B = light from the bottom / back / front
"""
import os
import sys

from PIL import Image

import places

SRC = os.path.join(
    places.assets(), "analysis/sky_audit_2026-11-26/core_all_runtime_capture_2026-11-26/offline_Sky_nolimit")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "clouds")
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 1024


def main():
    os.makedirs(OUT, exist_ok=True)
    names = sorted({f[: -len("_cloud_ov.DDS")] for f in os.listdir(SRC) if f.endswith("_cloud_ov.DDS")})
    for n in names:
        for kind in ("cloud_ov", "tlr_ov", "bbf_ov"):
            src = os.path.join(SRC, f"{n}_{kind}.DDS")
            dst = os.path.join(OUT, f"{n}_{kind}.png")
            if not os.path.exists(src) or os.path.exists(dst):
                continue
            im = Image.open(src).convert("RGB")
            if im.width > SIZE:
                im = im.resize((SIZE, SIZE), Image.LANCZOS)
            im.save(dst)
        print(n)


if __name__ == "__main__":
    main()
