#!/bin/bash
# Render a top-down alignment check and tile it into one image.
#   tools/overlay_pair.sh track.glb "params" out.png a.csv [b.csv ...]
set -e
cd "$(dirname "$0")/.."
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
glb="$1"; params="$2"; out="$3"; shift 3
systemd-run --user --scope --quiet -p MemoryMax=30G \
    blender -b --factory-startup --python tools/track_overlay.py -- "$glb" "$params" /tmp/_ov.png "$@" >/tmp/_ov.log 2>&1
python3 - "$out" "$params" <<'EOF'
import sys
from PIL import Image, ImageDraw
t = [Image.open(f"/tmp/overlay_{i}.png").convert("RGB") for i in range(7)]
w, h = t[1].size
big = t[0].resize((w * 2, h * 2))
sheet = Image.new("RGB", (w * 4, h * 3), (20, 20, 20))
sheet.paste(big, (0, 0))
for i, im in enumerate(t[1:]):
    x, y = [(2, 0), (3, 0), (2, 1), (3, 1), (0, 2), (1, 2)][i]
    sheet.paste(im, (x * w, y * h))
ImageDraw.Draw(sheet).text((10, h * 3 - 20), sys.argv[2], fill=(255, 255, 0))
sheet.save(sys.argv[1])
EOF
echo "wrote $out"
