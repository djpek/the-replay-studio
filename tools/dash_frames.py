#!/usr/bin/env python3
"""Draw dash frames: python3 dash_frames.py dash.json out_dir
dash.json = {"key": <layout key>, "frames": [{field: [text, [r,g,b]]}, ...]} (from the
studio export). Same layout / font / digit-height sizing as the live studio dash."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont


def render_dash_frames(dash, d):
    """Draw the dash values (exported per frame by the studio) onto the game's
    screen background, same layout / font / sizing as the live studio dash."""
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    layout = json.load(open(os.path.join(repo, "tools", "dash_layouts.json")))[dash["key"]]
    bg = Image.open(os.path.join(repo, "models", "lmu", "dash", dash["key"] + ".png")).convert("RGB")
    font_path = os.path.join(repo, "crates", "studio", "fonts", "Oxanium.ttf")
    fonts = {}

    def font(h):
        k = round(h * 4)
        if k not in fonts:
            probe = ImageFont.truetype(font_path, 100)
            try:
                probe.set_variation_by_axes([650])
            except Exception:
                pass
            b = probe.getbbox("0", anchor="ls")
            dh = max(1, b[3] - b[1])
            f = ImageFont.truetype(font_path, max(4, int(round(100 * h / dh))))
            try:
                f.set_variation_by_axes([650])
            except Exception:
                pass
            fonts[k] = f
        return fonts[k]

    os.makedirs(d, exist_ok=True)
    for i, vals in enumerate(dash["frames"]):
        im = bg.copy()
        dr = ImageDraw.Draw(im)
        for f in layout["fields"]:
            v = vals.get(f["k"])
            if not v:
                continue
            text, rgb = v
            c = f.get("c", "")
            if len(c) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in c):
                rgb = [int(c[j:j + 2], 16) for j in (0, 2, 4)]
            anchor = {"l": "ls", "r": "rs"}.get(f.get("a", "c"), "ms")
            dr.text((f["x"], f["y"] + f["h"] / 2), text, font=font(f["h"]), fill=tuple(rgb), anchor=anchor)
        im.save(os.path.join(d, f"{i + 1:04d}.png"))
    return d



if __name__ == "__main__":
    render_dash_frames(json.load(open(sys.argv[1])), sys.argv[2])
    print("dash frames ->", sys.argv[2])
