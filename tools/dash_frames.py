#!/usr/bin/env python3
"""Draw dash frames: python3 dash_frames.py dash.json out_dir
dash.json = {"key": <layout key>, "frames": [{field: [text, [r,g,b]]}, ...]} (from the
studio export; "#name" entries are fractions for bars). Same layout rules, font and
digit-height sizing as the live studio dash (crates/studio/src/dash_hud.rs)."""
import json, multiprocessing, os, sys
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HEXCH = set("0123456789abcdefABCDEF")


def hexcol(c):
    if isinstance(c, str) and len(c) == 6 and all(ch in HEXCH for ch in c):
        return tuple(int(c[j:j + 2], 16) for j in (0, 2, 4))
    return None


class Fonts:
    def __init__(self, path):
        self.path, self.cache = path, {}

    def _font(self, size):
        f = ImageFont.truetype(self.path, size)
        try:
            f.set_variation_by_axes([650])
        except Exception:
            pass
        return f

    def __call__(self, h):
        k = round(h * 4)
        if k not in self.cache:
            b = self._font(100).getbbox("0", anchor="ls")
            dh = max(1, b[3] - b[1])
            self.cache[k] = self._font(max(4, int(round(100 * h / dh))))
        return self.cache[k]


def frac(vals, key):
    v = vals.get("#" + key)
    try:
        return float(v[0]) if v else 0.0
    except Exception:
        return 0.0


def beyond(r, f, vertical):
    f = max(0.0, min(1.0, f))
    if vertical:
        y = r[3] - (r[3] - r[1]) * f
        return [r[0], y, r[2], r[3]], [r[0], r[1], r[2], y]
    x = r[0] + (r[2] - r[0]) * f
    return [r[0], r[1], x, r[3]], [x, r[1], r[2], r[3]]


def darken(im, r, k):
    box = tuple(int(round(v)) for v in r)
    if box[2] <= box[0] or box[3] <= box[1]:
        return
    reg = im.crop(box).point(lambda p: int(p * k))
    im.paste(reg, box)


def shift_col(i, n):
    p = i / max(1, n)
    return (40, 220, 60) if p < 0.4 else (255, 200, 30) if p < 0.75 else (255, 40, 40)


def blackout(im, layout):
    r = layout.get("screen")
    if not r:
        return im
    out = Image.new("RGB", im.size, (6, 7, 9))
    box = tuple(int(v) for v in r)
    out.paste(im.crop(box), box[:2])
    return out


def draw_frame(bg, layout, vals, font):
    im = bg.copy()
    dr = ImageDraw.Draw(im)
    for f in layout["fields"]:
        vertical = f.get("dir") == "v"
        if f.get("shift"):
            rpm = frac(vals, "rpm")
            segs = f["shift"]
            n = len(segs)
            for i, r in enumerate(segs):
                lit = rpm >= 0.6 + 0.36 * i / (max(n, 2) - 1)
                if f.get("mode") == "dim":
                    if not lit:
                        darken(im, r, 0.18)
                elif lit:
                    dr.rectangle([r[0], r[1], r[2] - 1, r[3] - 1],
                                 fill=(40, 120, 255) if rpm > 0.97 else shift_col(i, n))
            continue
        if f.get("bar") and f.get("rect"):
            key, r = f["bar"], f["rect"]
            v = frac(vals, key)
            c = hexcol(f.get("c"))
            if c is None:
                c = ((255, 50, 40) if v > 0.92 else (255, 200, 30) if v > 0.8 else (60, 220, 90)) if key == "rpm" \
                    else (235, 235, 235)
            on, _ = beyond(r, v, vertical)
            if on[2] > on[0] and on[3] > on[1]:
                dr.rectangle([on[0], on[1], on[2] - 1, on[3] - 1], fill=c)
            continue
        if f.get("dim") and f.get("rect"):
            _, off = beyond(f["rect"], frac(vals, f["dim"]), vertical)
            darken(im, off, 0.22)
            continue
        if f.get("when") and f.get("rect"):
            if frac(vals, f["when"]) < 0.5:
                darken(im, f["rect"], 0.15)
            continue
        k = f.get("k", "")
        if k.startswith("="):
            text, rgb = k[1:], (150, 150, 150)
        else:
            v = vals.get(k)
            if not v:
                continue
            text, rgb = v[0], tuple(v[1])
        rgb = hexcol(f.get("c")) or rgb
        anchor = {"l": "ls", "r": "rs"}.get(f.get("a", "c"), "ms")
        dr.text((f["x"], f["y"] + f["h"] / 2), text, font=font(f["h"]), fill=rgb, anchor=anchor)
    return im


def render_dash_frames(dash, d, repo=REPO):
    layout = json.load(open(os.path.join(repo, "tools", "dash_layouts.json")))[dash["key"]]
    bg = Image.open(os.path.join(repo, "models", "lmu", "dash", dash["key"] + ".png")).convert("RGB")
    bg = blackout(bg, layout)
    font = Fonts(os.path.join(repo, "crates", "studio", "fonts", "Oxanium.ttf"))
    os.makedirs(d, exist_ok=True)
    global _JOB
    _JOB = (bg, layout, font, d, dash["frames"])
    n = len(dash["frames"])
    if n < 200:
        for i in range(n):
            _draw_one(i)
    else:
        # (forked workers share the frame list, nothing is copied)
        with multiprocessing.get_context("fork").Pool(max(2, (os.cpu_count() or 4) - 2)) as pool:
            pool.map(_draw_one, range(n), chunksize=32)
    return d


def _draw_one(i):
    bg, layout, font, d, frames = _JOB
    draw_frame(bg, layout, frames[i], font).save(os.path.join(d, f"{i + 1:04d}.png"))


if __name__ == "__main__":
    render_dash_frames(json.load(open(sys.argv[1])), sys.argv[2])
    print("dash frames ->", sys.argv[2])
