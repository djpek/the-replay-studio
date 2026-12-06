#!/usr/bin/env python3
"""Draw transparent screen-space telemetry HUD frames for a Blender render.

Broadcast-style panel (bottom right): shift-light RPM bar, big gear and
speed, throttle / brake bars, a steering wheel that turns, lap and lap time.
Semi-transparent so the shot shows through.

  telemetry_frames.py shot.json out_dir        -> out_dir/hud_00000.png ...
"""
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

WHITE = (245, 248, 252, 255)
DIM = (170, 182, 196, 255)
GREEN = (60, 214, 120, 255)
AMBER = (255, 190, 40, 255)
RED = (242, 64, 64, 255)
BLUE = (70, 170, 255, 255)
OFF = (255, 255, 255, 38)


def smooth(vals, k):
    """Light exponential smoothing so numbers don't jitter frame to frame."""
    out, cur = [], None
    for v in vals:
        cur = v if cur is None else cur + (v - cur) * k
        out.append(cur)
    return out


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def main():
    shot_path, out_dir = sys.argv[1:3]
    with open(shot_path) as f:
        shot = json.load(f)
    frames = shot.get("telemetry_hud") or []
    if not frames:
        return
    s = max(0.5, shot["width"] / 1920.0)
    W, H = int(560 * s), int(214 * s)
    fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../crates/studio/fonts/Oxanium.ttf")
    f_gear = font(fp, int(104 * s))
    f_speed = font(fp, int(62 * s))
    f_mid = font(fp, int(24 * s))
    f_small = font(fp, int(17 * s))
    redline = max(6000.0, max(float(r[1]) for r in frames) * 1.01)
    speed_s = smooth([float(r[0]) for r in frames], 0.5)
    thr_s = smooth([float(r[3]) for r in frames], 0.6)
    brk_s = smooth([float(r[4]) for r in frames], 0.6)
    steer_s = smooth([float(r[5]) for r in frames], 0.5)
    os.makedirs(out_dir, exist_ok=True)
    pad = 18 * s
    lw = max(2, int(4 * s))
    for i, row in enumerate(frames):
        _, rpm, gear, _, _, _, lap, lap_time = row
        speed, thr, brk = speed_s[i], thr_s[i], brk_s[i]
        steer = max(-100.0, min(100.0, steer_s[i]))
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(18 * s), fill=(8, 12, 18, 178),
                            outline=(255, 255, 255, 46), width=max(1, int(1.5 * s)))
        # shift lights: 20 segments, green -> amber -> red, all blue at the limiter
        n = 20
        frac = max(0.0, min(1.0, float(rpm) / redline))
        lit = int(round(frac * n))
        seg_w = (W - 2 * pad - (n - 1) * 3 * s) / n
        flash = frac > 0.97
        for k in range(n):
            x0 = pad + k * (seg_w + 3 * s)
            if flash:
                col = BLUE
            elif k < lit:
                col = GREEN if k < n * 0.6 else AMBER if k < n * 0.85 else RED
            else:
                col = OFF
            d.rounded_rectangle((x0, pad, x0 + seg_w, pad + 10 * s), radius=int(3 * s), fill=col)
        top = pad + 22 * s
        # gear (big, left)
        g = "N" if gear <= 0 else str(int(gear))
        gx, gw = pad, 104 * s
        d.rounded_rectangle((gx, top, gx + gw, top + 132 * s), radius=int(12 * s), fill=(255, 255, 255, 20))
        d.text((gx + gw / 2, top + 54 * s), g, font=f_gear, fill=RED if flash else WHITE, anchor="mm")
        d.text((gx + gw / 2, top + 118 * s), "GEAR", font=f_small, fill=DIM, anchor="mm")
        # speed + rpm (middle)
        mx = gx + gw + 22 * s
        d.text((mx, top + 2 * s), f"{speed:3.0f}", font=f_speed, fill=WHITE)
        d.text((mx + 4 * s, top + 74 * s), "KM/H", font=f_small, fill=DIM)
        d.text((mx, top + 98 * s), f"{float(rpm):,.0f}", font=f_mid, fill=WHITE)
        d.text((mx + 86 * s, top + 103 * s), "RPM", font=f_small, fill=DIM)
        # throttle / brake: vertical bars (right)
        bh = 116 * s
        for j, (lab, val, col) in enumerate((("BRK", brk, RED), ("THR", thr, GREEN))):
            bx = W - pad - (2 - j) * 38 * s + 12 * s
            d.rounded_rectangle((bx, top, bx + 22 * s, top + bh), radius=int(5 * s), fill=OFF)
            v = max(0.0, min(100.0, float(val))) / 100.0
            if v > 0.005:
                d.rounded_rectangle((bx, top + bh * (1 - v), bx + 22 * s, top + bh), radius=int(5 * s), fill=col)
            d.text((bx + 11 * s, top + bh + 14 * s), lab, font=f_small, fill=DIM, anchor="mm")
        # steering wheel (turns with the input, +-100 % = +-180 deg) + lap / time
        cx, cy, r = W - pad - 2 * 38 * s - 52 * s, top + 44 * s, 32 * s
        ang = math.radians(steer * 1.8)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE, width=max(2, int(5 * s)))
        for a in (-math.pi / 2, math.pi / 2, math.pi):  # left, right and bottom spokes
            aa = a + ang
            d.line((cx, cy, cx + r * math.sin(aa), cy - r * math.cos(aa)), fill=WHITE, width=lw)
        d.line((cx + (r - 6 * s) * math.sin(ang), cy - (r - 6 * s) * math.cos(ang),
                cx + (r + 2 * s) * math.sin(ang), cy - (r + 2 * s) * math.cos(ang)), fill=AMBER, width=max(3, int(6 * s)))
        d.ellipse((cx - 8 * s, cy - 8 * s, cx + 8 * s, cy + 8 * s), fill=WHITE)
        mins, secs = divmod(max(0.0, float(lap_time)), 60.0)
        d.text((cx, top + 96 * s), f"LAP {int(lap)}", font=f_small, fill=DIM, anchor="mm")
        d.text((cx, top + 120 * s), f"{int(mins)}:{secs:06.3f}", font=f_mid, fill=WHITE, anchor="mm")
        im.save(os.path.join(out_dir, f"hud_{i:05d}.png"))


if __name__ == "__main__":
    main()
