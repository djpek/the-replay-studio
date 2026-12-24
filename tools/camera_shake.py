"""The shake of a camera bolted into a race car.

Measured on nine real onboards of a McLaren 720S GT3 Evo (Road America, Daytona, Road Atlanta, Indianapolis, Watkins Glen,
Detroit, Laguna Seca, Sebring): on the straights the picture swings +-2 to 3 px up and down (of 1080), +-4 to 6 at the
worst, faster than one exposure lasts. So it's hardly seen moving: every edge is there twice, and the two halves
shimmer from frame to frame. What's slower than the read-out of the sensor (kerbs) bends the picture instead."""
import numpy as np
READOUT = 0.018          # s from the first line to the last
EXPOSE = 0.0105         # s each line gathers light: about one swing of the engine
RATE = 6000


class Shake:
    def __init__(s, fps, rpm, thr, speed, kerb, strength=1.0, on_kerbs=1.0, seed=1):
        n = len(rpm)
        s.fps = fps
        T = np.arange(int((n / fps + 0.1) * RATE)) / RATE
        g = np.random.default_rng(seed)
        rpm, thr, speed, kerb = (np.interp(T * fps, np.arange(n), np.asarray(v, float)) for v in (rpm, thr, speed, kerb))
        ph = 2 * np.pi * np.cumsum(np.maximum(rpm, 900) / 60) / RATE

        def band(lo, hi):
            f = np.fft.rfftfreq(len(T), 1 / RATE)
            m = np.exp(-(np.log(np.maximum(f, 1) / np.sqrt(lo * hi)) / np.log(hi / lo) * 2) ** 2)
            x = np.fft.irfft(np.fft.rfft(g.normal(size=len(T))) * m, len(T))
            return x / x.std()
        eng = (0.5 + 0.5 * np.clip(rpm / 7200, 0, 1.1) ** 2) * (0.7 + 0.3 * thr)
        wob = np.clip(1 + 0.17 * band(1.5, 7), 0.4, 1.7)
        road = np.clip(speed / 60, 0, 1.3)
        ridge = 2 * np.pi * np.cumsum(speed / 0.45) / RATE            # a kerb's ridges, ~45 cm apart
        k = np.clip(kerb, 0, 1) * np.clip(speed / 35, 0.4, 1.4)

        def axis(e1, e2, r, kb):
            a, b, c = g.uniform(0, 6.28, 3)
            return (strength * (eng * wob * (e1 * np.sin(ph + a) + e2 * np.sin(2 * ph + b)) + r * road * band(80, 220))
                    + on_kerbs * kb * k * (0.6 * np.sin(ridge + c) + 0.35 * np.sin(2 * ridge + a) + 0.6 * band(50, 130)))
        # pixels of a 1080-line picture: sideways, up and down, and roll (at the picture's edge)
        s.x, s.y, s.r = axis(1.3, 0.6, 0.35, 3.2), axis(2.6, 0.9, 0.55, 4.6), axis(0.9, 0.35, 0.25, 2.2)

    def warp(s, a, i, steps=11):
        """a: rows x columns x 3, any kind of number. Line by line: every line was read (and lit) at its own moment."""
        h, w = a.shape[:2]
        k = h / 1080
        a = np.asarray(a, np.float32)
        out = np.zeros(a.shape, np.float32)
        Y, X = np.arange(h), np.arange(w)
        for e in np.linspace(0, EXPOSE, steps):
            t = (i / s.fps + Y / h * READOUT + e) * RATE
            x, y, r = (np.interp(t, np.arange(len(q)), q) * k for q in (s.x, s.y, s.r))
            sy = np.clip(Y + y, 0, h - 1.001)
            y0 = sy.astype(int)
            f = (sy - y0).astype(np.float32)[:, None, None]
            b = a[y0] * (1 - f) + a[y0 + 1] * f
            sx = x - r / (w / 2) * (Y - h / 2)                         # one step sideways for a whole line
            x0 = np.floor(sx).astype(int)
            g = (sx - x0).astype(np.float32)[:, None, None]
            c0 = np.clip(X[None] + x0[:, None], 0, w - 1)
            c1 = np.clip(c0 + 1, 0, w - 1)
            out += np.take_along_axis(b, c0[..., None], 1) * (1 - g) + np.take_along_axis(b, c1[..., None], 1) * g
        return out / steps
