"""What hands, gloves, cloths and cables leave on Alcantara, made up anew for every render.

Under everything the nap lies in clouds, as on any piece of the real cloth: soft, uneven, some patches brushed over with a
clear edge. On top, only here and there, what ran against it. A grey picture, 1.2 m wide, that repeats without a seam.
Mid grey = untouched, lighter / darker = brushed towards / away from you. The same seed gives the same marks."""
import math
import random

import numpy as np

SIZE_MM = 1200.0


def marks(seed, n=2048):
    rnd = random.Random(seed)
    gen = np.random.default_rng(rnd.getrandbits(63))
    px = n / SIZE_MM
    img = np.full((n, n), 0.5, np.float32)
    U = rnd.uniform

    def stroke(x, y, ang, length, bend, width, shade, firm, fray=0.25):
        """x, y start (mm), direction, length, sideways bend, width, lightness, how firmly, how ragged it ends"""
        nl, nw = max(8, int(length * px * 1.7)), max(3, int(width * px * 1.8))
        t, w = np.linspace(0, 1, nl, dtype=np.float32), np.linspace(-1, 1, nw, dtype=np.float32)
        # an S or an arc: the bend at one third and at two thirds of the way needn't be the same
        b2 = bend * U(0.2, 1.2)
        side = 3 * (1 - t) ** 2 * t * bend + 3 * (1 - t) * t ** 2 * b2
        along = t * length
        dx, dy = np.gradient(along), np.gradient(side)
        d = np.hypot(dx, dy)
        press = 1 + 0.12 * np.sin(t * U(3, 9) + U(0, 6))            # wider where it's pressed harder
        off = w[None, :] * (width / 2) * press[:, None]
        a, s = along[:, None] - (dy / d)[:, None] * off, side[:, None] + (dx / d)[:, None] * off
        X = x + math.cos(ang) * a - math.sin(ang) * s
        Y = y + math.sin(ang) * a + math.cos(ang) * s
        # fibres side by side, each its own shade and length
        m = max(3, int(width / 0.9))
        walk = np.zeros(m)
        for i in range(1, m):
            walk[i] = 0.8 * walk[i - 1] + gen.normal(0, 0.025)
        ends = 1 - gen.random(m) ** 2 * fray
        starts = gen.random(m) * 0.05 + (1 - np.sqrt(np.clip(1 - np.linspace(-1, 1, m) ** 2, 0, 1))) * width * 0.5 / length
        fib = np.minimum((np.linspace(0, 1, nw) * m).astype(int), m - 1)
        up = np.clip((t[:, None] - starts[fib][None, :]) / 0.02, 0, 1)
        down = np.clip((ends[fib][None, :] - t[:, None]) / 0.2, 0, 1)
        cover = firm * up * down * (1 - 0.5 * np.abs(w[None, :]) ** 6)
        rim = (0.05 if shade > 0.5 else -0.05) * (np.abs(w) > 1 - 2.2 / m)
        value = np.broadcast_to(np.clip(shade + walk[fib] + rim, 0, 1).astype(np.float32), cover.shape)
        iy, ix = np.rint(Y * px).astype(int) % n, np.rint(X * px).astype(int) % n
        img[iy, ix] = img[iy, ix] * (1 - cover) + value * cover

    def shade(a):
        return 0.5 + (a if rnd.random() < 0.5 else -a)

    def cloud(waves, slope, lie=0.0, long=1.0):
        """Uneven at every size from 1/waves of the picture down; drawn out `long` times along `lie`."""
        f = np.fft.fftfreq(n, 1 / n)
        fy, fx = np.meshgrid(f, np.fft.rfftfreq(n, 1 / n), indexing="ij")
        u, v = fx * math.cos(lie) + fy * math.sin(lie), -fx * math.sin(lie) + fy * math.cos(lie)
        r = np.hypot(u * long, v)
        amp = np.where(r < waves, (r / waves) ** 2, (np.maximum(r, 1e-6) / waves) ** -slope)
        amp[0, 0] = 0
        spec = amp * np.exp(2j * np.pi * gen.random(r.shape))
        c = np.fft.irfft2(spec, s=(n, n)).astype(np.float32)
        return c / c.std()

    def pushed(a, by, much):
        """a with its shapes pulled about by two clouds: smeared edges, not round spots"""
        yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        return a[(yy + by[0] * much * px).astype(int) % n, (xx + by[1] * much * px).astype(int) % n]

    # every dash has had another life: fresh from the trimmer or three seasons old, wiped a lot or leant on a lot
    used = U(0.25, 0.8)
    many = lambda k: max(1, round(k * used * U(0.5, 1.6)))
    wipe_dir = U(-0.6, 0.6)                                         # whoever cleans it wipes the same way every time
    jobs = []
    for _ in range(many(14)):                                       # wiped down with a cloth, or the side of a hand
        jobs.append((U(0, 1200), U(0, 1200), wipe_dir + rnd.gauss(0, 0.25) + (math.pi if rnd.random() < 0.5 else 0),
                     U(250, 700), U(-130, 130), U(50, 100), shade(U(0.06, 0.16)), 0.8))
    late = []
    for _ in range(many(22)):                                       # fingers of one hand, dragged together
        x, y, a, ln, b, v = U(0, 1200), U(0, 1200), U(0, 2 * math.pi), U(50, 230), U(-45, 45), shade(U(0.12, 0.3))
        for f in range(rnd.choice((2, 3, 4, 4))):
            h = f * U(19, 23)
            late.append((x - math.sin(a) * h + U(-9, 9), y + math.cos(a) * h + U(-9, 9), a + f * U(0.0, 0.05), ln * U(0.7, 1.1),
                         b, U(11, 15), v + U(-0.03, 0.03), 0.8))
    for _ in range(many(30)):                                       # one finger
        late.append((U(0, 1200), U(0, 1200), U(0, 2 * math.pi), U(40, 270), U(-70, 70), U(10, 16), shade(U(0.14, 0.33)), 0.85))
    for _ in range(many(20)):                                       # a cable, a belt, a tool's edge
        late.append((U(0, 1200), U(0, 1200), U(0, 2 * math.pi), U(80, 450), U(-16, 16), U(2.5, 5), shade(U(0.2, 0.36)), 0.8, 0.15))
    for _ in range(many(3)):                                        # a sleeve or a glove, set down and pulled off
        jobs.append((U(0, 1200), U(0, 1200), U(0, 2 * math.pi), U(90, 200), U(-30, 30), U(60, 85), shade(U(0.1, 0.2)), 0.7, 0.6))
    rnd.shuffle(jobs)
    # some hands were there before the last wipe, most after
    cut = int(len(late) * U(0.1, 0.35))
    rnd.shuffle(late)
    for j in late[:cut] + jobs + late[cut:]:
        stroke(*j)
    # the clouds of the nap: broad ones, smaller ones, all lying a little along the way it's wiped
    pull = (cloud(9, 1.6), cloud(9, 1.6))
    fuzz = (gen.normal(0, 1, (n, n)).astype(np.float32), gen.normal(0, 1, (n, n)).astype(np.float32))
    broad = pushed(cloud(U(3, 6), 1.45, wipe_dir, U(1.1, 1.7)), pull, 4)
    fine = pushed(cloud(U(18, 30), 1.35, wipe_dir + U(-0.5, 0.5), U(1.0, 1.6)), pull, 2)
    strokes = pushed(img - 0.5, pull, 1.5) * U(0.35, 0.6)
    img = 0.5 + U(0.05, 0.075) * broad + U(0.035, 0.05) * fine
    # patches where it was pushed over: the edge a few fibres wide, the inside mottled
    for sign, share in ((-1, U(1.0, 1.7)), (1, U(1.5, 2.2))):
        p = pushed(cloud(U(7, 14), 1.8, U(0, 3), U(1.0, 1.8)), pull, 4) + 0.3 * fine
        img += sign * U(0.05, 0.1) * np.clip((p - share) / 0.3, 0, 1) * np.clip(1 - (p - share) / 2.6, 0.35, 1)
    img = img + strokes * np.clip(1 + 0.5 * fine, 0.1, 1.7)      # a stroke catches unevenly too
    img = pushed(img, fuzz, 0.9).astype(np.float32)              # every edge ends in single fibres
    # as soft as fibres are (three small steps of a blur that goes round the edge)
    for _ in range(2):
        for ax in (0, 1):
            img = 0.25 * np.roll(img, 1, ax) + 0.5 * img + 0.25 * np.roll(img, -1, ax)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    import sys
    from PIL import Image
    for s in sys.argv[1:] or ["1"]:
        Image.fromarray(marks(int(s))).save(f"alcantara_{s}.png")
