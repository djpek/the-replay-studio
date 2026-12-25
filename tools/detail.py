"""detail.py: the small things on a GT3's frame (chassis.py): brackets, bolts, stiffening plates, tow eyes, and the engine's and gearbox's
own fittings. Seen once panels are off."""
import math
import numpy as np
from chassis import EYE, LR, _bolts


def brackets(B, hubs, xi):
    """what the arms are bolted to: two tabs with a bolt through them, a rod end in between, and the arms' adjusters"""
    for h in hubs:
        s, front = 1 if h[0] > 0 else -1, h[1] < 0
        at = ("front " if front else "rear ") + LR[s]
        x = xi[-1 if front else 1]
        B.part("Arm brackets " + at)
        for zi, dy in ((h[2] + .10, .15), (h[2] - .10, .19)):
            for d in (-dy, dy):
                q = np.array([s * x, h[1] + d, zi])
                for e in (-1, 1):
                    B.slab(q + [-s * .012, 0, e * .020], (.062, .046, .005), EYE, B.steel)
                B.bar(q - [0, 0, .030], q + [0, 0, .030], .006, B.gold, 12)
                B.bar(q + [0, 0, .024], q + [0, 0, .032], .0105, B.steel, 6)
                B.slab(q + [-s * .040, 0, 0], (.006, .060, .070), EYE, B.steel)
                _bolts(B, [q + [-s * .036, i * .021, j * .026] for i in (-1, 1) for j in (-1, 1)], (s, 0, 0), .005)


def frame_bits(B, yf, yr, zf, zr, fire, bulk, nose, tail, legf, legr):
    """flanges, bolts, welds and stiffening plates on the frame; the engine's small parts"""
    for s in (-1, 1):
        B.part(f"Front frame gussets {LR[s]}")
        for y in (yf - .11, yf + .13):
            v = np.array([(s * .382, y, legf + .050), (s * .382, y - .09 * np.sign(y - yf), legf + .050), (s * .366, y - .07 * np.sign(y - yf), legf + .17)])
            B.add(np.concatenate([v - [.002, 0, 0], v + [.002, 0, 0]]), [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], B.alu)
        B.part(f"Front frame bolts {LR[s]}")
        y = yf - .40 * nose
        _bolts(B, [(s * .40 + a * .050, y - .010, legf - .01 + b * .062) for a in (-1, 1) for b in (-1, 0, 1)], (0, -1, 0), .0075)
        _bolts(B, [(s * (.385 + .034), yf + d, legf + e * .030) for d in (-.24, -.18, .19, .25) for e in (-1, 1)], (s, 0, 0), .0065)
        _bolts(B, [(s * .40 + a * .022, yf - .66 * nose - .026, legf - .01 + b * .030) for a in (-1, 1) for b in (-1, 1)], (0, -1, 0), .0075)
        B.part(f"Rear frame bolts {LR[s]}")
        y = yr + .36 * tail
        _bolts(B, [(s * .42 + a * .050, y + .010, legr + b * .062) for a in (-1, 1) for b in (-1, 0, 1)], (0, 1, 0), .0075)
        _bolts(B, [(s * (.425 + .034), yr + d, legr + .02 + e * .030) for d in (-.24, -.18, .16, .22) for e in (-1, 1)], (s, 0, 0), .0065)
        _bolts(B, [(s * .42 + a * .022, yr + .66 * tail + .026, legr + b * .030) for a in (-1, 1) for b in (-1, 1)], (0, 1, 0), .0075)
    B.part("Tow eye front")
    q = np.array([.22, yf - .66 * nose - .025, legf - .01])
    B.bar(q, q - [0, .10, 0], .010, B.red, 14)
    a = np.linspace(0, 2 * math.pi, 25)
    B.rod(np.c_[q[0] + .030 * np.cos(a), np.full(25, q[1] - .13) + .030 * np.sin(a), np.full(25, q[2])], .008, B.red, 10)
    B.part("Tow eye rear")
    q = np.array([-.22, yr + .66 * tail + .025, legr])
    B.bar(q, q + [0, .09, 0], .010, B.red, 14)
    B.rod(np.c_[q[0] + .030 * np.cos(a), np.full(25, q[1] + .12) + .030 * np.sin(a), np.full(25, q[2])], .008, B.red, 10)
    # the engine
    z = zr + .10
    y0, y1 = bulk + .15, yr - .19
    B.part("Alternator")
    q = np.array([.20, y0 - .02, z - .10])
    B.bar(q, q + [0, .10, 0], .052, B.alu, 28)
    for k in np.arange(14) * math.pi / 7:
        B.bar(q + [.040 * math.cos(k), .101, .040 * math.sin(k)], q + [.040 * math.cos(k), .104, .040 * math.sin(k)], .005, B.dark, 8)
    B.part("Starter motor")
    q = np.array([-.19, y1 - .15, z - .17])
    B.bar(q, q + [0, .15, 0], .036, B.blk, 24)
    B.bar(q + [0, .02, .048], q + [0, .11, .048], .020, B.steel, 16)
    B.part("Dry sump pump")
    q = np.array([-.20, y0 - .01, z - .14])
    for k in range(4):
        B.slab(q + [0, .022 + k * .044, 0], (.075, .040, .085), EYE, B.alu if k % 2 else B.cast)
        B.fitting(q + [-.038, .022 + k * .044, -.01], (-1, 0, .2), .009)
    for s in (-1, 1):
        B.part(f"Fuel rail {LR[s]}")
        x, zz = s * .105, z + .185
        B.bar((x, y0 + .05, zz), (x, y1 - .05, zz), .010, B.gold, 14)
        for q in np.linspace(y0 + .08, y1 - .08, 4):
            B.bar((x, q, zz), (x + s * .018, q, zz - .050), .0085, B.blk, 12)
            B.slab((x + s * .004, q + .014, zz - .012), (.012, .018, .014), EYE, B.gold)
    B.part("Oil pan")
    B.slab((0, (y0 + y1) / 2, z - .275), (.27, (y1 - y0) * .88, .030), EYE, B.alu)
    for q in np.linspace(y0 + .06, y1 - .06, 12):
        B.slab((0, q, z - .296), (.24, .004, .014), EYE, B.alu)
    _bolts(B, [(s * .142, q, z - .262) for s in (-1, 1) for q in np.linspace(y0 + .04, y1 - .04, 8)], (0, 0, -1), .005)
    B.part("Gearbox fittings")
    yg, zg = yr - .19, zr + .02
    for s in (-1, 1):
        B.bar((s * .125, yr, zg), (s * .185, yr, zg), .058, B.steel, 28)
        _bolts(B, [(s * .186, yr + .044 * math.cos(k), zg + .044 * math.sin(k)) for k in np.arange(6) * math.pi / 3], (s, 0, 0), .007)
        _bolts(B, [(s * .155, yg + .012, zg + q) for q in np.linspace(-.13, .13, 5)], (s, 0, 0), .006)
    B.slab((.05, yr + .10, zg + .185), (.11, .16, .06), EYE, B.alu)
    B.bar((.05, yr + .02, zg + .20), (.05, yr - .03, zg + .20), .016, B.blk, 16)
    B.tube([(.10, yr + .12, zg + .20), (.18, yr + .06, zg + .22), (.24, yr - .04, zg + .20), (.26, yr - .20, zg + .22)], .008, B.blk, 8)
    B.tube([(.00, yr + .15, zg + .20), (-.10, yr + .14, zg + .22), (-.20, yr + .24, zg + .15)], .010, B.blk, 8)
