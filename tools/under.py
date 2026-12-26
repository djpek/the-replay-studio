"""What a race car shows with its nose or tail off, where the game's model has nothing: the front of the tub with its master cylinders,
reservoirs, coil-overs, rack and cooling hoses; behind it airbox, engine, turbos, radiators and plumbing. A GT3 without its front:
crash beam, radiator, ducts.  In the car's axes (x to its left, y backwards, z up), measured from its wheels."""
import math
import bpy
import numpy as np

from garage import Build, mat


def weave():
    """carbon you can see the cloth of"""
    m = bpy.data.materials.get("lmu_weave")
    if m:
        return m
    m = mat("lmu_weave", (.02, .02, .022), .34, 0.0, .9)
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    co, mp, ck = N("ShaderNodeTexCoord"), N("ShaderNodeMapping"), N("ShaderNodeTexChecker")
    mp.inputs["Rotation"].default_value = (.7, .7, .785)
    ck.inputs["Scale"].default_value = 150
    ck.inputs["Color1"].default_value, ck.inputs["Color2"].default_value = (.010, .010, .011, 1), (.052, .052, .056, 1)
    L(co.outputs["Object"], mp.inputs[0])
    L(mp.outputs[0], ck.inputs["Vector"])
    L(ck.outputs[0], b.inputs["Base Color"])
    b.inputs["Coat Roughness"].default_value = .08
    return m


def core():
    """the fins of a radiator"""
    m = bpy.data.materials.get("lmu_rad_core")
    if m:
        return m
    m = mat("lmu_rad_core", (.30, .31, .33), .45, .9)
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    co, w, w2, mx = N("ShaderNodeTexCoord"), N("ShaderNodeTexWave"), N("ShaderNodeTexWave"), N("ShaderNodeMix")
    w.bands_direction, w2.bands_direction = "Z", "DIAGONAL"
    w.inputs["Scale"].default_value, w2.inputs["Scale"].default_value = 85, 160
    mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
    mx.inputs[0].default_value = .8
    for x, i in ((w, 6), (w2, 7)):
        L(co.outputs["Object"], x.inputs["Vector"])
        L(x.outputs["Color"], mx.inputs[i])
    r = N("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (.03, .03, .035, 1), (.42, .43, .46, 1)
    L(mx.outputs[2], r.inputs[0])
    L(r.outputs[0], b.inputs["Base Color"])
    return m


class Kit(Build):
    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(int(seed) % 2**32)
        q = lambda n, *a, **k: mat("lmu_u_" + n, *a, **k)
        self.cf, self.alu, self.steel, self.blk = weave(), q("alu", (.60, .61, .63), .30, 1.0), q("steel", (.42, .42, .44), .24, 1.0), q("black", (.018, .018, .020), .5)
        self.rub, self.dark, self.bronze = q("rubber", (.022, .022, .024), .62), q("dark", (.004, .004, .005), .9), q("bronze", (.36, .235, .125), .36, 1.0)
        self.cast, self.white, self.fluid = q("cast", (.17, .17, .18), .48, .85), q("tank", (.70, .69, .64), .28), q("fluid", (.50, .30, .08), .25)
        self.red, self.blue, self.gold = q("red", (.50, .012, .015), .35), q("blue", (.015, .09, .42), .32, .6), q("gold", (.62, .42, .12), .30, 1.0)
        self.wrap = q("wrap", (.40, .345, .26), .95)             # (the cloth round the exhausts)
        self.spring = [self.red, self.blue, q("yellow", (.62, .46, .02), .35)][int(self.rng.integers(3))]
        self.cap = [self.blk, self.alu, q("pink", (.72, .06, .28), .4), self.gold][int(self.rng.integers(4))]

    def tube(self, P, r, m, seg=10):
        """a smooth pipe through a few points"""
        P = np.array(P, float)
        if len(P) > 2:
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            u = np.linspace(0, t[-1], max(10, int(t[-1] / .02)))
            Q = np.stack([np.interp(u, t, P[:, k]) for k in range(3)], 1)
            k = max(3, len(u) // 5) | 1
            w = np.hanning(k + 2)[1:-1]
            w /= w.sum()
            pad = np.concatenate([Q[:1] + (Q[:1] - Q[1:2]) * np.arange(k // 2, 0, -1)[:, None], Q, Q[-1:] + (Q[-1:] - Q[-2:-1]) * np.arange(1, k // 2 + 1)[:, None]])
            Q = np.stack([np.convolve(pad[:, j], w, "valid") for j in range(3)], 1)
        else:
            Q = np.linspace(P[0], P[1], 4)
        self.rod(Q, r, m, seg)
        return Q

    def ribbed(self, P, r, m=None):
        """a cooling hose with rings"""
        P = np.array(P, float)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        u = np.linspace(0, t[-1], max(24, int(t[-1] / .0042)))
        c = [np.polyfit(t, P[:, k], min(3, len(P) - 1)) for k in range(3)]
        Q = np.stack([np.polyval(x, u) for x in c], 1)
        self.rod(Q, r * (1 + .085 * np.sin(u / .0042 / 4 * 2 * math.pi)), m or self.rub, 14)

    def coilover(self, a, b, r=.030, m=None):
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.linalg.norm(b - a)
        self.bar(a, a + d * n * .62, r * .62, self.blk, 12)
        self.bar(a + d * n * .6, b, r * .26, self.steel, 10)
        self.bar(a + d * n * .10, a + d * n * .15, r * 1.12, self.alu, 14)
        self.bar(a + d * n * .84, a + d * n * .89, r * 1.12, self.alu, 14)
        x = np.cross(d, [0, .3, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(d, x)
        u = np.linspace(0, 1, 110)
        k = u * 2 * math.pi * 6.5
        self.rod(a + d * n * (.15 + .69 * u)[:, None] + (np.cos(k)[:, None] * x + np.sin(k)[:, None] * y) * r, r * .17, m or self.spring, 7)
        for p in (a, b):
            self.bar(p - y * .014, p + y * .014, r * .5, self.steel, 10)

    def tank(self, at, r=.030, h=.085):
        """a reservoir with some fluid in it"""
        x, y, z = at
        self.bar((x, y, z), (x, y, z + h * .55), r * .985, self.fluid, 18)
        self.bar((x, y, z + h * .55), (x, y, z + h), r, self.white, 18)
        self.bar((x, y, z + h), (x, y, z + h * 1.28), r * 1.10, self.cap, 18)
        self.bar((x, y, z - .012), (x, y, z), r * .6, self.blk, 12)

    def fitting(self, p, d, r=.011):
        p, d = np.array(p, float), np.array(d, float)
        d = d / np.linalg.norm(d)
        self.bar(p, p + d * r * 1.8, r, self.blue, 6)
        self.bar(p + d * r * 1.8, p + d * r * 3.2, r * .85, self.red, 6)

    def wires(self, box0, box1, n, r=(.0035, .0065)):
        """looms and lines from here to there inside a box"""
        lo, hi = np.minimum(box0, box1), np.maximum(box0, box1)
        for _ in range(n):
            a, b = self.rng.uniform(lo, hi), self.rng.uniform(lo, hi)
            m1, m2 = (a * 2 + b) / 3 + self.rng.normal(0, .035, 3), (a + b * 2) / 3 + self.rng.normal(0, .035, 3)
            k = self.rng.random()
            Q = self.tube([a, m1, m2, b], self.rng.uniform(*r), self.blk if k < .72 else self.steel if k < .92 else self.gold, 6)
            if k > .6:
                self.fitting(Q[0], Q[1] - Q[0], .008)
                self.fitting(Q[-1], Q[-2] - Q[-1], .008)

    def plate(self, poly, y, thick, m):
        """a flat sheet across the car: poly [(x, z)]"""
        P = np.array(poly, float)
        n = len(P)
        v = np.concatenate([np.c_[P[:, 0], np.full(n, y), P[:, 1]], np.c_[P[:, 0], np.full(n, y + thick), P[:, 1]]])
        self.add(v, [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], m)

    def slab(self, c, s, R, m):
        """a box turned by R"""
        x, y, z = (q / 2 for q in s)
        v = np.array([[a * x, b * y, d * z] for d in (-1, 1) for b in (-1, 1) for a in (-1, 1)]) @ np.asarray(R).T + c
        self.add(v, [(0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6), (4, 5, 7, 6)], m)

    def loft(self, S, m):
        """a box whose size changes: S [(y, z middle, width, height)]"""
        v, k = [], 16
        an = (np.arange(k) + .5) * 2 * math.pi / k
        c, s = np.cos(an), np.sin(an)
        q = np.maximum(np.abs(c), np.abs(s))
        c, s = c / (q * .82 + .18), s / (q * .82 + .18)
        for y, z, w, h in S:
            v += np.c_[c * w / 2, np.full(k, y), z + s * h / 2].tolist()
        n = len(S)
        self.add(v, [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(n - 1) for i in range(k)] + [tuple(range(k - 1, -1, -1)), tuple(range((n - 1) * k, n * k))], m)

    def radiator(self, c, w, h, yaw, tilt=0.0):
        cy, sy, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]]) @ np.array([[1.0, 0, 0], [0, ct, -st], [0, st, ct]])
        c = np.array(c, float)
        self.slab(c, (w, .045, h), R, core())
        for a, b, s in ((0, h / 2 + .012, (w + .05, .06, .026)), (0, -h / 2 - .012, (w + .05, .06, .026)), (w / 2 + .013, 0, (.028, .06, h)), (-w / 2 - .013, 0, (.028, .06, h))):
            self.slab(c + R @ np.array([a, 0, b]), s, R, self.alu)
        return R


def front(seed, yb, half, z0, z1, yf, R, hub, wheel):
    """The front of the tub: it ends at y = yb, is `half` wide to each side and goes from z0 to z1. yf, hub: where the front wheels'
    middle is, wheel: how far out the inside of the wheel is."""
    B = Kit(seed)
    rng = B.rng
    w, h = half + .045, z1 - z0
    y = yb - .040
    # the flat carbon front with its opening
    iw, iz0, iz1 = w * .60, z0 + h * .24, z1 - h * .20
    zt, zb = z1 + .035, z0 - .030
    k = .045
    B.plate([(-w, zb + k), (-w + k, zb), (w - k, zb), (w, zb + k), (w, iz0), (-w, iz0)], y, .034, B.cf)
    B.plate([(-w, iz1), (w, iz1), (w, zt - k), (w - k, zt), (-w + k, zt), (-w, zt - k)], y, .034, B.cf)
    for s in (-1, 1):
        B.box((s * (iw + w) / 2, y + .017, (iz0 + iz1) / 2), (w - iw, .034, iz1 - iz0), B.cf)
        for z in np.linspace(iz0 + .02, iz1 - .02, 4):          # holes to save weight
            B.bar((s * (iw + w) / 2, y - .0015, z), (s * (iw + w) / 2, y + .01, z), .015, B.dark, 16)
        for z in (zb + .075, zt - .070):                         # what the nose hangs on
            p = np.array([s * (w - .062), y, z])
            B.bar(p + [0, .01, 0], p - [0, .016, 0], .026, B.steel, 16)
            B.bar(p - [0, .016, 0], p - [0, .075, 0], .017, B.alu, 16)
            B.bar(p - [0, .075, 0], p - [0, .096, 0], .010, B.alu, 12)
    B.box((0, yb - .004, (iz0 + iz1) / 2), (iw * 2, .006, iz1 - iz0), B.dark)
    for q in np.linspace(-w + .05, w - .05, 9):
        for z in (zb + .018, zt - .018):
            B.bar((q, y + .002, z), (q, y - .005, z), .0055, B.steel, 6)
    # master cylinders and their reservoirs
    n = int(rng.integers(2, 4))
    x0 = rng.choice([-1, 0, 1]) * iw * .35
    zc = iz0 + (iz1 - iz0) * .52
    for i in range(n):
        x = x0 + (i - (n - 1) / 2) * .074
        B.bar((x, yb, zc), (x, y - .085, zc), .019, B.alu, 14)
        B.bar((x, y - .085, zc), (x, y - .105, zc), .013, B.steel, 12)
        B.bar((x, y - .02, zc), (x, y - .035, zc), .025, B.blk, 14)
        B.tank((x, y - .055, zc + .034), .030, min(.085, zt - zc - .02))
        B.fitting((x, y - .105, zc), (0, -1, -.3), .009)
        B.tube([(x, y - .125, zc - .01), (x + rng.normal(0, .02), y - .14, zc - .07), (x + rng.uniform(-.05, .05), y - .06, iz0 - .02)], .0045, B.steel, 6)
    x = -x0 if abs(x0) > .02 else iw * .72                       # a pump, a box of electronics
    B.bar((x, y + .01, zc - .02), (x, y - .06, zc - .02), .034, B.cast, 18)
    B.bar((x, y - .06, zc - .02), (x, y - .068, zc - .02), .040, B.alu, 18)
    B.box((x * .55, y - .035, iz0 + .012), (.115, .06, .052), B.blk)
    B.box((x * .55, y - .0655, iz0 + .016), (.05, .002, .022), B.white)
    # the rack, with rods out to the wheels
    zr = z0 + h * .16
    B.bar((-w * .96, y - .045, zr), (w * .96, y - .045, zr), .019, B.alu, 14)
    B.bar((-w * .30, y - .045, zr), (w * .30, y - .045, zr), .028, B.cast, 16)
    for s in (-1, 1):
        B.bar((s * w * .96, y - .045, zr), (s * (w + .05), y - .045, zr), .027, B.rub, 14)
        B.bar((s * (w + .04), y - .045, zr), (s * (wheel + .02), yf - R * .34, hub - .03), .0095, B.blk, 10)
        B.bar((s * w * .97, y - .045, zr), (s * w * .92, y - .045, zr), .031, B.steel, 6)
    # coil-overs on top, lying across
    zd = zt + .022
    long_ = rng.random() < .4
    if long_:
        B.coilover((-w * .72, y + .075, zd), (w * .72, y + .075, zd), .034)
    for s in (-1, 1):
        if not long_:
            B.coilover((s * .055, y + .085, zd - .004), (s * (w - .055), y + .105, zd + .030), .031)
        c = np.array([s * (w - .035), y + .11, zd + .02])        # the rockers they push on
        B.slab(c, (.085, .030, .10), np.array([[math.cos(.5 * s), 0, math.sin(.5 * s)], [0, 1, 0], [-math.sin(.5 * s), 0, math.cos(.5 * s)]]), B.alu)
        B.bar(c - [0, .03, 0], c + [0, .03, 0], .021, B.steel, 14)
        B.bar(c + [s * .02, 0, -.03], (s * (wheel - .02), yf, hub - R * .28), .013, B.blk, 10)
    B.box((0, y + .10, zt + .006), (w * 1.2, .13, .014), B.cf)
    # air for the brakes
    two = rng.random() < .6
    for s in (-1, 1):
        for i in range(2 if two else 1):
            z = hub + (.115 - .135 * i if two else .02)
            r = .047 if two else .062
            a = np.array([s * (w + .105), y - .05, z])
            B.ribbed([a, a + [s * .02, .10, 0], (s * (wheel - .05), yf - .03, z - .01), (s * (wheel + .02), yf + .05, hub + (.05 if i == 0 else -.05))], r)
            B.bar(a - [0, .012, 0], a + [0, .02, 0], r * 1.18, B.cf, 20)
            B.bar(a - [0, .0135, 0], a - [0, .010, 0], r * 1.0, B.dark, 20)
        B.slab((s * (w + .105), y - .035, hub + .045), (.13 if not two else .115, .010, .29 if two else .15), np.eye(3), B.cf)
    B.wires((-iw, y - .06, iz0), (iw, y - .01, iz1), 11)
    B.wires((-w, y + .03, zt - .005), (w, y + .16, zt + .045), 7)
    # the strap it's towed by
    u = np.linspace(0, math.pi, 14)
    B.rod(np.stack([np.cos(u) * .045 + iw * .4 * rng.choice([-1, 1]), 0 * u + y - .004 - np.sin(u) * .055, 0 * u + zt - .045], 1), .009, B.red, 6, 1.0)
    return B


def rear(seed, cut, top, sect, yr, R, hub, wheel, floor):
    """Behind the cockpit: the tub ends at y = cut; top: how high the roof is there; sect [(x, z)]: the outline of the car there."""
    B = Kit(seed)
    rng = B.rng
    L = yr - cut                                                 # back to the rear axle
    at = lambda q: cut + L * q
    B.plate([(x * .985, z) for x, z in sect], cut + .004, .022, B.cf)
    ze = floor + .10
    # the engine
    e0, e1 = at(.06), at(.50)
    B.loft([(e0, ze + .13, .36, .26), (e0 + .06, ze + .14, .40, .30), (e1 - .05, ze + .14, .38, .30), (e1, ze + .13, .32, .26)], B.cast)
    c, s_ = math.cos(.62), math.sin(.62)
    for s in (-1, 1):
        Rm = np.array([[c, 0, s * s_], [0, 1, 0], [-s * s_, 0, c]])
        m = np.array([s * .215, (e0 + e1) / 2, ze + .335])
        B.slab(m, (.155, e1 - e0 - .06, .16), Rm, B.cast)
        B.slab(m + Rm @ [0, 0, .092], (.140, e1 - e0 - .09, .040), Rm, [B.blk, B.red, B.cf][int(rng.integers(3)) if s < 0 or True else 0])
        for y in np.linspace(e0 + .09, e1 - .09, 3):
            p = np.array([s * .215, y, ze + .335]) + Rm @ [0, 0, .11]
            B.bar(p, p + Rm @ [0, 0, .045], .017, B.blk, 12)
            B.bar(p + Rm @ [0, 0, .045], p + Rm @ [0, 0, .056], .012, B.red, 10)
            a = np.array([s * .30, y, ze + .27])                 # exhaust
            B.tube([a, a + [s * .075, .02, -.02], (s * .37, at(.52), ze + .30), (s * .20, at(.60), ze + .43)], .027, B.wrap, 12)
        for y in np.linspace(e0 + .05, e1 - .05, 7):
            for x in (-.068, .068):
                p = np.array([s * .215, y, ze + .335]) + Rm @ [x, 0, .108]
                B.bar(p, p + Rm @ [0, 0, .008], .006, B.steel, 6)
    B.loft([(e0 + .03, ze + .42, .20, .10), (e0 + .08, ze + .44, .24, .13), (e1 - .02, ze + .44, .24, .13), (e1 + .03, ze + .42, .18, .10)], B.cf)
    # turbos, their mouths to the back
    zt, yt = ze + .485, at(.62)
    for s in (-1, 1):
        x, d = s * .115, np.array([s * .16, 1.0, .10])
        d /= np.linalg.norm(d)
        p = np.array([x, yt, zt])
        u = np.linspace(0, 1, 40)
        k = u * 2 * math.pi * 1.05
        B.rod(np.stack([x + np.cos(k) * .062, 0 * k + yt - .055, zt + np.sin(k) * .062], 1), .042 - .012 * u, B.wrap, 14)
        B.bar(p - d * .06, p + d * .07, .061, B.wrap, 22)
        B.bar(p + d * .07, p + d * .082, .072, B.steel, 22)
        B.bar(p + d * .082, p + d * .115, .060, B.bronze, 22)
        B.bar(p + d * .114, p + d * .1165, .050, B.dark, 22)
        B.bar(p - d * .13, p - d * .06, .050, B.alu, 20)
        B.tube([p - d * .12, p + [s * .05, -.20, .02], (s * .20, e0 + .10, zt + .02)], .036, B.alu, 12)
        for j in range(8):
            q = j * math.pi / 4
            e = np.cross(d, [0, 0, 1.0])
            e /= np.linalg.norm(e)
            f = np.cross(d, e)
            o = p + d * .083 + (e * math.cos(q) + f * math.sin(q)) * .065
            B.bar(o, o + d * .008, .0055, B.steel, 6)
    # the airbox comes down from the roof
    h0 = top - .10
    B.loft([(cut + .02, h0, .30, .17), (at(.20), h0 - .01, .31, .18), (at(.40), h0 - .06, .37, .19), (at(.52), zt + .17, .42, .13), (at(.56), zt + .14, .42, .07)], B.cf)
    B.slab((0, at(.52), zt + .10), (.47, .10, .012), np.eye(3), B.cf)
    # radiators in the sides, pipes from them, air for the brakes
    for s in (-1, 1):
        c0 = np.array([s * (wheel + .03), at(.36), floor + .27])
        B.radiator(c0, .40, .34, s * .62, -.12)
        B.tube([(s * (wheel + .26), at(.10), floor + .43), (s * (wheel + .10), at(.36), floor + .45), (s * (wheel - .10), at(.62), floor + .30)], .036, B.alu, 14)
        B.tube([c0 + [-s * .16, .10, -.12], (s * .40, at(.56), floor + .14), (s * .24, at(.40), floor + .12)], .026, B.rub, 12)
        B.ribbed([(s * (wheel - .16), at(.50), floor + .33), (s * (wheel - .13), at(.70), floor + .36), (s * (wheel - .05), at(.88), hub + .06), (s * (wheel + .03), yr, hub + .05)], .052)
        B.box((s * (wheel + .30), at(.34), floor + .09), (.012, L * .60, .17), B.cf)                 # the sides of the floor
        B.box((s * (wheel + .13), at(.64), floor + .14), (.34, .012, .27), B.cf)
        B.box((s * (wheel - .04), at(.34), floor + .012), (.66, L * .62, .012), B.cf)
        B.bar((s * .22, at(.05), floor + .42), (s * (wheel + .26), at(.30), floor + .17), .010, B.blk, 8)
        B.bar((s * .24, at(.58), floor + .40), (s * .13, at(.90), hub + .10), .013, B.steel, 10)       # stays back to the gearbox
        B.tank((s * .335, at(.17), floor + .44), .038, .11)
        B.bar((s * .27, cut + .03, h0 - .02), (s * .15, at(.88), hub + .15), .0165, B.alu, 14)          # the long stay from the roll hoop
    B.box((0, at(.80), hub + .175), (.17, .13, .035), B.blk)
    B.box((0, at(.80), hub + .1935), (.13, .035, .002), B.blue)
    B.coilover((-.125, at(.71), zt - .09), (.125, at(.71), zt - .09), .034, B.blue)
    B.wires((-.36, at(.05), ze + .28), (.36, at(.66), zt + .06), 22)
    B.wires((-.25, at(.55), ze + .12), (.25, at(.98), hub + .16), 14)
    for s in (-1, 1):
        B.wires((min(s * .30, s * .70), at(.10), floor + .06), (max(s * .30, s * .70), at(.60), floor + .40), 6, (.005, .010))
    return B


def front_gt(seed, ye, yf, R, hub, wheel, floor, roof, y1):
    """A GT3 without its bonnet and nose: an aluminium beam with the latches, the radiator lying behind it, then battery, silver air
    boxes and thick hoses, or the engine when it has a long bonnet. ye: how far forward the car goes, roof(y): how high the bonnet
    is there, y1: where the windscreen starts"""
    B = Kit(seed)
    yb = ye + .36
    zb = roof(yb) - .060
    top = lambda y, d=.05: roof(y) - d
    # the beam, the plates that carry it, its latches
    B.slab((0, yb, zb), (1.04, .030, .062), np.eye(3), B.alu)
    B.slab((0, yb + .020, zb + .028), (1.04, .045, .006), np.eye(3), B.alu)
    for x in np.linspace(-.44, .44, 5):
        B.bar((x, yb - .0165, zb - .006), (x, yb - .010, zb - .006), .013, B.dark, 14)
    for x in (-.36, -.13, .13, .36):
        B.slab((x, yb - .004, zb + .034), (.050, .040, .006), np.eye(3), B.steel)
        B.slab((x, yb - .019, zb + .008), (.032, .010, .050), np.eye(3), B.steel)
        B.bar((x - .013, yb - .026, zb + .022), (x + .013, yb - .026, zb + .022), .006, B.gold, 8)
        B.slab((x, yb + .012, zb + .042), (.020, .045, .010), np.eye(3), B.gold)
    for s in (-1, 1):
        B.slab((s * .47, yb + .12, zb - .03), (.030, .28, .10), np.eye(3), B.alu)
        B.slab((s * .38, yb + .03, hub - .02), (.075, .12, .16), np.eye(3), B.cf)
        B.bar((s * .38, yb - .05, hub - .02), (s * .38, yb - .02, hub - .02), .030, B.steel, 16)       # where it's lifted and towed
    # the radiator lies nearly flat behind it
    yr = yb + .27
    B.radiator((0, yr, min(zb - .015, top(yr, .085))), .84, .42, 0.0, -1.42)
    B.slab((0, yb + .02, zb - .16), (.90, .012, .20), np.eye(3), core())
    B.slab((0, (yb + y1) / 2, hub - .10), (1.10, y1 - yb, .010), np.eye(3), B.blk)
    B.slab((0, yb + .06, floor + .06), (1.16, .40, .010), np.eye(3), B.cf)
    B.slab((0, y1 - .01, (hub + top(y1 - .02)) / 2), (1.06, .012, top(y1 - .02) - hub + .16), np.eye(3), B.blk)
    room = y1 - yb
    for s in (-1, 1):
        yaw = -s * .16
        Rm = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
        y = yb + min(.46, room * .55)
        B.slab((s * .515, y, min(zb - .06, top(y, .14))), (.10, min(.50, room * .55), .19), Rm, B.alu)
        a = np.array([s * (wheel - .02), yb + .02, floor + .20])
        B.ribbed([a, a + [0, .14, .01], (s * (wheel + .02), yf - R * .75, hub - .04), (s * (wheel + .05), yf - R * .45, hub - .02)], .050)
        B.bar(a - [0, .012, 0], a + [0, .02, 0], .060, B.cf, 20)
        B.bar(a - [0, .0135, 0], a - [0, .010, 0], .051, B.dark, 20)
        B.tube([(s * .36, yr + .20, zb - .04), (s * .44, yr + .26, zb - .05), (s * .46, yr + .36, zb - .14)], .024, B.steel, 12)
        B.bar((s * .47, yb - .01, zb - .05), (s * .40, yb + .02, floor + .08), .007, B.steel, 8)
    if room > 1.12:                                              # the engine's in the front
        y0, y2 = yr + .28, y1 - .06
        y = (y0 + y2) / 2
        z = min(top(y0, .10), top(y, .10), top(y2, .10))
        B.loft([(y0, z - .16, .40, .26), (y0 + .06, z - .15, .46, .30), (y2 - .04, z - .15, .46, .30), (y2, z - .16, .40, .26)], B.cast)
        cv = [B.red, B.blk, B.cf][int(B.rng.integers(3))]
        for s in (-1, 1):
            B.slab((s * .125, y, z - .012), (.17, y2 - y0 - .10, .05), np.array([[math.cos(.2), 0, s * math.sin(.2)], [0, 1, 0], [-s * math.sin(.2), 0, math.cos(.2)]]), cv)
            for q in np.linspace(y0 + .10, y2 - .10, 4):
                B.bar((s * .125, q, z), (s * .128, q, z + .030), .016, B.blk, 10)
            B.tube([(s * .24, y0 + .10, z - .08), (s * .36, y0 + .04, z - .05), (s * .40, y0 - .10, z - .06)], .040, B.rub, 12)
            B.bar((s * .50, y2 - .05, z - .02), (s * .10, y2 + .02, z + .01), .014, B.steel, 10)
        B.slab((0, y, z + .012), (.05, y2 - y0 - .14, .03), np.eye(3), B.cf)
        B.wires((-.30, y0, z - .05), (.30, y2, z + .03), 12)
    else:
        y = yr + .34
        z = top(y, .07)
        B.slab((0, y, z - .10), (.27, .19, .17), np.eye(3), B.blk)                     # battery
        B.slab((0, y, z - .012), (.285, .205, .022), np.eye(3), B.cast)
        B.slab((0, y - .02, z + .0005), (.20, .09, .003), np.eye(3), B.blk)
        B.slab((0, y - .02, z + .0022), (.15, .012, .001), np.eye(3), B.white)
        B.slab((-.225, y - .02, z - .10), (.12, .10, .10), np.eye(3), B.blk)
        for q in range(4):
            B.bar((-.27 + q * .03, y - .06, z - .045), (-.27 + q * .03, y - .02, z - .045), .006, B.steel, 6)
        for q in (0, 1):
            B.tank((.225 + q * .062, y + .03 - q * .015, z - .11), .029, .075)
        for s in (-1, 1):                                        # the two thick hoses
            yy = min(y + .20, y1 - .10)
            P = B.tube([(s * .05, yy + .02, z - .05), (s * .14, yy - .01, z - .035), (s * .30, yy - .01, z - .045), (s * .44, yy - .07, z - .07), (s * .53, yy - .16, z - .10)], .058, B.rub, 16)
            for k in (3, -4):
                d = P[k + 1] - P[k]
                B.bar(P[k], P[k] + d / np.linalg.norm(d) * .012, .0615, B.steel, 18)
        B.ribbed([(-.10, y + .12, z - .08), (-.18, y + .14, z - .03), (-.26, y + .20, z - .04)], .024, mat("lmu_u_orange", (.50, .13, .03), .5))
        B.wires((-.45, y - .12, z - .14), (.45, y1 - .06, z - .01), 14)
    B.bar((-.16, y1 - .055, top(y1 - .05, .045)), (.12, y1 - .065, top(y1 - .05, .050)), .010, B.steel, 8)      # what drives the wiper
    B.bar((.12, y1 - .065, top(y1 - .05, .050)), (.40, y1 - .050, top(y1 - .05, .045)), .010, B.steel, 8)
    return B
