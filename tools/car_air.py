"""The air round every car of a shot, from each car's own wind tunnel run (models/lmu/wind, made by wind_import.py), and
what it carries: dust, tyre smoke and sparks. Any car moves the dust, not only the one that threw it up: it is pushed out
of the way, over the car and into the dirty air behind, where it swirls as hard as the tunnel measured there."""
import ctypes, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native

WIND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "wind")
FALLBACK = "McLaren_720sGT3Evo_2023__720SEVO_GT3"
_FIELDS = {}


def field(name):
    """One car's tunnel result, read off the disk only where it's needed."""
    if not os.path.exists(os.path.join(WIND, name, "info.json")):
        name = FALLBACK
    if name not in _FIELDS:
        d = os.path.join(WIND, name)
        f = json.load(open(d + "/info.json"))
        f.update(name=name, u=np.load(d + "/u.npy", mmap_mode="r"), r=np.load(d + "/r.npy", mmap_mode="r"),
                 way=np.load(d + "/way.npy", mmap_mode="r"), o=np.array(f["origin"]))
        _FIELDS[name] = f
    return _FIELDS[name]


def field_name(model):
    """.../Vehicles/<car>/Base/<model>/<model>.blend -> <car>__<model>"""
    p = (model or "").split("/")
    return f"{p[-4]}__{p[-2]}" if len(p) >= 4 else FALLBACK


def quat_mats(q):
    """(N, 4) w x y z -> (N, 3, 3)"""
    w, x, y, z = (q / np.maximum(1e-9, np.linalg.norm(q, axis=1, keepdims=True))).T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


class Swirl:
    """Turbulence with real eddies (0.35-3 m): neighbours turn together, so smoke curls instead of just blurring.
    A sum of waves whose push is sideways to their direction, so it never squeezes the air. rms 1 in total."""

    def __init__(self, seed=7, n=40, lo=0.35, hi=3.0):
        r = np.random.default_rng(seed)
        lam = np.exp(r.uniform(math.log(lo), math.log(hi), n))
        d = r.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.k = d * (2 * np.pi / lam)[:, None]
        a = np.cross(d, r.normal(size=(n, 3)))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        amp = lam ** (1 / 3)
        self.a = a * (amp / math.sqrt(0.5 * np.sum(amp ** 2)))[:, None]
        self.ph, self.w, self.lam = r.uniform(0, 2 * np.pi, n), r.normal(size=n), lam

    def __call__(self, X, t, rms):
        # small eddies turn over faster, and all of them faster in rougher air
        w = self.w * 2 * np.pi / self.lam * 0.35
        # (only where there's anything to stir: most of a big cloud lies still most of the time)
        rms = np.broadcast_to(np.asarray(rms, float).reshape(-1), (len(X),))
        out, on = np.zeros((len(X), 3)), np.flatnonzero(rms > 0.03)
        L = native.lib("air")
        if L is not None and len(on):
            a_ = [np.ascontiguousarray(x, np.float64) for x in (self.k, self.ph, w, self.a, X, rms)]
            s_ = _Waves(len(self.ph), *[x.ctypes.data for x in a_[:4]])
            L.swirl_many(ctypes.byref(s_), ctypes.c_long(len(X)), _ptr(a_[4]), ctypes.c_double(t), _ptr(a_[5]), _ptr(out), native.THREADS)
        elif len(on):
            a = (X[on] @ self.k.T + self.ph + np.outer(np.minimum(t * rms[on], 1e4), w)) % (2 * np.pi)
            out[on] = np.sin(a.astype(np.float32)) @ self.a.astype(np.float32)
        return out


class _Car(ctypes.Structure):          # (native/air.c)
    _fields_ = [(k, ctypes.c_void_p) for k in ("O", "M", "V", "here", "u", "r", "way")] + [(k, ctypes.c_int32) for k in ("nz", "ny", "nx", "id")] \
        + [("h", ctypes.c_double), ("o", ctypes.c_double * 3), ("speed", ctypes.c_double), ("y0", ctypes.c_double), ("y1", ctypes.c_double)]


class _Waves(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("k", ctypes.c_void_p), ("ph", ctypes.c_void_p), ("w", ctypes.c_void_p), ("a", ctypes.c_void_p)]


def _ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


class CarAir:
    def __init__(self, cars, fps, n):
        """cars: the shot's car dicts (frames, model, model_transform)."""
        self.fps, self.n, self.cars, self.swirl = float(fps), n, [], Swirl()
        self.big = Swirl(11, 28, 1.4, 6.5)
        for c in cars:
            fr = c.get("frames") or []
            fr = [fr[k] if k < len(fr) else None for k in range(n)]
            here = np.array([f is not None for f in fr])
            if not here.any():
                self.cars.append(None)
                continue
            ok = np.flatnonzero(here)
            near = ok[np.clip(np.searchsorted(ok, np.arange(n)), 0, len(ok) - 1)]
            A = np.array([fr[k][:7] for k in near], np.float64)
            P = np.stack([A[:, 0], -A[:, 2], A[:, 1]], 1)
            R = quat_mats(np.stack([A[:, 6], A[:, 3], -A[:, 5], A[:, 4]], 1))
            f = field(field_name(c.get("model")))
            mp = (c.get("model_transform") or {}).get("pos", [0, -0.302, 0])
            th = math.radians(f.get("pitch", 0.0))
            # tunnel axes (x across, y back, z up; road at 0, y = 0 between the axles) in the car's own axes
            tilt = np.array([[1, 0, 0], [0, math.cos(th), math.sin(th)], [0, -math.sin(th), math.cos(th)]])
            M = R @ tilt
            zero = np.array([mp[0], -mp[2], mp[1]]) + np.array([0, f["axle_shift"], 0]) - tilt @ np.array([0, 0, f["lift"]])
            O = P + np.einsum("nij,j->ni", R, zero)
            V = np.gradient(O, axis=0) * self.fps if n > 1 else np.zeros_like(O)
            V[~here] = 0
            sp = np.linalg.norm(V, axis=1)
            here &= sp < 130.0                       # (a jump back to the pits isn't driving)
            self.cars.append(dict(f=f, O=O, M=M, V=V, here=here, speed=sp))

    def compiled(self):
        """The same cars and eddies for native/air.c, or None without it."""
        if not hasattr(self, "_c"):
            self._c, L = None, native.lib("air")
            if L is not None:
                keep, cs, own = [], [], {}
                for i, c in enumerate(self.cars):
                    if c is None:
                        continue
                    f = c["f"]
                    a = [np.ascontiguousarray(c[k], np.float64) for k in ("O", "M", "V")] + [np.ascontiguousarray(c["here"], np.uint8)]
                    keep.append(a)
                    nz, ny, nx = f["u"].shape[:3]
                    own[i] = len(cs)
                    cs.append(_Car(*[x.ctypes.data for x in a], f["u"].ctypes.data, f["r"].ctypes.data, f["way"].ctypes.data, nz, ny, nx, i,
                                   f["h"], (ctypes.c_double * 3)(*f["o"]), f["speed"], *f["y_range"]))

                def waves(s):
                    a = [np.ascontiguousarray(x, np.float64) for x in (s.k, s.ph, s.w * 2 * np.pi / s.lam * 0.35, s.a)]
                    keep.append(a)
                    return _Waves(len(s.ph), *[x.ctypes.data for x in a])
                self._c = dict(L=L, cars=(_Car * max(1, len(cs)))(*cs), n=len(cs), own=own, swirl=waves(self.swirl), big=waves(self.big), keep=keep)
        return self._c

    def pose(self, c, t):
        """Origin, axes, velocity at frame t (may lie between frames, or before / after the shot)."""
        k = min(max(t, 0.0), self.n - 1.0)
        a = min(int(k), max(0, self.n - 2))
        b, w = min(a + 1, self.n - 1), k - a
        O = c["O"][a] * (1 - w) + c["O"][b] * w + c["V"][a if t < 0 else b] * ((t - k) / self.fps)
        M = c["M"][a] * (1 - w) + c["M"][b] * w
        return O, M, c["V"][a] * (1 - w) + c["V"][b] * w, bool(c["here"][int(round(k))])

    def at(self, p, t):
        """At points p (N, 3), frame t: the air's velocity, its roughness (rms), and p moved out of any car's body."""
        N, c = len(p), self.compiled()
        if c:
            p, W, G2, drift = np.array(p, np.float64, order="C"), np.zeros((N, 3)), np.zeros(N), np.zeros((N, 3))
            c["L"].air_at(c["cars"], c["n"], self.n, ctypes.c_double(self.fps), ctypes.c_double(t), ctypes.c_long(N), _ptr(p), _ptr(W), _ptr(G2), _ptr(drift), native.THREADS)
            return W, G2, p, drift, None
        W, S = np.zeros((N, 3)), np.zeros(N)
        G2, drift, p, body = np.zeros(N), np.zeros((N, 3)), p.copy(), np.zeros(N, bool)
        for c in self.cars:
            if c is None:
                continue
            O, M, V, here = self.pose(c, t)
            sp = float(np.linalg.norm(V))
            if not here or sp < 1.0:
                continue
            d = p - O
            near = np.flatnonzero(np.einsum("ni,ni->n", d, d) < 55.0 ** 2)
            if not len(near):
                continue
            q = d[near] @ M
            f = c["f"]
            h, o, (nz, ny, nx) = f["h"], f["o"], f["u"].shape[:3]
            # behind the tunnel's end the wake goes on: wider and weaker
            y1 = o[1] + (ny - 1) * h - 1.0
            past = np.maximum(0.0, q[:, 1] - y1)
            wide = (1 + past / 8.0) ** (1 / 3)
            keep = 1.0 / (1 + past / 7.0) ** (2 / 3) * np.clip((45.0 - past) / 15.0, 0, 1)
            x, y, z = q[:, 0] / wide, np.minimum(q[:, 1], y1), np.maximum(q[:, 2], 1.0 * h) / wide
            z = np.maximum(z, 1.0 * h)
            g = np.stack([(z - o[2]) / h, (y - o[1]) / h, (x - o[0]) / h], 1)
            side = np.minimum.reduce([g[:, 2], nx - 1 - g[:, 2], g[:, 1], nz - 1 - g[:, 0]]) * h
            ins = side > 0
            if not ins.any():
                continue
            g, side, keep, idx = g[ins], side[ins], keep[ins], near[ins]
            i0 = np.rint(g).astype(int)
            way = np.asarray(f["way"][i0[:, 0], i0[:, 1], i0[:, 2]], np.float64)
            hit = way.any(1)
            if hit.any():                            # in the car: out by the shortest way, onto its skin
                mv = way[hit] * h
                p[idx[hit]] += mv[:, ::-1] @ M.T
                g[hit] = i0[hit] + way[hit]
                body[idx[hit]] = True
            i = np.minimum(np.floor(g).astype(int), [nz - 2, ny - 2, nx - 2])
            i = np.maximum(i, 0)
            w = g - i
            u, r, ws = np.zeros((len(g), 3)), np.zeros(len(g)), np.zeros(len(g))
            for a in range(8):
                e = np.array([a >> 2, a >> 1 & 1, a & 1])
                j = i + e
                wt = np.prod(np.where(e, w, 1 - w), 1)
                uu = np.asarray(f["u"][j[:, 0], j[:, 1], j[:, 2]], np.float64)
                wt = wt * (uu != 0).any(1)           # (body cells hold no air)
                u += uu * wt[:, None]
                r += np.asarray(f["r"][j[:, 0], j[:, 1], j[:, 2]], np.float64) * wt
                ws += wt
            still = ws < 1e-3
            ws = np.maximum(ws, 1e-3)
            u, r = u / ws[:, None], r / ws
            k = sp / f["speed"]
            fade = np.clip(side / 1.0, 0, 1) * keep
            w_ = (u * k) @ M.T + V                   # the air as someone at the trackside sees it: still far away
            w_[still] = V
            w_ *= fade[:, None]
            s2 = np.einsum("ni,ni->n", w_, w_) + 1e-6
            r = r * k * fade
            W[idx] += w_ * s2[:, None]
            S[idx] += s2
            stronger = r > G2[idx]
            G2[idx] = np.where(stronger, r, G2[idx])
            # the eddies travel with the wake, at about a third of the car's speed
            drift[idx[stronger]] = 0.3 * O
        m = S > 0
        W[m] /= S[m, None]
        return W, G2, p, drift, body

    def shove(self, p, t, size):
        """What a car does to a whole cloud (dust, smoke), on top of the averaged tunnel air: the nose throws it up and out,
        the body and the pocket of clean air behind it leave a hole of the car's own size, then air is sucked back in and two
        big rolls behind the car curl the cloud closed. -> extra air velocity, how much a puff is being torn up (0-1), rolls' roughness."""
        X, torn, rough = np.zeros((len(p), 3)), np.zeros(len(p)), np.zeros(len(p))
        k0 = float(os.environ.get("LMU_DUST_PUSH", "1.0"))
        for c in self.cars:
            if c is None or k0 <= 0:
                continue
            O, M, V, here = self.pose(c, t)
            sp = float(np.linalg.norm(V))
            if not here or sp < 3.0:
                continue
            q = (p - O) @ M
            y0, y1 = c["f"]["y_range"]
            n = np.flatnonzero((q[:, 1] > y0 - 3.0) & (q[:, 1] < y1 + 60.0) & (np.abs(q[:, 0]) < 7.0) & (q[:, 2] < 6.0))
            if not len(n):
                continue
            x, y, z = q[n, 0], q[n, 1], np.maximum(q[n, 2], 0.0)
            pad = np.minimum(size[n] * 0.9, 0.35)
            # the hole: the car's outline, closing in over a length that grows with speed
            L = 2.0 + 0.09 * sp
            back = np.clip((y - y1) / L, 0, 1)
            shape = np.clip((y - y0 + 0.4) / 1.4, 0, 1) ** 0.5 * (1 - back ** 1.5)
            a, b = np.maximum(shape * 1.05, 1e-3) + pad, np.maximum(shape * 1.2, 1e-3) + pad
            rho = np.sqrt((x / a) ** 2 + (z / b) ** 2) + 1e-6
            rx, rz = x / a ** 2, z / b ** 2 + 0.25 / b          # outwards, with a lift: there's a road underneath
            rn = np.hypot(rx, rz) + 1e-9
            rx, rz = rx / rn, rz / rn
            on = shape > 0.02
            out = np.where(on & (rho < 1), (1 - rho) * np.minimum(a, b) * sp / 0.55, 0.0)
            # bow wave: the nose shoves everything near it, not only what it touches
            bow = np.exp(-((y - (y0 + 0.5)) / 1.5) ** 2) * 0.24 * sp / np.maximum(rho, 1.0) ** 1.6
            # sucked back in behind the pocket
            suck = np.clip((y - y1 - 0.45 * L) / (0.5 * L), 0, 1) * np.exp(-np.maximum(y - y1 - L, 0) / 14.0) * 0.27 * sp * np.clip(rho, 0, 1.5) * np.exp(-np.maximum(rho - 1.6, 0))
            vr = k0 * (out + bow - suck)
            vx, vz = rx * vr, rz * vr
            # two rolls trailing behind: up in the middle, out over the top, down the sides
            tail = np.clip((y - y1 + 1.0) / 2.0, 0, 1) * np.exp(-np.maximum(y - y1, 0) / 20.0)
            wide = 0.75 + 0.03 * np.maximum(y - y1, 0)
            for sgn in (-1, 1):
                dx, dz = x - sgn * wide, z - (0.75 + 0.02 * np.maximum(y - y1, 0))
                d2 = dx * dx + dz * dz
                w = k0 * tail * 0.20 * sp * 0.55 * np.sqrt(d2 + 1e-9) / (d2 + 0.2)
                d1 = np.sqrt(d2 + 1e-9)
                vx += sgn * w * dz / d1
                vz += -sgn * w * dx / d1
            # and it is dragged along a little
            vy = -k0 * tail * 0.12 * sp * np.exp(-rho ** 2 / 4)
            X[n] += np.stack([vx, vy, vz], 1) @ M.T
            torn[n] = np.maximum(torn[n], np.clip(1.6 - rho, 0, 1) * np.clip((y - y0 + 1) / 1.5, 0, 1) * np.exp(-back * 1.0))
            stir = np.clip((y - y1 + 1.0) / 2.0, 0, 1) * np.exp(-np.maximum(y - y1, 0) / 34.0)
            rough[n] = np.maximum(rough[n], 0.13 * sp * stir * np.exp(-np.maximum(np.hypot(x, z - 0.8) - 2.0, 0)))
        return X, torn, rough

    def kick(self, p, t, K, who, dt):
        """How hard each puff of a cloud still churns after a car went by (m/s): the whole cloud is thrown about, hardest
        next to the car, and it keeps rolling long after the car has gone. K, who (which car did it) are kept per puff."""
        K = K * math.exp(-dt / 1.0)
        for i, c in enumerate(self.cars):
            if c is None:
                continue
            O, M, V, here = self.pose(c, t)
            sp = float(np.linalg.norm(V))
            if not here or sp < 3.0:
                continue
            q = (p - O) @ M
            y0, y1 = c["f"]["y_range"]
            away = np.hypot(np.maximum(np.abs(q[:, 0]) - 1.0, 0), np.maximum(q[:, 2] - 1.2, 0))
            along = np.clip((q[:, 1] - y0 + 1.5) / 3.0, 0, 1) * (q[:, 1] < y1 + 7.0)
            k = float(os.environ.get("LMU_DUST_KICK", "1.0")) * 0.15 * sp * along * np.exp(-(away / 3.5) ** 2)
            who = np.where(k > K, i, who)
            K = np.maximum(K, k)
        return K, who

    def step(self, p, v, t, dt, tau, seed_t, sink=0.0, still=None, swirl=1.0, size=None, churn=None):
        """One step of dt seconds: velocities chase the air (tau: slower for heavier bits). Returns p, v, roughness."""
        W, r, p, drift, body = self.at(p, t)
        if size is not None:
            X, self.torn, r2 = self.shove(p, t, size)
            W, r = W + X, np.maximum(r, r2)
        if churn is not None:                        # big rolling eddies through the whole cloud, others for every car
            K, who = churn
            W = W + self.big(p + who[:, None] * np.array([13.7, 5.1, 9.3]), seed_t, np.where(K > 0.05, 5.0, 0.0)) * K[:, None]
        if still is not None:
            W = W + still
        W = W + self.swirl(p - drift, seed_t, r[:, None]) * (r[:, None] * swirl)
        W[:, 2] -= sink
        v = W + (v - W) * np.exp(-dt / tau)[:, None]
        return p + v * dt, v, r

    def substeps(self, p, t):
        """Steps a frame needs: a car may not jump over what it should push aside."""
        s = 1
        for c in self.cars:
            if c is None:
                continue
            O, _M, V, here = self.pose(c, t)
            if here and len(p) and np.min(np.einsum("ni,ni->n", p - O, p - O)) < 12.0 ** 2:
                s = max(s, int(math.ceil(np.linalg.norm(V) / self.fps / 0.18)))
        return min(s, 24)

    def close(self, p, t, m=4.5):
        o = np.zeros(len(p), bool)
        for c in self.cars:
            if c is not None:
                O, _M, _V, here = self.pose(c, t)
                if here:
                    o |= np.einsum("ni,ni->n", p - O, p - O) < m * m
        return o

    def bodies(self, lo, vs, b0, grid, t):
        """Empties the smoke grid (cells of vs metres from lo, starting at cell b0) where a car's body is."""
        shape = np.array(grid.shape)
        for c in self.cars:
            if c is None:
                continue
            O, M, _V, here = self.pose(c, t)
            if not here:
                continue
            i0 = np.maximum(np.floor((O - 2.8 - lo) / vs).astype(int) - b0, 0)
            i1 = np.minimum(np.ceil((O + 2.8 - lo) / vs).astype(int) - b0, shape)
            if (i1 <= i0).any():
                continue
            ax = [lo[a] + (np.arange(i0[a], i1[a]) + b0[a] + 0.5) * vs - O[a] for a in range(3)]
            q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) @ M
            f = c["f"]
            g = np.rint((q - f["o"]) / f["h"]).astype(int)[:, ::-1]
            ok = ((g >= 0) & (g < f["u"].shape[:3])).all(1)
            hit = np.zeros(len(q), bool)
            hit[ok] = np.asarray(f["way"][g[ok, 0], g[ok, 1], g[ok, 2]]).any(1)
            sub = grid[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
            sub[hit.reshape(sub.shape)] = 0

    def road(self, c, p, t):
        """Height of the road under p, from where that car's tyres stand along its own path (hills and banking too)."""
        t = min(max(t, 0), self.n - 1)
        a, b = max(0, int(t) - int(3 * self.fps)), min(self.n, int(t) + int(0.3 * self.fps) + 2)
        st = max(1, (b - a) // 24)
        O = self.cars[c]["O"][a:b:st]
        k = np.argmin(((p[:, None, :2] - O[None, :, :2]) ** 2).sum(-1), 1)
        up = self.cars[c]["M"][a:b:st][k][:, :, 2]
        d = p[:, :2] - O[k][:, :2]
        far = np.maximum(1.0, np.linalg.norm(d, axis=1) / 6.0)
        return O[k][:, 2] - (d * up[:, :2]).sum(1) / np.maximum(0.5, up[:, 2]) / far


def carry(air, c, born, p0, v0, s0, frames, seed=0, tau=0.05, sink=0.05, breeze=(0, 0, 0), flat=False, grow=0.16):
    """Dust or smoke bits from birth to gone. born: frame of each (may be fractional), p0 / v0, s0 size (m), frames life.
    -> [(birth frame, centres (L, 3), sizes (L,), strength (L,))] for the smoke grid."""
    born = np.asarray(born, float)
    N = len(born)
    if not N:
        return []
    r = np.random.default_rng(seed)
    b0 = np.ceil(born).astype(int)
    first, end = int(b0.min()), min(int((b0 + frames).max()), air.n + 1)      # (nothing is seen after the shot)
    p, v, s = p0.copy(), v0.copy(), s0.copy()
    C, Z = np.zeros((end - first + 1, N, 3), np.float32), np.zeros((end - first + 1, N), np.float32)
    ta = tau * np.exp(r.normal(0, 0.4, N))
    br = np.asarray(breeze, float)
    dt = 1.0 / air.fps
    cc = air.compiled()
    if cc:
        a_ = [np.ascontiguousarray(x, np.float64) for x in (born, p0, v0, s0, ta, br)]
        i_ = [np.ascontiguousarray(x, np.int64) for x in (b0, frames)]
        d_ = ctypes.c_double
        cc["L"].carry(cc["cars"], cc["n"], cc["own"][c], air.n, d_(air.fps), ctypes.byref(cc["swirl"]), ctypes.byref(cc["big"]), ctypes.c_long(N), _ptr(a_[0]), _ptr(i_[0]),
                      _ptr(a_[1]), _ptr(a_[2]), _ptr(a_[3]), _ptr(i_[1]), _ptr(a_[4]), _ptr(a_[5]), d_(sink), d_(grow), int(flat), first, end,
                      d_(float(os.environ.get("LMU_DUST_PUSH", "1.0"))), d_(float(os.environ.get("LMU_DUST_KICK", "1.0"))), _ptr(C), _ptr(Z), native.THREADS)
        return _lives(b0, frames, first, end, C, Z)
    K, who = np.zeros(N), np.zeros(N)
    for f in range(first, end + 1):
        # (born between two frames: it flies the rest of the way to this one)
        fresh = np.flatnonzero((b0 == f) & (b0 - born > 1e-6))
        if len(fresh):
            q, w, _ = air.step(p[fresh], v[fresh], f - 0.5, float(np.mean(b0[fresh] - born[fresh])) * dt, ta[fresh], f * dt, sink, br, size=s[fresh])
            p[fresh], v[fresh] = q, w
        on = np.flatnonzero((b0 <= f) & (f < b0 + frames))
        if not len(on):
            continue
        C[f - first, on], Z[f - first, on] = p[on], s[on]
        # tiny steps only for what a car is right on top of; the rest of the cloud drifts in two
        now, hot = on, air.close(p[on], f, 11.0)
        for on, m in ((now[hot], air.substeps(p[now[hot]], f)), (now[~hot], 2)):
            if not len(on):
                continue
            for i in range(m):
                K[on], who[on] = air.kick(p[on], f + (i + 0.5) / m, K[on], who[on], dt / m)
                q, w, rough = air.step(p[on], v[on], f + (i + 0.5) / m, dt / m, ta[on], (f + i / m) * dt, sink, br, size=s[on], churn=(K[on], who[on]))
                s[on] += (grow + 0.03 * rough) * dt / m * (1.0 / (1 + s[on] / 0.5))
                # a puff the car goes through is torn into small bits (its dust is spread by the eddies, not by getting bigger)
                s[on] += (np.minimum(s[on], 0.11) - s[on]) * np.clip(air.torn * dt / m / 0.03, 0, 1)
                # a puff rests on the road, but close to a car it has to fit under its nose and floor
                g = air.road(c, q, f) + np.where(air.close(q, f), 0.02, (0.35 if flat else 0.5) * s[on])
                low = q[:, 2] < g
                q[low, 2] = g[low]
                w[low, 2] = np.maximum(w[low, 2], 0)
                if flat:                                 # tyre smoke clings to the road until a car stirs it up
                    w[:, 2] *= np.exp(-dt / m / 0.3)
                p[on], v[on] = q, w
    return _lives(b0, frames, first, end, C, Z)


def _lives(b0, frames, first, end, C, Z):
    """The frames each bit is there: (birth frame, centres, sizes, strength)"""
    out = []
    for i in range(len(b0)):
        a, L = b0[i] - first, int(frames[i])
        m = min(L, end + 1 - int(b0[i]))
        if m < 1:
            continue
        t = np.arange(m, dtype=np.float32)
        out.append((int(b0[i]), C[a:a + m, i], Z[a:a + m, i], np.minimum(1, (t + 1) / 2) * (1 - t / L) ** 1.3))
    return out


def scrape(air, c, k, n, end, lean, rng):
    """n points of the car's floor that touch the road first at that end ("front" / "middle" / "rear"), in the world, at frame k.
    lean: -1..1, the side that is pressed down (+ = the car's left as the tunnel's +x)."""
    car = air.cars[c]
    pts = np.array(car["f"]["scrape"].get(end) or car["f"]["scrape"].get("middle") or [[0, 0, 0.04]])
    w = np.exp(1.6 * lean * pts[:, 0] / 0.5)
    q = pts[rng.choice(len(pts), n, p=w / w.sum())] + rng.normal(0, [0.02, 0.03, 0], (n, 3))
    q[:, 2] = 0.012                                    # on the road: that is what bottoming out means
    O, M, V, _ = air.pose(car, k)
    return O + q @ M.T, V


def fly(air, c, k, p, v, frames, rng, tau=0.16, grav=1.0, bounce=0.4, skip=0.85, scatter=0.8, swirl=1.0, trail=0.0, v_ref=None, points=8, curl=0.0):
    """Sparks, stones, bits of rubber from frame k: thrown, carried by the air of every car near, bouncing along the road.
    -> positions, velocities (L + 1, N, 3). With trail (seconds): instead the line each bit draws on film in that time,
    seen from the car (v_ref): (L + 1, N, points, 3), head first. It bends the way the bit really flew."""
    N, dt = len(p), 1.0 / air.fps
    frames[:] = np.minimum(frames, max(2, air.n + 1 - int(k)))
    L = int(np.max(frames))
    P, U = np.zeros((L + 1, N, 3)), np.zeros((L + 1, N, 3))
    ta = tau * np.exp(rng.normal(0, 0.45, N))
    hist = [(0.0, p.copy())]
    # chips are jagged and spin, so each weaves its own way (curl = sideways m/s of the weave); the line bends, the plume stays together
    a1, a2 = rng.normal(size=(2, N, 3)) * [1.0, 0.4, 1.0]
    om, ph = rng.uniform(30, 75, (N, 1)) * rng.choice([-1, 1], (N, 1)), rng.uniform(0, 2 * np.pi, (N, 1))
    amp = curl * rng.gamma(2.0, 0.35, (N, 1))
    for f in range(L + 1):
        P[f], U[f] = p, v
        m = max(2, air.substeps(p, k + f))
        for i in range(m):
            p, v, _ = air.step(p, v, k + f + (i + 0.5) / m, dt / m, ta, (k + f) * dt, swirl=swirl)
            v[:, 2] -= 9.81 * grav * dt / m
            if curl:
                th = om * (f + i / m) * dt + ph
                v = v + (a1 * np.cos(th) + a2 * np.sin(th)) * np.abs(om) * amp * (dt / m)
            g = air.road(c, p, k + f) + 0.008
            low = p[:, 2] < g
            if low.any():
                p[low, 2] = g[low]
                v[low] *= [skip, skip, -bounce]
                v[low, 2] = np.abs(v[low, 2]) + rng.uniform(0, scatter, int(low.sum()))
            hist.append(((f + (i + 1) / m) * dt, p.copy()))
    if not trail:
        return P, U
    ht, hp = np.array([h[0] for h in hist]), np.stack([h[1] for h in hist])
    back = np.linspace(0, trail, points)
    out = np.zeros((L + 1, N, points, 3))
    for f in range(L + 1):
        for j, b in enumerate(back):
            t = max(0.0, f * dt - b)
            i = min(max(int(np.searchsorted(ht, t)) - 1, 0), len(ht) - 2)
            w = (t - ht[i]) / max(1e-9, ht[i + 1] - ht[i])
            out[f, :, j] = hp[i] * (1 - w) + hp[i + 1] * w + v_ref * (f * dt - t)
    return out


def streaks(P, U, v_ref, frames, blur, min_len, vec, lead=0):
    """fly()'s result as (head, tail) per particle and frame, for the renderer's bursts."""
    out = []
    rel = U - v_ref
    n = np.linalg.norm(rel, axis=2, keepdims=True)
    T = P - rel / np.maximum(n, 1e-6) * np.maximum(n * blur, min_len)
    for i in range(P.shape[1]):
        out.append([None] * lead + [(vec(P[f, i]), vec(T[f, i])) for f in range(int(frames[i]))])
    return out
