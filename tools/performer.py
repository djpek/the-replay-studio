"""People who do a job: they walk with recorded steps to where they're needed, and their hands, feet and back are placed by
working out the joints (two-bone reach for arms and legs).  Everything for many moments at once.
A figure looks along -y at yaw 0; yaw turns it about z.  Places are in metres, in whatever axes the job is told in."""
import math
import numpy as np
import bpy
from mathutils import Matrix

import crowd_real

_S = {}


def nrm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(d, p):
    """axes from a direction and the side its joint bends to (K x 3 each)"""
    z = nrm(d)
    x = nrm(p - (p * z).sum(-1, keepdims=True) * z)
    return np.stack([x, np.cross(z, x), z], -1)


def rz(a):
    c, s, o = np.cos(a), np.sin(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, o + 1], -1)], -2)


def quats(R):
    """rotation matrices (K x 3 x 3) -> quaternions w x y z, continuous"""
    K = len(R)
    m = R
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                  1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    k = t.argmax(1)
    s = np.sqrt(np.maximum(t[np.arange(K), k], 1e-12)) * 2
    a = np.stack([np.stack([s / 4, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 1, 0] - m[:, 0, 1]) / s], 1),
                  np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s, s / 4, (m[:, 0, 1] + m[:, 1, 0]) / s, (m[:, 0, 2] + m[:, 2, 0]) / s], 1),
                  np.stack([(m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 0, 1] + m[:, 1, 0]) / s, s / 4, (m[:, 1, 2] + m[:, 2, 1]) / s], 1),
                  np.stack([(m[:, 1, 0] - m[:, 0, 1]) / s, (m[:, 0, 2] + m[:, 2, 0]) / s, (m[:, 1, 2] + m[:, 2, 1]) / s, s / 4], 1)])
    q = a[k, np.arange(K)]
    q = nrm(q)
    return q * np.cumprod(np.r_[1.0, np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)])[:, None]


def qmat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


class Skeleton:
    def __init__(self, g):
        rig = crowd_real.library()["ob"]["rig_" + g]
        B = rig.data.bones
        self.names = [b.name for b in B]
        self.i = {n[6:]: k for k, n in enumerate(self.names)}
        self.par = [self.names.index(b.parent.name) if b.parent else -1 for b in B]
        M = np.array([np.array(b.matrix_local) for b in B])
        self.R, self.p = M[:, :3, :3], M[:, :3, 3]
        self.o = np.array([self.R[q].T @ (self.p[k] - self.p[q]) if q >= 0 else self.p[k] for k, q in enumerate(self.par)])
        self.rel = np.array([self.R[q].T @ self.R[k] if q >= 0 else self.R[k] for k, q in enumerate(self.par)])
        self.clip = {}
        self.body = [k for k, q in enumerate(self.names) if "Finger" not in q]      # (nothing hangs on the fingers: they're left out until the end)
        self.under = {}
        for b in self.body:
            L = [b]
            for k in self.body:
                if k > b and self.par[k] in L:
                    L.append(k)
            self.under[b] = L

    def pose(self, name, t):
        """the clip's local turns (K x bones x 3 x 3) and where its pelvis is, at times t (s), round and round"""
        if name not in self.clip:
            ac = crowd_real.library()["act"][name]
            fs = ac.layers[0].strips[0].channelbags[0].fcurves
            n = int(ac.frame_range[1]) + 1
            Q = np.tile([1.0, 0, 0, 0], (n, len(self.names), 1))
            P = np.zeros((n, 3))
            for f in fs:
                b = f.data_path.split('"')[1]
                v = [f.evaluate(k) for k in range(n)]
                if f.data_path.endswith("location"):
                    P[:, f.array_index] = v
                else:
                    Q[:, self.names.index(b), f.array_index] = v
            self.clip[name] = (nrm(Q), P)
        Q, P = self.clip[name]
        n = len(Q) - 1
        x = (np.asarray(t) * 30.0) % n
        a = x.astype(int)
        w = (x - a)[:, None]
        q0, q1 = Q[a], Q[a + 1]
        q1 = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -q1, q1)
        q = nrm(q0 * (1 - w[..., None]) + q1 * w[..., None])
        # (the pelvis' own place is kept in its bone's axes)
        return qmat(q), self.p[0] + (P[a] * (1 - w) + P[a + 1] * w) @ self.R[0].T


def skeleton(g):
    if g not in _S:
        _S[g] = Skeleton(g)
    return _S[g]


def mix(A, B, w):
    """between two sets of turns (K x n x 3 x 3), w K"""
    K, n = A.shape[:2]
    a, b = quats_all(A), quats_all(B)
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    return qmat(nrm(a * (1 - w[:, None, None]) + b * w[:, None, None]))


def quats_all(A):
    K, n = A.shape[:2]
    out = np.empty((K, n, 4))
    for j in range(n):
        out[:, j] = quats(A[:, j])
    return out


def ease(t, a, b):
    x = np.clip((t - a) / max(1e-6, b - a), 0, 1)
    return x * x * (3 - 2 * x)


def track(t, keys):
    """keys [(time, value)] -> value at each t. It flows through the keys and only stands still where two are the same or it turns back
    (monotone cubics), so a movement doesn't stop and start at every one of them."""
    T = np.array([k[0] for k in keys], float)
    V = np.array([k[1] for k in keys], float)
    V = V.reshape(len(T), -1)
    t = np.asarray(t, float)
    if len(T) == 1:
        return np.repeat(V, len(t), 0).squeeze()
    h = np.maximum(np.diff(T), 1e-6)[:, None]
    d = np.diff(V, axis=0) / h
    m = np.zeros_like(V)
    if len(T) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[:-1] * d[1:] > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0)
    i = np.clip(np.searchsorted(T, t, "right") - 1, 0, len(T) - 2)
    x = np.clip((t - T[i]) / h[i, 0], 0, 1)[:, None]
    a, b, H = V[i], V[i + 1], h[i]
    out = (2 * x ** 3 - 3 * x ** 2 + 1) * a + (x ** 3 - 2 * x ** 2 + x) * H * m[i] + (3 * x ** 2 - 2 * x ** 3) * b + (x ** 3 - x ** 2) * H * m[i + 1]
    return out[:, 0] if out.shape[1] == 1 else out


class Performer:
    """One person over the times t (s). path: [(time, x, y)] where they stand and walk; face: [(time, yaw)] for when they stand."""

    def __init__(self, t, path, face, g="m", seed=0, idle=None, seats=(), held=()):
        self.t, self.S, self.seed = np.asarray(t, float), skeleton(g), int(seed)
        S = self.S
        K = len(self.t)
        rng = np.random.default_rng(seed)
        T = np.array([p[0] for p in path], float)
        XY = np.array([p[1:3] for p in path], float)
        fine = np.linspace(self.t[0] - .5, self.t[-1] + .5, max(20, int((self.t[-1] - self.t[0] + 1) * 30)))
        x = np.stack([np.interp(fine, T, XY[:, k]) for k in (0, 1)], 1)
        k = 9                                                    # they get going and stop, and cut corners a bit
        ker = np.hanning(k + 2)[1:-1]
        ker /= ker.sum()
        for _ in range(2):
            x = np.stack([np.convolve(np.pad(x[:, j], k // 2, "edge"), ker, "valid") for j in (0, 1)], 1)
        v = np.gradient(x, fine, axis=0)
        sp = np.linalg.norm(v, axis=1)
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        self.xy = np.stack([np.interp(self.t, fine, x[:, j]) for j in (0, 1)], 1)
        go = np.interp(self.t, fine, np.clip(sp / .7, 0, 1))
        speed = np.interp(self.t, fine, sp)
        # which way they look: where they go, or as told
        yaw_m = np.unwrap(np.arctan2(v[:, 0], -v[:, 1]))
        told = np.interp(fine, [f[0] for f in face], np.unwrap([f[1] for f in face])) if len(face) > 1 else np.full(len(fine), face[0][1])
        w = np.clip((sp - .15) / .5, 0, 1)
        told_ = np.zeros(len(fine))                              # held [(from, to)]: carrying something with somebody, also backwards
        for a, b in held:
            told_ = np.maximum(told_, ease(fine, a - .3, a + .1) * (1 - ease(fine, b - .1, b + .3)))
        e = np.flatnonzero(np.diff(np.r_[False, sp > .22, False].astype(int)))      # only a step or two: he doesn't turn round for that
        for q0, q1 in zip(e[::2], e[1::2]):
            q1 = min(q1, len(fine) - 1)
            way_ = x[q1] - x[q0]
            if dist[q1] - dist[q0] < 1.25 and np.linalg.norm(way_) > .05:
                m_ = (q0 + q1) // 2
                off = abs(math.remainder(math.atan2(way_[0], -way_[1]) - told[m_], 2 * math.pi))
                if off > .9:
                    told_ = np.maximum(told_, ease(fine, fine[q0] - .25, fine[q0] - .05) * (1 - ease(fine, fine[q1] + .05, fine[q1] + .25)))
        w = w * (1 - told_)
        d = np.stack([np.sin(yaw_m) * w + np.sin(told) * (1 - w), np.cos(yaw_m) * w + np.cos(told) * (1 - w)], 1)
        ker = np.hanning(17)[1:-1]
        ker /= ker.sum()
        d = np.stack([np.convolve(np.pad(d[:, j], 7, "edge"), ker, "valid") for j in (0, 1)], 1)
        yaw = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        go_ = yaw.copy()                                         # nobody turns faster than a person can: he begins a bit early and ends late
        dt = fine[1] - fine[0]
        for q in range(1, len(yaw)):
            ahead = yaw[min(len(yaw) - 1, q + int(.16 / dt))]
            go_[q] = go_[q - 1] + min(5.6 * dt, max(-5.6 * dt, (ahead - go_[q - 1]) * min(1, 9 * dt)))
        ker = np.hanning(max(3, int(.22 / dt)) + 2)[1:-1]
        yaw = np.convolve(np.pad(go_, (len(ker) // 2, len(ker) - 1 - len(ker) // 2), "edge"), ker / ker.sum(), "valid")
        self.yaw = np.interp(self.t, fine, yaw)
        if told_.max() > .5:
            ahead = v[:, 0] * np.sin(yaw) - v[:, 1] * np.cos(yaw)
            back = np.where((told_ > .5) & (ahead < -.2 * sp), -1.0, 1.0)
            dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1) * back[1:])])
        def stride(kind, least):
            C = crowd_real.clips(g, kind)
            C = [c for c in C if c["speed"] > least] or C
            c = C[rng.integers(len(C))]
            step = c["speed"] * c["len"] / 30.0                  # metres in one round of the clip
            return S.pose(c["name"], np.interp(self.t, fine, dist) / max(.2, step) * c["len"] / 30.0)
        Lw, Pw = stride("walk", .9)
        if sp.max() > 2.2:
            Lr, Pr = stride("run", 1.8)
            fast = np.interp(speed, [2.0, 2.9], [0, 1])
            Lw, Pw = mix(Lw, Lr, fast), Pw * (1 - fast[:, None]) + Pr * fast[:, None]
        I = crowd_real.clips(g, "idle")
        i_ = I[rng.integers(len(I))]["name"] if idle is None else idle
        Li, Pi = S.pose(i_, self.t + rng.uniform(0, 9))
        Pi, Pw = Pi * [0, 0, 1], Pw * [.3, .3, 1]
        self.L = mix(Li, Lw, go)
        self.pel = Pi * (1 - go[:, None]) + Pw * go[:, None]
        for a, b in seats:
            self.sit(a, b, rng, g)
        self.still = 1 - go
        self.speed = speed
        self.fk()

    def sit(self, a, b, rng, g):
        """on a chair from a to b (s): it lets itself down before a and gets up from b on, the chair is .43 m behind where it stands"""
        S, t = self.S, self.t
        c = crowd_real.clips(g, "sit")
        c = c[rng.integers(len(c))]
        dn, up = crowd_real.clips(g, "sitdown")[0], crowd_real.clips(g, "standup")[0]
        nd, nu = (dn["len"] - 1) / 30.0, (up["len"] - 1) / 30.0
        Ls, Ps = S.pose(c["name"], t + rng.uniform(0, 9))
        Ld, Pd = S.pose(dn["name"], np.clip(t - (a - nd), 0, nd - .02))
        Lu, Pu = S.pose(up["name"], np.clip(t - b, 0, nu - .02))
        _x, d0 = S.pose(dn["name"], np.array([0.0]))
        _x, u1 = S.pose(up["name"], np.array([nu - .03]))
        Pd, Pu = Pd - d0 * [1, 1, 0], Pu - u1 * [1, 1, 0]
        Ps = Ps * [0, 0, 1] + [0, .43, 0]
        k = ease(t, a - .15, a + .25)
        L, P = mix(Ld, Ls, k), Pd * (1 - k[:, None]) + Ps * k[:, None]
        k = ease(t, b, b + .35)
        L, P = mix(L, Lu, k), P * (1 - k[:, None]) + Pu * k[:, None]
        w = ease(t, a - nd, a - nd + .35) * (1 - ease(t, b + nu - .35, b + nu))
        self.L = mix(self.L, L, w)
        self.pel = self.pel * (1 - w[:, None]) + P * w[:, None]

    # ------------------------------------------------------------ joints -> places
    def fk(self, of=None):
        """of: only this bone and what hangs on it"""
        S = self.S
        K = len(self.t)
        n = len(S.names)
        if not hasattr(self, "W"):
            self.W, self.P = np.zeros((K, n, 3, 3)), np.zeros((K, n, 3))
        for b in S.body if of is None else S.under[of]:
            q = S.par[b]
            if q < 0:
                self.W[:, b] = S.R[b] @ self.L[:, b]
                self.P[:, b] = self.pel
            else:
                self.W[:, b] = self.W[:, q] @ S.rel[b] @ self.L[:, b]
                self.P[:, b] = self.P[:, q] + np.einsum("kij,j->ki", self.W[:, q], S.o[b])

    def _set(self, b, W, w):
        """bone b gets the turn W (in the figure's own axes) by the share w; what hangs on it is worked out again"""
        S = self.S
        q = S.par[b]
        base = (self.W[:, q] @ S.rel[b]) if q >= 0 else np.repeat(S.R[b][None], len(W), 0)
        L = np.swapaxes(base, 1, 2) @ W
        self.L[:, b:b + 1] = mix(self.L[:, b:b + 1], L[:, None], w)
        self.fk(b)

    def own(self, X):
        """places in the job's axes -> the figure's own"""
        d = np.asarray(X, float) - np.c_[self.xy, np.zeros(len(self.t))]
        return np.einsum("kji,kj->ki", rz(self.yaw), d)

    # ------------------------------------------------------------ what a job asks for
    def _spells(self, on, least, slow):
        """yes/no over the time -> 0..1 that takes `slow` seconds to change; spells shorter than `least` seconds are left out"""
        t = self.t
        fine = np.arange(t[0] - 1, t[-1] + 1, 1 / 60)
        b = np.interp(fine, t, np.asarray(on, float)) > .5
        for v in (False, True):                                  # short gaps go first, then short spells
            e = np.flatnonzero(np.diff(np.r_[v, b, v].astype(int)))
            for q0, q1 in zip(e[::2], e[1::2]):
                if q1 - q0 < least * 60 and q0 > 0 and q1 < len(b):
                    b[q0:q1] = v
        k = np.hanning(max(3, int(slow * 60)) + 2)[1:-1]
        x = np.convolve(np.pad(b.astype(float), (len(k) // 2, len(k) - 1 - len(k) // 2), "edge"), k / k.sum(), "valid")
        return np.interp(t, fine, x)

    def _planted(self, c, yaw, far=.13, turn=.42, took=.34):
        """where he put himself down (places and heading over the time): it stays until he has moved `far` or turned `turn`, then he
        shuffles there. Also 0..1..0 through every shuffle."""
        t = self.t
        fine = np.arange(t[0], t[-1] + 1 / 60, 1 / 60)
        X = np.stack([np.interp(fine, t, c[:, 0]), np.interp(fine, t, c[:, 1]), np.interp(fine, t, yaw)], 1)
        out, up = np.empty_like(X), np.zeros(len(X))
        n, i, at = int(took * 60), 0, X[0].copy()
        while i < len(X):
            d = X[i] - at
            if math.hypot(d[0], d[1]) > far or abs(d[2]) > turn:
                to, m = X[min(len(X) - 1, i + n)].copy(), min(n, len(X) - i)
                u = (np.arange(m) + 1) / n
                e = (u * u * (3 - 2 * u))[:, None]
                out[i:i + m] = at * (1 - e) + to * e
                up[i:i + m] = np.sin(np.pi * u)
                at, i = to, i + m
            else:
                out[i] = at
                i += 1
        return np.stack([np.interp(t, fine, out[:, k]) for k in range(3)], 1), np.interp(t, fine, up)

    def crouch(self, down, lean, w, knee=True, lead=None, hands=()):
        """down: metres the hips go down, lean: how far the back leans forward (rad). He takes a step: one foot goes forward, the other
        back; from .3 m down on he kneels, the back knee on the ground and its toes bent. lead: the foot in front ('L', 'R').
        hands: [('L' or 'R', places, share)] what he'll reach for afterwards: he leans in when it's too far away."""
        S, t = self.S, self.t
        K = len(t)
        feet = {s: (self.P[:, S.i[f"{s} Foot"]].copy(), self.W[:, S.i[f"{s} Foot"]].copy()) for s in "LR"}
        down, lean, w = (np.broadcast_to(np.asarray(v, float), K) for v in (down, lean, w))
        lead = lead or "LR"[self.seed % 2]
        back = "R" if lead == "L" else "L"
        calm = self.speed < .42
        pose = self._spells(calm & (np.maximum(down, .25 * lean) * w > .03), .35, .42)
        kn = self._spells(calm & (down * w > .285), .5, .60) if knee else np.zeros(K)
        r = np.random.default_rng(self.seed + 77)
        sway = lambda a: sum(np.sin(t * f + p) * k for f, p, k in zip(r.uniform(.7, 4.2, 4), r.uniform(0, 6.3, 4), (.42, .28, .18, .12))) * a * w
        lean = lean + sway(.05)
        deep = down * w
        self.pel = self.pel + np.stack([sway(.012), deep * .42 + .07 * np.sin(np.clip(lean, 0, 1.3)) * w * (1 - kn) + sway(.010), -deep], 1)

        def tl(a):
            c, s_ = np.cos(a), np.sin(a)
            o, e = np.zeros_like(c), np.ones_like(c)
            return np.stack([np.stack([e, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)      # nose down: about x
        one = np.ones(K)
        a0 = lean * w * (.52 * (1 - kn) + .30 * kn)              # bent over: from the hips; on a knee: a round back
        self.fk()
        for b in ("Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Head"):      # no looking round and leaning on one leg while he works
            self._set(S.i[b], np.repeat(S.R[S.i[b]][None], K, 0), .85 * np.clip(w * 1.6, 0, 1))
        self._set(S.i["Pelvis"], tl(a0) @ self.W[:, S.i["Pelvis"]], one)
        for b, q in (("Spine", .15), ("Spine1", .24), ("Spine2", .24)):
            self._set(S.i[b], tl(lean * w * (q * (1 - kn) + (q + .06) * kn)) @ self.W[:, S.i[b]], one)
        # ---- where the hips are, and the feet round them
        l1, l2 = (float(np.linalg.norm(S.p[S.i[f"L {q}"]] - S.p[S.i[f"L {p}"]])) for p, q in (("Thigh", "Calf"), ("Calf", "Foot")))
        kz, foot = .060, float(S.p[S.i["L Foot"]][2])
        hip = (self.P[:, S.i["L Thigh"]] + self.P[:, S.i["R Thigh"]]) / 2
        h = np.interp(down, [.28, .42, .55, .75], [.455, .445, .385, .28])
        self.pel = self.pel + np.outer((h - self.P[:, S.i[f"{back} Thigh"], 2]) * kn, [0, 0, 1.0])
        yaw = self.yaw
        c = self.xy + np.stack([np.cos(yaw) * hip[:, 0] - np.sin(yaw) * hip[:, 1], np.sin(yaw) * hip[:, 0] + np.cos(yaw) * hip[:, 1]], 1)
        put, up = self._planted(c, yaw)
        dy = np.sqrt(np.maximum(0, l1 ** 2 - (h - kz) ** 2))     # the knee under the hips, or in front of them when he sits back
        bz = foot + .068
        by = np.sqrt(l2 ** 2 - (bz - kz) ** 2) - dy
        rel = put[:, 2] - yaw
        cr, sr = np.cos(rel), np.sin(rel)

        def own(x, y, z):
            """places round where he put himself -> the figure's own axes"""
            u = np.stack([cr * x - sr * y, sr * x + cr * y], 1)
            d = put[:, :2] - self.xy
            return np.c_[u + np.stack([np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1], -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]], 1), np.broadcast_to(z, K)]

        def step(x, a, b):
            x = np.clip((x - a) / (b - a), 0, 1)
            return x * x * (3 - 2 * x)
        goal = {}
        for s in "LR":
            m = 1.0 if s == "L" else -1.0
            front = s == lead
            k_ = step(kn, 0, .6) if front else step(kn, .3, 1)
            p_ = step(pose, 0, .6) if front else step(pose, .35, 1)
            if front:
                y, z, pitch = -.17 * (1 - k_) - (.355 + .03 * dy / l1) * k_, foot + 0 * k_, 0 * k_
                x = m * (.135 * (1 - k_) + .150 * k_)
            else:
                y, z, pitch = .19 * (1 - k_) + by * k_, foot + .030 * (1 - k_) + (bz - foot) * k_, .24 * (1 - k_) + 1.06 * k_
                x = m * (.125 * (1 - k_) + .115 * k_)
            hop = .055 * np.sin(np.pi * p_) + .045 * np.sin(np.pi * k_) * p_ + .022 * up * p_
            T = own(x, y, z + hop)
            turn_ = rz(rel + m * (.20 if front else .06))
            W = turn_ @ tl(pitch) @ S.R[S.i[f"{s} Foot"]]
            P0, W0 = feet[s]
            T = P0 * (1 - p_[:, None]) + T * p_[:, None]
            W = mix(W0[:, None], W[:, None], p_)[:, 0]
            goal[s] = (T, W, k_, p_, turn_, pitch, front, m)
        if len(hands):
            arm = sum(float(np.linalg.norm(S.p[S.i[f"L {q}"]] - S.p[S.i[f"L {p}"]])) for p, q in (("UpperArm", "Forearm"), ("Forearm", "Hand"))) * .975 + .03
            soft = np.hanning(9)[1:-1] / np.hanning(9).sum()
            smooth = lambda v: np.convolve(np.pad(v, 3, "edge"), soft, "valid")
            want = [(S.i[f"{s} UpperArm"], self.own(X), np.broadcast_to(np.asarray(v, float), K) * np.clip(w * 2, 0, 1)) for s, X, v in hands]

            def short():
                """how far, and which way, the shoulders are too far away"""
                self.fk()
                o = np.zeros((K, 3))
                for q, T, v in want:
                    d = T - self.P[:, q]
                    D = np.linalg.norm(d, axis=1)
                    e = d * (np.clip(1 - arm / np.maximum(D, 1e-6), 0, 1) * v)[:, None]
                    o = np.where(np.abs(e) > np.abs(o), e, o)
                return o
            for _ in range(2):                                   # first the back
                o = short()
                piv = self.P[:, S.i["Spine"]]
                sh = (self.P[:, S.i["L UpperArm"]] + self.P[:, S.i["R UpperArm"]]) / 2 - piv
                g = np.stack([np.zeros(K), -sh[:, 2], sh[:, 1]], 1)
                more = smooth(np.clip((o * g).sum(1) / np.maximum((g * g).sum(1), .05), -.10, .22))
                for b in ("Spine", "Spine1", "Spine2"):
                    self._set(S.i[b], tl(more / 3) @ self.W[:, S.i[b]], one)
            ahead = np.zeros(K)
            for _ in range(3):                                   # then the hips
                o = short() * [.9, .9, .35 * 1.0]
                o[:, 0] = np.clip(o[:, 0], -.10, .10)
                go = smooth(np.clip(ahead - o[:, 1], -.10, .26)) - ahead
                ahead = ahead + go
                self.pel = self.pel + np.stack([smooth(o[:, 0]), -go, smooth(np.clip(o[:, 2], -.12, .02)) * (1 - kn)], 1)
            self.pel[:, 2] += (np.sqrt(np.maximum(.01, l1 ** 2 - (ahead - dy) ** 2)) - (h - kz)) * kn      # the knee stays where it is
        # never further than the legs are long
        self.fk()
        low = np.zeros(K)
        for s, (T, *_q) in goal.items():
            A = self.P[:, S.i[f"{s} Thigh"]]
            flat = np.linalg.norm((T - A)[:, :2], axis=1)
            low = np.maximum(low, A[:, 2] - T[:, 2] - np.sqrt(np.maximum(.01, ((l1 + l2) * .985) ** 2 - flat ** 2)))
        k_ = np.hanning(9)[1:-1]
        low = np.convolve(np.pad(np.maximum(low, 0), 3, "edge"), k_ / k_.sum(), "valid") * np.minimum(1, w * 3)
        self.pel = self.pel - np.outer(low, [0, 0, 1.0])
        self.fk()
        for s, (T, W, k_, p_, turn_, pitch, front, m) in goal.items():
            pole = np.stack([m * (.30 * (1 - k_) + (.20 if front else .05) * k_), -np.ones(K), .15 * (1 - k_) + (.5 if front else -1.2) * k_], 1)
            a, b, c_ = (S.i[f"{s} {n}"] for n in ("Thigh", "Calf", "Foot"))
            self._two(a, b, c_, self.P[:, a], T, pole, np.maximum(p_, (w > .02) * 1.0), W)
            if not front:                                        # the toes stay flat on the ground
                q = S.i[f"{s} Toe0"]
                self._set(q, turn_ @ tl(.10 * pitch) @ S.R[q], p_)

    def _two(self, a, b, c, A, target, pole, w, end=None):
        """bones a, b (and the end c) bend so that c gets to `target`; pole: where the joint points"""
        S = self.S
        l1, l2 = np.linalg.norm(S.p[b] - S.p[a]), np.linalg.norm(S.p[c] - S.p[b])
        d = target - A
        D = np.linalg.norm(d, axis=1, keepdims=True)
        D_ = np.clip(D, abs(l1 - l2) + .02, (l1 + l2) * .995)
        u = d / np.maximum(D, 1e-6)
        ca = np.clip((l1 ** 2 + D_ ** 2 - l2 ** 2) / (2 * l1 * D_), -1, 1)
        x = nrm(pole - (pole * u).sum(1, keepdims=True) * u)
        el = A + u * ca * l1 + x * np.sqrt(np.maximum(0, 1 - ca ** 2)) * l1
        T = A + u * D_
        r1, r2 = S.p[b] - S.p[a], S.p[c] - S.p[b]
        rp = np.array([0, 1.0, 0]) if S.p[a][2] > 1.1 else np.array([0, -1.0, 0])      # elbows bend back, knees forward
        for bone, dirn, rd in ((a, el - A, r1), (b, T - el, r2)):
            F0 = frame(rd[None], rp[None])[0]
            self._set(bone, frame(dirn, pole) @ F0.T @ S.R[bone], w)
        if end is not None:
            self._set(c, end, w)

    def reach_leg(self, s, target, W, w):
        S = self.S
        a, b, c = (S.i[f"{s} {n}"] for n in ("Thigh", "Calf", "Foot"))
        out = (1 if s == "L" else -1) * .30
        pole = np.repeat(np.array([[out, -1.0, .15]]), len(self.t), 0)
        self._two(a, b, c, self.P[:, a], target, pole, w, W)

    def reach(self, s, X, w, point=None, elbow=(0, .55, -.8)):
        """hand s ('L', 'R') to the places X (job's axes) by the share w. point: which way the fingers go (job's axes)"""
        S = self.S
        t = self.own(X)
        w = np.broadcast_to(np.asarray(w, float), len(self.t))
        a, b, c = (S.i[f"{s} {n}"] for n in ("UpperArm", "Forearm", "Hand"))
        # the shoulder goes along with a far reach
        q, sh = S.i[f"{s} Clavicle"], self.P[:, a]
        u, v = nrm(sh - self.P[:, q]), nrm(t - self.P[:, q])
        ax = np.cross(u, v)
        sn = np.linalg.norm(ax, axis=1)
        an = np.minimum(.5 * np.arctan2(sn, (u * v).sum(1)), .42) * np.clip((np.linalg.norm(t - sh, axis=1) - .34) / .18, 0, 1) * w
        ax = ax / np.maximum(sn, 1e-6)[:, None] * np.sin(an / 2)[:, None]
        self._set(q, qmat(np.c_[np.cos(an / 2), ax]) @ self.W[:, q], np.ones(len(self.t)))
        pole = np.repeat(np.array([[(1 if s == "L" else -1) * .30 + elbow[0], elbow[1], elbow[2]]]), len(self.t), 0)
        end = None
        if point is not None:
            d = np.einsum("kji,kj->ki", rz(self.yaw), np.broadcast_to(np.asarray(point, float), t.shape))
            r = nrm(S.R[c][:, 1][None])                          # a bone goes along its own y
            up = np.broadcast_to([0, 0, 1.0], d.shape)
            F0 = frame(r, np.array([[0, 1.0, .2]]))[0]
            end = frame(d, up + d[:, [1, 0, 2]] * .01) @ F0.T @ S.R[c]
        self._two(a, b, c, self.P[:, a], t, pole, w, end)

    def look(self, X, w=1.0, most=1.1, glance=.12):
        """the head turns to the places X: the eyes do a third of it. glance: how often a second he quickly looks somewhere else"""
        S, t = self.S, self.t
        K = len(t)
        h = S.i["Head"]
        r = np.random.default_rng(self.seed + 5)
        d = self.own(X) - self.P[:, h]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        yaw = np.clip(np.arctan2(d[:, 0], -d[:, 1]), -most, most)
        pit = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
        pit = np.clip(pit * np.where(pit < 0, .62, .7), -.62, .5)
        w = np.broadcast_to(np.asarray(w, float), K)
        # heads are never still: they follow the hands a bit, and now and then he looks up
        yaw = yaw + sum(np.sin(t * f + p) * a for f, p, a in zip(r.uniform(.5, 3.1, 3), r.uniform(0, 6.3, 3), (.050, .035, .020)))
        pit = pit + sum(np.sin(t * f + p) * a for f, p, a in zip(r.uniform(.6, 3.6, 3), r.uniform(0, 6.3, 3), (.040, .025, .015)))
        x = t[0] + r.uniform(1, 6)
        while glance and x < t[-1]:
            g = ease(t, x, x + .18) * (1 - ease(t, x + .45, x + .70 + r.uniform(0, .5)))
            yaw, pit = yaw + g * r.uniform(-.7, .7), pit + g * r.uniform(.05, .30)
            x += r.uniform(.5, 1.6) / glance
        yaw = np.clip(yaw, -1.25, 1.25)
        k = np.hanning(7)[1:-1]
        yaw, pit = (np.convolve(np.pad(v, 2, "edge"), k / k.sum(), "valid") for v in (yaw, pit))
        c, s_ = np.cos(-pit), np.sin(-pit)
        o, e = np.zeros_like(c), np.ones_like(c)
        nod = np.stack([np.stack([e, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)
        # (where the head looks doesn't depend on how far the back is bent; the neck is halfway between the two)
        to = rz(yaw) @ nod @ S.R[h]
        n = S.i["Neck"]
        base = self.W[:, S.par[n]] @ S.rel[n]
        half = mix(base[:, None], (rz(yaw * .6) @ nod @ S.R[n])[:, None], np.full(K, .55))[:, 0]
        self._set(n, half, w * .9)
        self._set(h, to, w * .95)

    def hand(self, s):
        """where a hand is (job's axes): the middle of the palm"""
        c = self.S.i[f"{s} Hand"]
        p = self.P[:, c] + self.W[:, c, :, 1] * .085
        return np.einsum("kij,kj->ki", rz(self.yaw), p) + np.c_[self.xy, np.zeros(len(self.t))]

    # ------------------------------------------------------------ onto a skeleton
    def key(self, rig, frames, world):
        """world: 4x4, the job's axes in the world. frames: frame number of every time."""
        S = self.S
        rig.animation_data_clear()
        rig.rotation_mode = "XYZ"
        ad = rig.animation_data_create()
        ac = ad.action = bpy.data.actions.new(rig.name + "_job")
        slot = ac.slots.new(id_type="OBJECT", name="rig")
        ad.action_slot = slot
        fc = ac.layers.new("L").strips.new(type="KEYFRAME").channelbags.new(slot).fcurves
        fr = np.asarray(frames, np.float32)

        few = np.unique(np.r_[np.arange(0, len(fr), 4), len(fr) - 1])

        def put(path, k, v, at=slice(None)):
            c = fc.new(path, index=k)
            f_ = fr[at]
            c.keyframe_points.add(len(f_))
            co = np.empty(2 * len(f_), np.float32)
            co[0::2], co[1::2] = f_, v[at]
            c.keyframe_points.foreach_set("co", co)
            c.keyframe_points.foreach_set("interpolation", [1] * len(f_))
            c.update()
        X = np.c_[self.xy, np.zeros(len(self.t))] @ world[:3, :3].T + world[:3, 3]
        a0 = math.atan2(world[1, 0], world[0, 0])
        for k in range(3):
            put("location", k, X[:, k])
        put("rotation_euler", 2, self.yaw + a0)
        put("rotation_euler", 0, np.zeros(len(fr)))
        put("rotation_euler", 1, np.zeros(len(fr)))
        for b, nm in enumerate(S.names):
            q = quats(self.L[:, b])
            if np.ptp(q, axis=0).max() < 1e-4:
                bone = rig.pose.bones[nm]
                bone.rotation_mode = "QUATERNION"
                bone.rotation_quaternion = q[0]
                continue
            for k in range(4):
                put(f'pose.bones["{nm}"].rotation_quaternion', k, q[:, k], few if "Finger" in nm else slice(None))
        lp = (self.pel - S.p[0]) @ S.R[0]
        for k in range(3):
            put(f'pose.bones["{S.names[0]}"].location', k, lp[:, k])
