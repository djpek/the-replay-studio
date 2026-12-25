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
    """keys [(time, value)] -> value at each t, smooth between them"""
    T = np.array([k[0] for k in keys], float)
    V = np.array([k[1] for k in keys], float)
    V = V.reshape(len(T), -1)
    i = np.clip(np.searchsorted(T, t, "right") - 1, 0, len(T) - 2) if len(T) > 1 else np.zeros(len(t), int)
    if len(T) == 1:
        return np.repeat(V, len(t), 0).squeeze()
    x = np.clip((t - T[i]) / np.maximum(1e-6, T[i + 1] - T[i]), 0, 1)
    x = (x * x * (3 - 2 * x))[:, None]
    out = V[i] * (1 - x) + V[i + 1] * x
    return out[:, 0] if out.shape[1] == 1 else out


class Performer:
    """One person over the times t (s). path: [(time, x, y)] where they stand and walk; face: [(time, yaw)] for when they stand."""

    def __init__(self, t, path, face, g="m", seed=0, idle=None, seats=(), held=()):
        self.t, self.S = np.asarray(t, float), skeleton(g)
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
        w = w * (1 - told_)
        d = np.stack([np.sin(yaw_m) * w + np.sin(told) * (1 - w), np.cos(yaw_m) * w + np.cos(told) * (1 - w)], 1)
        ker = np.hanning(17)[1:-1]
        ker /= ker.sum()
        d = np.stack([np.convolve(np.pad(d[:, j], 7, "edge"), ker, "valid") for j in (0, 1)], 1)
        yaw = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        self.yaw = np.interp(self.t, fine, yaw)
        if len(held):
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
    def fk(self, upto=None):
        S = self.S
        K = len(self.t)
        n = len(S.names)
        if not hasattr(self, "W"):
            self.W, self.P = np.zeros((K, n, 3, 3)), np.zeros((K, n, 3))
        for b in range(n):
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
        self.fk()

    def own(self, X):
        """places in the job's axes -> the figure's own"""
        d = np.asarray(X, float) - np.c_[self.xy, np.zeros(len(self.t))]
        return np.einsum("kji,kj->ki", rz(self.yaw), d)

    # ------------------------------------------------------------ what a job asks for
    def crouch(self, down, lean, w):
        """down: metres the hips go down, lean: how far the back leans forward (rad); the feet stay where they are"""
        S = self.S
        feet = {s: (self.P[:, S.i[f"{s} Foot"]].copy(), self.W[:, S.i[f"{s} Foot"]].copy()) for s in "LR"}
        down, lean, w = (np.broadcast_to(np.asarray(v, float), len(self.t)) for v in (down, lean, w))
        self.pel = self.pel + np.stack([np.zeros(len(self.t)), down * .42 * w, -down * w], 1)
        c, s_ = np.cos(lean * w * .35), np.sin(lean * w * .35)
        o, e = np.zeros_like(c), np.ones_like(c)
        tilt = np.stack([np.stack([e, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)      # nose down: about x
        tilt = np.swapaxes(tilt, 1, 2) if False else tilt
        self.fk()
        self._set(S.i["Pelvis"], tilt @ self.W[:, S.i["Pelvis"]], np.ones(len(self.t)))
        for b in ("Spine", "Spine1", "Spine2"):
            a = lean * w * .28
            c, s_ = np.cos(a), np.sin(a)
            tl = np.stack([np.stack([e, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)
            self._set(S.i[b], tl @ self.W[:, S.i[b]], np.ones(len(self.t)))
        for s, (p, W) in feet.items():
            wide = (1 if s == "L" else -1) * .08 * np.clip(down / .4, 0, 1) * w
            p = p + np.stack([wide, np.zeros_like(wide), np.zeros_like(wide)], 1)
            self.reach_leg(s, p, W, np.maximum(w, 0) * (down > .02))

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
        # the shoulder goes along a bit with a far reach
        pole = np.repeat(np.array([[(1 if s == "L" else -1) * .45 + elbow[0], elbow[1], elbow[2]]]), len(self.t), 0)
        end = None
        if point is not None:
            d = np.einsum("kji,kj->ki", rz(self.yaw), np.broadcast_to(np.asarray(point, float), t.shape))
            r = nrm(S.R[c][:, 1][None])                          # a bone goes along its own y
            up = np.broadcast_to([0, 0, 1.0], d.shape)
            F0 = frame(r, np.array([[0, 1.0, .2]]))[0]
            end = frame(d, up + d[:, [1, 0, 2]] * .01) @ F0.T @ S.R[c]
        self._two(a, b, c, self.P[:, a], t, pole, w, end)

    def look(self, X, w=1.0, most=1.1):
        """the head turns to the places X"""
        S = self.S
        h = S.i["Head"]
        d = self.own(X) - self.P[:, h]
        yaw = np.clip(np.arctan2(d[:, 0], -d[:, 1]), -most, most)
        pit = np.clip(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])), -.8, .5)
        w = np.broadcast_to(np.asarray(w, float), len(self.t))
        for b, k in (("Neck", .35), ("Head", .65)):
            c, s_ = np.cos(-pit * k), np.sin(-pit * k)
            o, e = np.zeros_like(c), np.ones_like(c)
            X_ = np.stack([np.stack([e, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)
            i = S.i[b]
            base = self.W[:, S.par[i]] @ S.rel[i]
            self._set(i, rz(yaw * k) @ X_ @ base, w * .85)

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

        def put(path, k, v):
            c = fc.new(path, index=k)
            c.keyframe_points.add(len(fr))
            co = np.empty(2 * len(fr), np.float32)
            co[0::2], co[1::2] = fr, v
            c.keyframe_points.foreach_set("co", co)
            c.keyframe_points.foreach_set("interpolation", [1] * len(fr))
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
                put(f'pose.bones["{nm}"].rotation_quaternion', k, q[:, k])
        lp = (self.pel - S.p[0]) @ S.R[0]
        for k in range(3):
            put(f'pose.bones["{S.names[0]}"].location', k, lp[:, k])
