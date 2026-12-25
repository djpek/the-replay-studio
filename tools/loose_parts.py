"""What isn't stiff on a car: aerials that whip and lean back in the wind, a wiper arm that shivers on the glass, a driver's head
that is pulled about.  LMU_LOOSE scales it (0 = off)."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Vector


def _islands(me):
    """a number for every vertex: the same for all that hang together (corners split by a seam count as one)"""
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    _, key = np.unique(np.round(co * 5000).astype(np.int64), axis=0, return_inverse=True)
    key = key.ravel()
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    e = key[e.reshape(-1, 2)]
    lab = np.arange(key.max() + 1)
    for _ in range(400):
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        old = lab.copy()
        np.minimum.at(lab, e[:, 0], m)
        np.minimum.at(lab, e[:, 1], m)
        lab = lab[lab]
        if (lab == old).all():
            break
    return co, lab[key]


def _aerials(objs, root):
    """(object, vertices of one aerial, its foot and tip in the car's space)"""
    inv = root.matrix_world.inverted()
    out = []
    for o in objs:
        if o.type != "MESH" or not len(o.data.vertices) or re.search(r"tire|tyre|rim|wheel|cage|cable|belt|driver|helmet|seat|hud|glo|window|light|lmu_|fx_", o.name, re.I):
            continue
        M = np.array(inv @ o.matrix_world)
        co, lab = _islands(o.data)
        p = co @ M[:3, :3].T + M[:3, 3]
        order = np.argsort(lab, kind="stable")
        cut = np.flatnonzero(np.diff(lab[order])) + 1
        for g in np.split(order, cut):
            if len(g) < 6:
                continue
            q = p[g]
            d = np.ptp(q, axis=0)
            if not .07 < d[2] < .60 or d[0] > .06 or d[1] > .75 * d[2] + .03 or q[:, 2].min() < .35:
                continue
            c = q - q.mean(0)
            ax = np.linalg.svd(c, full_matrices=False)[2][0]
            thick = np.linalg.norm(c - (c @ ax)[:, None] * ax, axis=1)
            if np.percentile(thick, 80) > .009:
                continue
            out.append((o, g, q[q[:, 2].argmin()], q[q[:, 2].argmax()]))
    return out


def _spring(drive, fps, hz, damp, seed, shake):
    """A light rod shaken at its foot: angle per frame. drive: acceleration it feels (m/s2) per frame, shake: buffeting per frame."""
    rng = np.random.default_rng(seed)
    sub = max(4, int(math.ceil(hz * 14 / fps)))
    dt = 1.0 / fps / sub
    w = 2 * math.pi * hz
    a = v = 0.0
    out = np.empty(len(drive))
    kick = rng.standard_normal(len(drive) * sub)
    kick = np.convolve(kick, np.ones(3) / 3, "same") * 1.7
    for i in range(len(drive)):
        for j in range(sub):
            f = -w * w * a - 2 * damp * w * v - drive[i] * 2.2 + shake[i] * kick[i * sub + j] * w * w
            v += f * dt
            a += v * dt
        out[i] = a
    return out


def motion(car, fps):
    """speed, and what's felt inside: sideways (to the right) and forwards, per frame"""
    fr = car.get("frames") or []
    P = np.array([f[:3] if f else [np.nan] * 3 for f in fr], float)
    if len(P) < 4 or np.isnan(P).any():
        n = max(1, len(P))
        return np.zeros(n), np.zeros(n), np.zeros(n)
    k = np.ones(5) / 5
    sm = lambda a: np.convolve(np.pad(a, 2, mode="edge"), k, "valid")
    v = np.stack([sm(np.gradient(P[:, j]) * fps) for j in (0, 2)], 1)
    a = np.stack([sm(np.gradient(v[:, j]) * fps) for j in (0, 1)], 1)
    s = np.linalg.norm(v, axis=1)
    u = v / np.maximum(s, 1)[:, None]
    fwd = np.clip((a * u).sum(1), -30, 30)
    side = np.clip(a[:, 0] * -u[:, 1] + a[:, 1] * u[:, 0], -30, 30)
    return s, side, fwd


def loosen(root, objs, car, fps, animate, still):
    k = float(os.environ.get("LMU_LOOSE", "1"))
    n = len(car.get("frames") or [])
    if k <= 0 or n < 1:
        return 0, 0
    import bmesh
    seed = int(car.get("id") or 0)
    speed, side, fwd = motion(car, fps) if not still else (np.full(n, 40.0), np.zeros(n), np.zeros(n))
    if still and n > 3:
        speed = np.full(n, float(np.linalg.norm(np.subtract(car["frames"][-1][:3], car["frames"][0][:3]))) / max(1e-6, (n - 1) / fps))
        speed = np.clip(speed, 0, 100)
    rel = np.clip(speed / 65.0, 0, 1.4)
    frames = np.arange(1, n + 1, dtype=np.float32)
    found = {}
    for o, g, foot, tip in _aerials(objs, root):
        found.setdefault(o.name, []).append((g, foot, tip))
    rods = 0
    for name, L in found.items():
        o = bpy.data.objects[name]
        if len(L) > 8:                                     # a rack of thin things, not aerials
            continue
        c = o.copy()                                       # the aerials in a small mesh of their own: only that one changes shape
        c.data = o.data.copy()
        c.name = f"lmu_aerials_{root.name}"
        for col in o.users_collection:
            col.objects.link(c)
        mine = np.zeros(len(o.data.vertices), bool)
        for g, _, _ in L:
            mine[g] = True
        if o.data.users > 1:
            o.data = o.data.copy()
        for ob, keep in ((c, mine), (o, ~mine)):
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.flatnonzero(~keep)], context="VERTS")
            bm.to_mesh(ob.data)
            bm.free()
        M = np.array(root.matrix_world.inverted() @ c.matrix_world)
        R = np.linalg.inv(M[:3, :3])
        me = c.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        q = co @ M[:3, :3].T + M[:3, 3]
        c.shape_key_add(name="Basis")
        for j, (g, foot, tip) in enumerate(L):
            ln = max(.05, float(np.linalg.norm(tip - foot)))
            near = np.linalg.norm(q[:, :2] - (foot + (tip - foot) * np.clip((q[:, 2] - foot[2]) / max(.02, tip[2] - foot[2]), 0, 1)[:, None])[:, :2], axis=1) < .02
            h = np.clip((q[:, 2] - foot[2]) / max(.02, tip[2] - foot[2]), 0, 1) * near
            hz = float(np.clip(1.05 / ln, 3.2, 13))
            for axis, drive, lean in ((0, side, 0.0), (1, -fwd, 1.0)):
                # unit: a tip moved by its own length; bent like a rod held at the foot
                bend = np.zeros_like(q)
                bend[:, axis] = ln * h ** 1.8
                bend[:, 2] = 0
                sk = c.shape_key_add(name=f"a{j}_{axis}")
                sk.slider_min, sk.slider_max = -1, 1
                sk.data.foreach_set("co", (co + bend @ R.T).astype(np.float32).ravel())
                a = _spring(drive * .9, fps, hz, .045, seed * 31 + j * 7 + axis, .010 * rel ** 2)
                a = np.clip(k * (a + lean * .085 * rel ** 2), -.6, .6)
                animate(me.shape_keys, f'key_blocks["{sk.name}"].value', [a.tolist()], frames)
            rods += 1
    arms = 0
    rng = np.random.default_rng(seed + 3)
    for o in objs:
        if o.type == "MESH" and re.search(r"wiper", o.name, re.I) and not (o.animation_data and o.animation_data.action):
            w = rng.standard_normal((3, n + 4))
            w = (w[:, 2:-2] + .5 * (w[:, 1:-3] + w[:, 3:-1]))
            amp = np.array([.0007, .0004, .0013])[:, None] * k * rel ** 2
            d = w * amp
            d[2] = np.abs(d[2])                            # it lifts off the glass, never into it
            B = np.array(o.parent.matrix_world.inverted().to_3x3() @ root.matrix_world.to_3x3()) if o.parent else np.eye(3)
            animate(o, "delta_location", (B @ d).tolist(), frames)
            animate(o, "delta_rotation_euler", (rng.standard_normal((3, n)) * np.array([.0006, .0006, .0012])[:, None] * k * rel ** 2).tolist(), frames)
            arms += 1
    return rods, arms
