"""Small movements that make the cars look alive: true wheel spin between frames, body panels
that flex and shiver, and mounted cameras that shake with the car. Everything follows the
replay: speed and suspension travel. LMU_LIFE scales it (1 = default, 0 = off).
Car axes: x across, -y forwards, z up."""
import math, os, re
import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector

K = float(os.environ.get("LMU_LIFE", "1.0"))


def curves(idb):
    ad = idb.animation_data if idb else None
    if not ad or not ad.action:
        return []
    if len(getattr(ad.action, "fcurves", [])):
        return list(ad.action.fcurves)
    try:
        return list(ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves)
    except (IndexError, AttributeError):
        return []


def channel(idb, path, n):
    """Key values of one property, frames x components, or None."""
    fs = sorted((f for f in curves(idb) if f.data_path == path), key=lambda f: f.array_index)
    if not fs or any(len(f.keyframe_points) != n for f in fs):
        return None, fs
    out = np.empty((len(fs), n * 2), np.float32)
    for k, f in enumerate(fs):
        f.keyframe_points.foreach_get("co", out[k])
    return out[:, 1::2].T.astype(float), fs


def rewrite(f, xs, ys):
    """Replace all keys of a curve (linear)."""
    kp = f.keyframe_points
    kp.clear()
    kp.add(len(xs))
    co = np.empty(len(xs) * 2, np.float32)
    co[0::2], co[1::2] = xs, ys
    kp.foreach_set("co", co)
    kp.foreach_set("interpolation", np.full(len(xs), 1, np.int32))     # LINEAR
    f.update()


def qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def qrot(q, v):
    w, u = q[:, :1], q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


CONJ = np.array([1.0, -1, -1, -1])


def wheel_side(x, y):
    """0-3: left front, right front, left rear, right rear, for a place in the car (nose -y, left +x)"""
    return (0 if y < 0 else 2) + (0 if x > 0 else 1)


def true_wheel_spin(objs, speed, fps, frames, ranges, turn=None, root=None):
    """The replay has one wheel pose per frame. Above ~100 km/h a wheel turns more than half
    a turn in that time, and blending pose to pose goes the short way: backwards, and slowly,
    so wheels looked frozen. Adds poses in between that go the way the car is driving."""
    n, x0, done = len(frames), frames[0], 0
    want = np.zeros(n, bool)
    for a, b in ranges:
        want[max(0, a - x0 - 2):b - x0 + 3] = True
    for o in objs:
        if o.type != "MESH" or o.rotation_mode != "QUATERNION" or not re.search(r"tire|tyre|rim|_bd_|disc|wheel_", o.name, re.I) or "swheel" in o.name.lower():
            continue
        q, fs = channel(o, "rotation_quaternion", n)
        if q is None:
            continue
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        d = qmul(q[1:], q[:-1] * CONJ)
        d[d[:, 0] < 0] *= -1
        half = np.arctan2(np.linalg.norm(d[:, 1:], axis=1), d[:, 0])
        side = np.where(d[:, 1] >= 0, 1.0, -1.0)
        s = 2 * half * side                                        # signed turn about +x, the short way
        dist = speed[:-1] / fps
        if turn is not None:
            # the replay's own wheel speeds: whole turns per frame are known, also of a locked or spinning wheel
            at = np.array(o.matrix_world if root is None else parent_matrix(o, root) @ np.array(o.matrix_basis))[:3, 3]
            if abs(at[0]) < 0.3:                                   # (its middle, for parts whose origin sits in the car's)
                at = at + np.array(o.bound_box).mean(0)
            w = turn[:, wheel_side(at[0], at[1])][:n - 1]
            miss = lambda k: np.median(np.abs((k * w - s + math.pi) % (2 * math.pi) - math.pi))
            real = w if miss(1) < miss(-1) else -w
        slow = (dist > 0.25) & (dist < 0.8)                        # slower than half a turn a frame: nothing to guess
        if turn is not None:
            pass
        elif slow.sum() >= 10:
            rate = np.median(s[slow] / dist[slow])
        else:
            # never slow in this clip: the turn per metre (1 / tyre radius, 0.30-0.37 m, either way round) that
            # explains every frame's pose best, whole turns left out
            go = dist > 0.25
            if go.sum() < 3:
                continue
            grid = np.concatenate([np.arange(2.7, 3.34, 0.01), -np.arange(2.7, 3.34, 0.01)])
            e = grid[:, None] * dist[go] - s[go]
            e = np.abs(e - 2 * math.pi * np.round(e / (2 * math.pi))).mean(1)
            if e.min() > 0.45:
                continue
            rate = grid[int(e.argmin())]
        if turn is None and not 2.0 < abs(rate) < 4.5:             # 1 / tyre radius
            continue
        true = s + 2 * math.pi * np.round(((real if turn is not None else rate * dist) - s) / (2 * math.pi))
        ax = d[:, 1:] / np.maximum(np.linalg.norm(d[:, 1:], axis=1, keepdims=True), 1e-9) * side[:, None]
        xs, qs = [], []
        for i in range(n):
            xs.append(frames[i])
            qs.append(q[i])
            if i < n - 1 and want[i] and abs(true[i]) > 0.6:
                m = max(2, math.ceil(abs(true[i]) / 1.0))          # at most ~57 degrees a step
                for k in range(1, m):
                    a = true[i] * k / m / 2
                    r = np.array([[math.cos(a), *(math.sin(a) * ax[i])]])
                    xs.append(frames[i] + k / m)
                    qs.append(qmul(r, q[i:i + 1])[0])
        qs = np.array(qs)
        flip = np.cumprod(np.concatenate([[1.0], np.where((qs[1:] * qs[:-1]).sum(1) < 0, -1.0, 1.0)]))
        qs *= flip[:, None]
        for k, f in enumerate(fs):
            rewrite(f, np.array(xs), qs[:, k])
        done += 1
    return done


def hold_over_cuts(cam, n):
    """Where the picture cuts to another camera the pose must not glide there inside the open shutter
    (both cameras showed through each other). Each side keeps its own motion up to the middle of the gap."""
    p, fp = channel(cam, "location", n)
    if p is None or n < 3:
        return []
    qp = "rotation_quaternion" if cam.rotation_mode == "QUATERNION" else "rotation_euler"
    q, fq = channel(cam, qp, n)
    step = np.diff(p, axis=0)
    d = np.linalg.norm(step, axis=1)
    cuts = []
    for i in range(n - 1):
        near = [d[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n - 1]
        if d[i] > 3.0 and d[i] > 3 * np.median(near):              # further than any car drives in a frame at this pace
            cuts.append(i)
    if not cuts:
        return []

    def held(v, fs, moves):
        xs, ys = [], []
        for i in range(n):
            xs.append(i + 1)
            ys.append(v[i])
            if i in cuts:
                a = v[i] - v[i - 1] if moves and i > 0 and i - 1 not in cuts else 0 * v[i]
                b = v[i + 2] - v[i + 1] if moves and i + 2 < n and i + 1 not in cuts else 0 * v[i]
                xs += [i + 1.495, i + 1.505]
                ys += [v[i] + 0.495 * a, v[i + 1] - 0.495 * b]
        ys = np.array(ys)
        for k, f in enumerate(fs):
            rewrite(f, np.array(xs), ys[:, k])

    held(p, fp, True)
    if q is not None:
        if qp == "rotation_quaternion":
            q = q * np.cumprod(np.concatenate([[1.0], np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)]))[:, None]
        held(q, fq, True)
    for path in ("lens", "dof.focus_distance", "dof.aperture_fstop", "shift_x", "shift_y"):
        v, fs = channel(cam.data, path, n)
        if v is not None:
            held(v, fs, False)
    return [i + 1 for i in cuts]


def energy(objs, speed, n):
    """How hard the car is being shaken, per frame: a hum that grows with speed, plus what the
    suspension is doing (kerbs, bumps). About 0.5 on a fast smooth straight, 2+ over a kerb."""
    z = []
    for o in objs:
        if o.type == "MESH" and re.search(r"tire_(l|r)(f|r)|tire_(f|r)(l|r)", o.name, re.I):
            loc, _ = channel(o, "location", n)
            if loc is not None:
                z.append(loc[:, 2])
    hit = np.zeros(n)
    for w in z:
        a = np.abs(np.diff(w, 2, prepend=w[0], append=w[-1]))
        hit = np.maximum(hit, a)
    hit = np.clip(hit / 0.006, 0, 2.0)
    out, e = np.empty(n), 0.0
    for i in range(n):
        e = max(hit[i], e * 0.72)                                   # rings on for a few frames
        out[i] = e
    return 0.55 * np.clip(speed / 60.0, 0, 1.2) + out


def shiver(rng, n, fps, lo, hi):
    """Unit noise between two frequencies."""
    t = np.arange(n) / fps
    x = sum(rng.uniform(0.6, 1) * np.sin(2 * math.pi * rng.uniform(lo, hi) * t + rng.uniform(0, 6.283)) for _ in range(5))
    return x / max(1e-6, x.std())


def soft(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def panel_modes(p, lo, hi, axle, tyre_top):
    """name -> (displacement in metres at energy 1, frequency band). Millimetres: more reads as a wobbling toy. p: vertices in car axes.
    One field over space, so skin, decals and structure move together and no gaps open."""
    x, y, z = p.T
    zero = np.zeros_like(x)
    bump = lambda c, s: np.exp(-(((p - np.array(c)) / np.array(s)) ** 2).sum(1))
    out = {"splitter": (np.stack([zero, zero, soft(-y, -lo[1] - 0.4, -lo[1]) * soft(-z, 0.05, 0.2) * (0.6 + 0.4 * np.abs(x) / hi[0])], 1) * 0.0009, (3, 7))}
    for nm, s in (("l", 1.0), ("r", -1.0)):
        w = bump((s * hi[0] * 0.85, axle, tyre_top + 0.08), (0.28, 0.38, 0.16))
        out["wing_panel_" + nm] = (np.stack([s * w * 0.5, zero, w], 1) * 0.0003, (4, 8))
        w = bump((s * hi[0] * 0.95, axle + 1.25, 0.05), (0.25, 0.5, 0.25))
        out["door_" + nm] = (np.stack([s * w, zero, zero], 1) * 0.0003, (3, 7))
        w = soft(s * x, 0.76, 0.98) * soft(z, 0.36, 0.44) * soft(-y, 0.2, 0.35) * soft(y, axle - 0.05, axle + 0.2)
        out["mirror_" + nm] = (np.stack([zero, 0.5 * w, w], 1) * 0.0007, (4, 8))
    w = soft(y, hi[1] - 0.45, hi[1] - 0.2) * soft(z, 0.38, 0.5)
    out["rear_wing"] = (np.stack([zero, zero, w * (0.4 + 0.6 * (x / hi[0]) ** 2)], 1) * 0.0014, (2.5, 5))
    return out


def flex_body(objs, root, speed, fps, frames, ranges, seed=6):
    """Shape keys on the outside meshes of one car, keyed inside `ranges`."""
    n = len(frames)
    skin = []
    for o in objs:
        if o.type != "MESH" or o.hide_render and not curves(o) or not len(o.data.vertices):
            continue
        up, names = o, []
        while up and up != root:
            names.append(up.name.upper())
            up = up.parent
        if any(re.match(r"COCKPIT|DRIVER|HELMET|WHEEL|[LR][FR](TIRE|SPINDLE)|DISPLAYPANEL", x) for x in names) or re.search(r"numplate|swheel|wiper", o.name, re.I):
            continue
        m = np.eye(4)
        up = o
        while up and up != root:                                    # still parts: pose inside the car
            m = np.array(up.matrix_basis if up.parent is None else up.matrix_parent_inverse @ up.matrix_basis) @ m
            up = up.parent
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        p = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        if np.abs(p).max() > 5:
            continue
        skin.append((o, p, m))
    if not skin:
        return 0
    big = max(skin, key=lambda s: len(s[1]) * (np.ptp(s[1][:, 1]) > 3))[1]
    lo, hi = big.min(0), big.max(0)
    rng = np.random.default_rng(seed)
    e = np.clip(energy(objs, speed, n), 0, 1.6) * K
    want = sorted({i for a, b in ranges for i in range(max(0, a - frames[0] - 1), min(n, b - frames[0] + 2))})
    series, done = {}, 0
    for o, p, m in skin:
        modes = panel_modes(p, lo, hi, lo[1] + 1.1, 0.3)
        live = {k: v for k, v in modes.items() if np.abs(v[0]).max() > 2e-4}
        if not live:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        me, inv = o.data, np.linalg.inv(m[:3, :3])
        co = np.empty(len(p) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        if not me.shape_keys:
            o.shape_key_add(name="Basis", from_mix=False)
        for k, (disp, band) in live.items():
            if k not in series:
                y = shiver(rng, n, fps, *band) * e
                if k == "rear_wing":                                # pushed down by the air as well
                    y = y - 1.8 * K * np.clip(speed / 70, 0, 1.2) ** 2
                series[k] = y
            sk = o.shape_key_add(name="life_" + k, from_mix=False)
            sk.slider_min, sk.slider_max = -10, 10
            sk.data.foreach_set("co", (co.reshape(-1, 3) + disp @ inv.T).astype(np.float32).ravel())
            sk.value = 0
            sk.keyframe_insert("value", frame=frames[0])
            f = next(c for c in curves(me.shape_keys) if c.data_path == f'key_blocks["{sk.name}"].value')
            rewrite(f, np.array([frames[i] for i in want]), series[k][want])
        done += 1
    return done


def riding(cam, root, n):
    """Stretches (first, last index) of a second or more in which the camera is bolted to the car, and where."""
    c, _ = channel(cam, "location", n)
    p, _ = channel(root, "location", n)
    q, _ = channel(root, "rotation_quaternion", n)
    if c is None or p is None or q is None:
        return []
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    loc = qrot(q * CONJ, c - p)
    still = np.concatenate([[False], (np.linalg.norm(np.diff(loc, axis=0), axis=1) < 0.004) & (np.linalg.norm(loc[1:], axis=1) < 6)])
    out, a = [], None
    for i in range(n + 1):
        if i < n and still[i]:
            a = i - 1 if a is None else a
        elif a is not None:
            if i - a > 25:
                out.append((a, i - 1, np.median(loc[a:i], 0)))
            a = None
    return out


def shake_mount(cam, root, objs, speed, fps, frames, runs, inside=0.45):
    """Cameras bolted to the car: the bracket shivers with the car and jumps on kerbs."""
    n = len(frames)
    c, fc = channel(cam, "location", n)
    r, fr = channel(cam, "rotation_quaternion", n)
    k_cam = float(os.environ.get("LMU_LIFE_CAM", "0"))              # the studio shakes mounted cameras already: on top of that it was far too much
    if c is None or r is None or not runs or K * k_cam <= 0:
        return 0
    rq, _ = channel(root, "rotation_quaternion", n)
    rng = np.random.default_rng(11)
    e = np.clip(energy(objs, speed, n), 0, 1.6) * K * k_cam
    off = np.stack([shiver(rng, n, fps, 6, 13) * a for a in (0.0007, 0.0006, 0.0014)], 1)
    ang = np.stack([shiver(rng, n, fps, *b) * math.radians(a) for a, b in ((0.10, (6, 13)), (0.05, (4, 10)), (0.09, (5, 12)))], 1)   # pitch, yaw, roll
    for a, b, at in runs:
        k = inside if abs(at[0]) < 0.75 and at[2] > 0 else 1.0      # in the cabin it is calmer
        ramp = np.minimum(1, np.minimum(np.arange(b - a + 1), np.arange(b - a, -1, -1)) / 2 + 0.5)
        g = (e[a:b + 1] * k * ramp)[:, None]
        c[a:b + 1] += qrot(rq[a:b + 1], off[a:b + 1] * g)
        d = ang[a:b + 1] * g / 2
        dq = np.concatenate([np.ones((len(d), 1)), d], 1)
        r[a:b + 1] = qmul(r[a:b + 1], dq / np.linalg.norm(dq, axis=1, keepdims=True))
    for vals, fs in ((c, fc), (r, fr)):
        for k, f in enumerate(fs):
            rewrite(f, np.array(frames), vals[:, k])
    return len(runs)


def camera_on_kerbs(cam, root, kerb, speed, fps, frames, runs, amount=1.0):
    """A camera bolted to a race car: steady on the road, rattled while a tyre runs over a kerb. Takes the
    constant buzz out of the baked camera path and puts the shake where the kerbs are. kerb: 0..1 per frame."""
    n = len(frames)
    c, fc = channel(cam, "location", n)
    r, fr = channel(cam, "rotation_quaternion", n)
    p, _ = channel(root, "location", n)
    q, _ = channel(root, "rotation_quaternion", n)
    if any(v is None for v in (c, r, p, q)) or not runs:
        return 0.0
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    rng = np.random.default_rng(23)
    w = np.exp(-0.5 * (np.arange(-9, 10) / 3.5) ** 2)
    # quick to start, rings for ~0.12 s after the last ridge
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = max(kerb[i], e[i - 1] * math.exp(-1 / (0.12 * fps)))
    e = e * np.clip(speed / 45.0, 0.45, 1.3) * amount
    ang = np.stack([shiver(rng, n, fps, *b) * math.radians(d) for d, b in ((0.17, (8, 13)), (0.06, (7, 12)), (0.12, (7, 12)))], 1)
    for a, b, at in runs:
        m = slice(a, b + 1)
        rel = qmul(q[m] * CONJ, r[m])
        rel *= np.sign((rel * rel[len(rel) // 2]).sum(1))[:, None]
        off = qrot(q[m] * CONJ, c[m] - p[m])
        k = len(rel)
        norm = np.convolve(np.ones(k), w, "same")
        sm = lambda v: np.stack([np.convolve(v[:, i], w, "same") / norm for i in range(v.shape[1])], 1)
        rel, off = sm(rel), sm(off)
        rel /= np.linalg.norm(rel, axis=1, keepdims=True)
        d = ang[m] * e[m][:, None] * (0.8 if abs(at[0]) < 0.75 and at[2] > 0 else 1.0) / 2
        dq = np.concatenate([np.ones((k, 1)), d], 1)
        r[m] = qmul(q[m], qmul(rel, dq / np.linalg.norm(dq, axis=1, keepdims=True)))
        c[m] = p[m] + qrot(q[m], off)
    for vals, fs in ((c, fc), (r, fr)):
        for k, f in enumerate(fs):
            rewrite(f, np.array(frames), vals[:, k])
    return float((e > 0.2).mean())


def speeds(root, n, fps):
    p, _ = channel(root, "location", n)
    if p is None:
        return np.zeros(n)
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
    v = np.concatenate([v, v[-1:]])
    return np.where(v > 130, 0, v)


def dark_tyres(k=0.38):
    """Racing slicks are nearly black (WEC Spa 2026 footage); the game's texture came out mid grey in the sun."""
    n = 0
    for m in bpy.data.materials:
        if not (m.users and m.use_nodes and re.search(r"TIRE|TYRE", m.name, re.I)) or m.node_tree.nodes.get("lmu_dark_tyre"):
            continue
        nt = m.node_tree
        bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
        if bs is None:
            continue
        c = bs.inputs["Base Color"]
        if c.is_linked:
            src = c.links[0].from_socket
            hs = nt.nodes.new("ShaderNodeHueSaturation")
            hs.name = "lmu_dark_tyre"
            hs.inputs["Value"].default_value = k
            nt.links.new(src, hs.inputs["Color"])
            nt.links.new(hs.outputs[0], c)
        else:
            c.default_value = [v * k for v in c.default_value[:3]] + [1]
        n += 1
    return n


def race_grime(root, objs, amount=1.0):
    """What an hour of racing leaves on the paint: brake dust and rubber fanned out behind each
    wheel, a film along the sills, pick-up streaks. Only on this car's own copy of its paint."""
    if amount <= 0:
        return 0
    hubs = []
    for o in objs:
        if o.type == "MESH" and re.search(r"tire_|tyre_", o.name, re.I):
            pm = parent_matrix(o, root)
            f = [c for c in curves(o) if c.data_path == "location"]
            loc = np.array([next((c.keyframe_points[0].co[1] for c in f if c.array_index == i), o.matrix_basis.translation[i]) for i in range(3)])
            hubs.append(pm[:3, :3] @ loc + pm[:3, 3])
    if len(hubs) < 4:
        return 0
    made, n = {}, 0
    for o in objs:
        if o.type != "MESH":
            continue
        for sl in o.material_slots:
            m = sl.material
            if not m or not m.use_nodes or not re.search(r"CARBODY|_CHASSIS$|_CHASSIS\.\d+$", m.name, re.I):
                continue
            if m.name not in made:
                c = m.copy()
                nt = c.node_tree
                N, L = nt.nodes.new, nt.links.new
                out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.inputs["Surface"].is_linked), None)
                if out is None:
                    continue
                tc, sep = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
                tc.object = root                                    # car axes, whatever the mesh's own origin
                L(tc.outputs["Object"], sep.inputs[0])

                def math_(op, a, b=None, clamp=False):
                    x = N("ShaderNodeMath")
                    x.operation, x.use_clamp = op, clamp
                    for i, v in enumerate((a, b)):
                        if v is None:
                            continue
                        if isinstance(v, (int, float)):
                            x.inputs[i].default_value = v
                        else:
                            L(v, x.inputs[i])
                    return x.outputs[0]
                X, Y, Z = sep.outputs[0], sep.outputs[1], sep.outputs[2]
                total = 0.0
                for ax in sorted({round(float(h[1]), 1) for h in hubs}):
                    hy = float(np.mean([h[1] for h in hubs if abs(h[1] - ax) < 0.2]))
                    hz = float(np.mean([h[2] for h in hubs if abs(h[1] - ax) < 0.2]))
                    back = math_("SUBTRACT", Y, hy)                  # metres behind the wheel centre
                    fan = math_("MULTIPLY", math_("GREATER_THAN", back, 0.1), math_("EXPONENT", math_("MULTIPLY", back, -1.6)))
                    dz = math_("SUBTRACT", Z, hz + 0.08)
                    high = math_("EXPONENT", math_("MULTIPLY", math_("MULTIPLY", dz, dz), -6.0))
                    total = math_("ADD", math_("MULTIPLY", fan, high), total)
                low = N("ShaderNodeMapRange")
                low.inputs["From Min"].default_value, low.inputs["From Max"].default_value = -0.35, 0.05
                low.inputs["To Min"].default_value, low.inputs["To Max"].default_value = 0.45, 0.0
                L(Z, low.inputs["Value"])
                total = math_("ADD", total, low.outputs[0])
                st, nz, fine = N("ShaderNodeMapping"), N("ShaderNodeTexNoise"), N("ShaderNodeTexNoise")
                st.inputs["Scale"].default_value = (9.0, 1.6, 14.0)      # streaks run along the airflow
                L(tc.outputs["Object"], st.inputs["Vector"])
                L(st.outputs[0], nz.inputs["Vector"])
                nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 1.6, 6.0
                L(tc.outputs["Object"], fine.inputs["Vector"])
                fine.inputs["Scale"].default_value, fine.inputs["Detail"].default_value = 90.0, 2.0
                pat = math_("MULTIPLY", math_("POWER", nz.outputs[0], 1.5), math_("ADD", math_("MULTIPLY", fine.outputs[0], 0.8), 0.6))
                fac = math_("MULTIPLY", math_("MULTIPLY", total, pat), 3.2 * amount, True)
                fac = math_("MINIMUM", fac, 0.62)
                dirt, mx = N("ShaderNodeBsdfPrincipled"), N("ShaderNodeMixShader")
                dirt.inputs["Base Color"].default_value = (0.028, 0.024, 0.021, 1)
                dirt.inputs["Roughness"].default_value = 0.8
                L(fac, mx.inputs["Fac"])
                L(out.inputs["Surface"].links[0].from_socket, mx.inputs[1])
                L(dirt.outputs[0], mx.inputs[2])
                L(mx.outputs[0], out.inputs["Surface"])
                made[m.name] = c
            sl.link = "OBJECT"
            sl.material = made[m.name]
            n += 1
    return n


def seat_car(root, objs, fit, road, frames, ranges, cam=None, wheel_up=None):
    """Car models whose wheels sit wrong in the body (the 720S fronts were 4 cm too high and cut
    through the arches): puts the body at its setup's ride height over the wheels, adds the camber,
    stands the tyres on the road and lets each wheel follow it. A camera bolted to the car goes along.
    road(x, y, z) -> height of the road there.
    wheel_up: per frame how far each wheel sits above where it was modelled, from the replay. The wheels already have
    it, brake calipers and hubs that never moved get it here, and the car only gets set down on the road as a whole."""
    n = len(frames)
    rp, frp = channel(root, "location", n)
    rq, frq = channel(root, "rotation_quaternion", n)
    if rp is None or rq is None:
        return 0
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
    side = lambda o: next((m[1].upper() for x in chain_names(o, root) if (m := re.match(r"([LR][FR]|[FR][LR])(TIRE|TYRE|SPINDLE)", x, re.I))), None)
    parts = {}
    for o in objs:
        k = side(o) if o.type == "MESH" else None
        if k:
            parts.setdefault(k, []).append(o)
    hubs, baked = {}, {}
    for k, os_ in parts.items():
        t = next((o for o in os_ if re.search(r"tire|tyre", o.name, re.I)), None)
        if not t:
            continue
        pm = parent_matrix(t, root)
        loc, _ = channel(t, "location", n)
        if loc is None:
            return 0
        v = np.empty(len(t.data.vertices) * 3, np.float32)
        t.data.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        thin = int(np.argmin(np.ptp(v, axis=0)))
        rad = np.hypot(*np.delete(v, thin, 1).T).max()
        hubs[k] = (loc @ pm[:3, :3].T + pm[:3, 3], float(rad))      # hub in car axes, per frame
        # camber the model has already: the lean of the tyre's axle
        q0, _ = channel(t, "rotation_quaternion", n)
        tm = np.array(pm)[:3, :3] @ (np.array(Quaternion(q0[0]).to_matrix()) if q0 is not None else np.array(t.matrix_basis.to_3x3()))
        ax = tm @ np.linalg.eigh(np.cov(v.T))[1][:, 0]
        ax *= math.copysign(1.0, ax[0])
        baked[k] = math.asin(max(-1, min(1, ax[2] / np.linalg.norm(ax)))) * (1 if hubs[k][0][:, 0].mean() > 0 else -1)
    if len(hubs) != 4:
        return 0
    front = lambda k: hubs[k][0][:, 1].mean() < 0
    real = wheel_up is not None
    drop = {k: 0.0 if real else fit["ride"][0 if front(k) else 1] - fit["floor"][0 if front(k) else 1] for k in hubs}
    up4 = np.array(wheel_up, float)[:n] if real else None
    idx = np.array(sorted({i for a, b in ranges for i in range(max(0, a - frames[0] - 3), min(n, b - frames[0] + 4))}))
    if not len(idx):
        return 0
    gap = {}
    camp, _ = channel(cam, "location", n) if cam is not None else (None, None)
    for k, (c, rad) in hubs.items():
        w = rp[idx] + qrot(rq[idx], c[idx] - [0, 0, drop[k]])
        # every frame near the camera, now and then further away
        ask = np.zeros(len(idx), bool)
        ask[::max(1, len(idx) // 200)] = ask[-1] = True
        if cam is not None and camp is not None:
            ask |= np.linalg.norm(w - camp[idx], axis=1) < 45.0
        z = np.array([road(*p) for p in w[ask]])
        z = w[:, 2] + np.interp(idx, idx[ask], z - w[ask][:, 2])
        gap[k] = z + rad - 0.004 - w[:, 2]                          # + = the wheel is in the road; 4 mm of squash
    up = lambda f: float(np.median(np.concatenate([gap[k] for k in gap if front(k) == f])))
    zf, zr = np.clip([up(True), up(False)], -0.06, 0.08)
    yf, yr = (np.mean([hubs[k][0][:, 1].mean() for k in hubs if front(k) == f]) for f in (True, False))
    th = (zr - zf) / (yr - yf)
    mid = zf - yf * th
    tilt = np.array([[math.cos(th / 2), math.sin(th / 2), 0, 0]])
    nq = qmul(rq, np.repeat(tilt, n, 0))
    nrm = rp + np.array([0, 0, mid])
    if cam is not None:
        runs = riding(cam, root, n)
        cl, fl = channel(cam, "location", n)
        cq, fq = channel(cam, "rotation_quaternion", n)
        if cl is not None and cq is not None:
            for a, b, _ in runs:
                s = slice(a, b + 1)
                d = qmul(nq[s], rq[s] * CONJ)
                cl[s] = nrm[s] + qrot(d, cl[s] - rp[s])
                cq[s] = qmul(d, cq[s])
            for vals, fs in ((cl, fl), (cq, fq)):
                for j, f in enumerate(fs):
                    rewrite(f, np.array(frames), vals[:, j])
    for vals, fs in ((nrm, frp), (nq, frq)):
        for j, f in enumerate(fs):
            rewrite(f, np.array(frames), vals[:, j])
    for k, os_ in parts.items():
        if k not in hubs:
            continue
        c, _ = hubs[k]
        f, x = front(k), c[:, 0].mean()
        lift = zf if f else zr
        travel = np.clip(gap[k] - lift - 0.004, -0.03, 0.003)        # hangs down freely, hardly goes up: the arch is right above it
        if real:
            travel = np.clip(gap[k] - lift, -0.012, 0.004)            # (what the road mesh and the tyre's squash leave over)
        travel = np.convolve(np.pad(travel, 1, "edge"), [0.25, 0.5, 0.25], "valid")
        dz = np.full(n, -drop[k])
        dz[idx] += travel
        lean = math.radians(fit["camber"][0 if f else 1]) - baked.get(k, 0.0)                         # (some models have it built in)
        ca = abs(lean) * (1 if x > 0 else -1) if lean < 0 else 0.0                                    # negative camber: tops lean in
        qc = Quaternion((0, 1, 0), ca)
        for o in os_:
            pm = parent_matrix(o, root)
            pr = np.array(pm[:3, :3]) / np.linalg.norm(pm[:3, :3], axis=0)
            pq = np.array([MatrixQ(pr)])
            loc, fl = channel(o, "location", n)
            q, fq = channel(o, "rotation_quaternion", n)
            moving = loc is not None and q is not None
            if not moving:
                loc, q = np.repeat(np.array([o.matrix_basis.translation]), n, 0), np.repeat(np.array([o.matrix_basis.to_quaternion()]), n, 0)
                if real:
                    dzo = dz + up4[:, wheel_side(x, c[:, 1].mean())]
            if moving or not real:
                dzo = dz
            car = loc @ pm[:3, :3].T + pm[:3, 3]
            qcn = np.repeat(np.array([qc]), n, 0)
            car = c + qrot(qcn, car - c) + np.stack([np.zeros(n), np.zeros(n), dzo], 1)
            loc = (car - pm[:3, 3]) @ np.linalg.inv(pm[:3, :3]).T
            pn = np.repeat(pq, n, 0)
            q = qmul(qmul(qmul(pn * CONJ, qcn), pn), q)
            if not moving:                                          # calipers: were still, now ride with the wheel
                o.rotation_mode = "QUATERNION"
                for path, w in (("location", 3), ("rotation_quaternion", 4)):
                    o.keyframe_insert(path, frame=frames[0])
                fl, fq = channel(o, "location", 1)[1], channel(o, "rotation_quaternion", 1)[1]
            for vals, fs in ((loc, fl), (q, fq)):
                for j, fc in enumerate(fs):
                    rewrite(fc, np.array(frames), vals[:, j])
    if real:
        d = {k: np.round(np.percentile(gap[k] * 1000, [5, 50, 95])).astype(int).tolist() for k in gap}
        print(f"seat: {root.name} road to tyre mm {d}, camber built in {({k: round(math.degrees(b), 1) for k, b in baked.items()})}", flush=True)
    print(f"seat: {root.name} wheels down {drop}, body up front {zf * 100:.1f} cm rear {zr * 100:.1f} cm", flush=True)
    return 1


def MatrixQ(m):
    from mathutils import Matrix
    return Matrix(m.tolist()).to_quaternion()


def chain_names(o, root):
    while o and o != root:
        yield re.sub(r"\.\d+$", "", o.name)
        o = o.parent


def parent_matrix(o, root):
    """Pose of the space an object's own location lives in, in car axes (its still parents)."""
    m = np.array(o.matrix_parent_inverse) if o.parent else np.eye(4)
    up = o.parent
    while up and up != root:
        m = np.array(up.matrix_parent_inverse @ up.matrix_basis if up.parent else up.matrix_basis) @ m
        up = up.parent
    return m


def bring_to_life(scene, cars, fps, frames, ranges, near=45.0, flex_near=12.0, turns=None):
    """(Bodies flex by a millimetre or two: only within 12 m of the camera, as every shape that changes is sorted for the
    ray tracing again in every frame.) cars: [(root, objects)]. Wheels of cars near the camera, flex and mount shake for the car the camera rides."""
    n, cam = len(frames), scene.camera
    if K <= 0:
        return
    c, _ = channel(cam, "location", n)
    rides = []
    for ci, (root, objs) in enumerate(cars):
        p, _ = channel(root, "location", n)
        if p is None or c is None:
            continue
        v = speeds(root, n, fps)
        close = np.linalg.norm(p - c, axis=1) < near
        use = np.zeros(n, bool)
        for a, b in ranges:
            use[max(0, a - frames[0]):b - frames[0] + 1] = True
        idx = np.where(close & use)[0]
        w = 0
        if len(idx):
            cut = np.split(idx, np.where(np.diff(idx) > 20)[0] + 1)
            w = true_wheel_spin(objs, v, fps, frames, [(int(k[0]) + frames[0], int(k[-1]) + frames[0]) for k in cut],
                                turns[ci] if turns else None, root)
        runs = [r for r in riding(cam, root, n) if any(r[0] <= b - frames[0] and r[1] >= a - frames[0] for a, b in ranges)]
        f = 0
        seen = np.where((np.linalg.norm(p - c, axis=1) < flex_near) & use)[0]
        spans = [(int(k[0]) + frames[0], int(k[-1]) + frames[0]) for k in np.split(seen, np.where(np.diff(seen) > 20)[0] + 1)] if len(seen) else []
        spans += [(a + frames[0], b + frames[0]) for a, b, _ in runs]
        if spans:
            f = flex_body(objs, root, v, fps, frames, spans, seed=sum(map(ord, root.name)))
        if runs:
            rides.append((root, objs, v, runs))
        if w or f:
            print(f"life: {root.name} wheel parts {w}, flexing meshes {f}, camera rides {[(a + frames[0], b + frames[0], [round(float(x), 2) for x in at]) for a, b, at in runs]}", flush=True)
    for root, objs, v, runs in rides:
        shake_mount(cam, root, objs, v, fps, frames, runs)


HEAD_MAT = re.compile(r"_LIGHTS|LIGHTGLASS|EXT_LIGHTS|HLGLO|LIGHTGLOW|LED_STRIP|_BLGLO", re.I)
HEAD_FULL = {'nodes["Value"].outputs[0].default_value': 50.0, 'nodes["Math"].inputs[1].default_value': 6.0, 'nodes["Math.001"].inputs[1].default_value': 1.0}


def day_headlights(cars, off=0.15, k=1.0):
    """GT3s race with their headlights on in daylight too (WEC Spa 2026: steady, most cars, a few dim or
    off). Only switches on what was baked fully off; `off` = the share of cars that keep them off."""
    n = lamps = 0
    done = set()
    for i, (root, objs) in enumerate(cars):
        h = (i * 2654435761 % 1000) / 1000.0
        level = 0.0 if h < off else k * (0.55 + 0.45 * ((i * 40503 % 97) / 97.0))
        if not level:
            continue
        lit = False
        for o in objs:
            if o.type == "LIGHT" and "HEADLIGHT" in o.name.upper():
                for c in curves(o.data):
                    if c.data_path == "energy" and max(p.co[1] for p in c.keyframe_points) <= 0:
                        rewrite(c, [1.0], [27.6 * level])
                        lamps += 1
                        lit = True
                        break
                continue
            for sl in getattr(o, "material_slots", []):
                m = sl.material
                if not m or m.name in done or not m.use_nodes or not HEAD_MAT.search(m.name):
                    continue
                done.add(m.name)
                for c in list(curves(m.node_tree)):
                    full = HEAD_FULL.get(c.data_path)
                    if full and max(p.co[1] for p in c.keyframe_points) <= 0:
                        rewrite(c, [1.0], [full if full == 1.0 else full * level])
                        lit = True
        n += lit
    return n, lamps


CABIN = re.compile(r"(^|_)INT_|INTERIOR|COCKPIT|(^|_)ALC|DASHB|CAGE", re.I)
KEEP = re.compile(r"HUD|SCREEN|DISPLAY|LED|LIGHT|GLASS|DECAL|LABEL|BUTTON|LCD|MIRROR|BELT|STICKER|NUMBER|GLO", re.I)


def dark_cabin(k=0.55):
    """Race car cabins are near black (matt paint, bare carbon, Alcantara): surfaces that lost their
    texture show up mid grey, the rest too bright and shiny against the footage."""
    plain = tex = 0
    for m in bpy.data.materials:
        if not (m.users and m.use_nodes and CABIN.search(m.name)) or KEEP.search(m.name) or m.node_tree.nodes.get("lmu_dark_cabin"):
            continue
        nt = m.node_tree
        bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
        if bs is None:
            continue
        c, r = bs.inputs["Base Color"], bs.inputs["Roughness"]
        if not c.is_linked:
            v = list(c.default_value[:3])
            if max(v) - min(v) < 0.06 and 0.12 < max(v) < 0.9:
                c.default_value = (0.022, 0.022, 0.023, 1)
                plain += 1
        else:
            hs = nt.nodes.new("ShaderNodeHueSaturation")
            hs.name = "lmu_dark_cabin"
            hs.inputs["Value"].default_value = k
            nt.links.new(c.links[0].from_socket, hs.inputs["Color"])
            nt.links.new(hs.outputs[0], c)
            tex += 1
        # a black Alcantara dash swallows the sky; with the texture's gloss it lit up light grey
        soft = re.search(r"ALC|NOTILE|FABRIC|CLOTH|SUEDE", m.name, re.I)
        if soft:
            for ln in list(r.links):
                nt.links.remove(ln)
            r.default_value = 0.95
        elif not r.is_linked:
            r.default_value = max(r.default_value, 0.5)
        sp = bs.inputs.get("Specular IOR Level")
        if sp and not sp.is_linked:
            sp.default_value = 0.08 if soft else min(sp.default_value, 0.16)
        hs = nt.nodes.get("lmu_dark_cabin")
        if soft and hs:
            hs.inputs["Value"].default_value = k * 0.5
    return plain, tex


def phone_zoom(scene, spans, k=1.25, widest=7.0):
    """A phone at its longest zoom can't hold a car as tight as a TV lens: a little wider in these frames."""
    cam = scene.camera.data
    n = 0
    for c in curves(cam):
        if c.data_path != "lens":
            continue
        y = np.empty(len(c.keyframe_points) * 2, np.float32)
        c.keyframe_points.foreach_get("co", y)
        most = cam.sensor_width * 9 / 16 / (2 * np.tan(np.radians(widest) / 2))
        for a, b in spans:
            i = (y[0::2] >= a) & (y[0::2] <= b)
            y[1::2][i] = np.minimum(y[1::2][i] / k, most)
            n += int(i.sum())
        c.keyframe_points.foreach_set("co", y)
        c.update()
    return n
