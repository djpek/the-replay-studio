"""An action camera in the grille at night, like the real ones (911 Cup nose cam, Anneau du Rhin): no light, so the shutter stays open for
nearly the whole picture and the road runs into streaks, and every crumb of rubber, dust and grass in the headlights draws a thin line.
Most come off the tyres of the car ahead; when it slides, hits a kerb or drops a wheel in the dirt it's a shower of them.
Now and then a stone hits the camera itself and breaks its glass: bands and a chip that stay in the picture.
LMU_NOSE_BITS scales them (0 = off), LMU_NOSE_SHUTTER is how much of a picture the shutter is open, LMU_NOSE_STONES how many stones hit."""
import math, os
import numpy as np


def _mats(F):
    x, y, z, w = (F[:, i] for i in range(3, 7))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def _track(c, n):
    F = np.array([f[:7] if f else [np.nan] * 7 for f in (c.get("frames") or [])[:n]], float).reshape(-1, 7)
    return F if len(F) == n else np.concatenate([F, np.full((n - len(F), 7), np.nan)])


def riding(shot):
    """Per picture: is the camera in the nose of a car (low, ahead of its front wheels)? -> (which car or -1). Kept in shot["_nose"]."""
    if "_nose" in shot:
        return shot["_nose"]
    C = np.array([c[:3] for c in shot["camera"]], float)
    n, who = len(C), np.full(len(C), -1)
    for i, c in enumerate(shot.get("cars") or []):
        F = _track(c, n)
        d = C - F[:, :3]
        ok = np.nan_to_num(np.linalg.norm(d, axis=1), nan=1e9) < 3.4
        if not ok.any():
            continue
        l = np.einsum("nij,ni->nj", np.nan_to_num(_mats(F)), np.nan_to_num(d))        # studio frame: x left, y up, z ahead
        who[ok & (l[:, 1] < .62) & (l[:, 2] > 1.75)] = i
    shot["_nose"] = who if (who >= 0).mean() > .3 else None
    return shot["_nose"]


def shutter(shot, usual):
    """How long the shutter is open (pictures): a nose camera at night takes all it can get."""
    if shot.get("look") != "gopro" or float(shot.get("sun_elevation", 30.0)) > -3.0 or riding(shot) is None:
        return usual
    return max(usual, float(os.environ.get("LMU_NOSE_SHUTTER", "0.85")))


def _material(bpy):
    m = bpy.data.materials.get("lmu_fx_bits")
    if m:
        return m
    m = bpy.data.materials.new("lmu_fx_bits")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out, at, em, tr, add = N("ShaderNodeOutputMaterial"), N("ShaderNodeAttribute"), N("ShaderNodeEmission"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeAddShader")
    at.attribute_name = "lit"
    L(at.outputs["Color"], em.inputs["Color"])
    L(em.outputs[0], add.inputs[0])
    L(tr.outputs[0], add.inputs[1])
    L(add.outputs[0], out.inputs["Surface"])
    try:
        m.surface_render_method = "BLENDED"
    except Exception:  # noqa: BLE001
        pass
    return m


def bits(scene, shot, cl, cr, events, animate, open_for, night, wet=0.0):
    """The lines the bits draw. events: (kind, frame, car) from the car effects; open_for: the shutter, in pictures; -> how many lines."""
    import bpy
    k_ = float(os.environ.get("LMU_NOSE_BITS", "1"))
    who = riding(shot)
    if who is None or k_ <= 0 or night < .5:
        return 0
    n, fps = len(cl), float(shot["fps"])
    dt = 1.0 / fps
    rng = np.random.default_rng(int(float(shot.get("start_time", 0)) * 10) % 2 ** 31)
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                          # studio -> Blender (y up -> z up)
    cam = np.array([tuple(c) for c in cl], float)
    fwd = np.array([tuple(q @ type(cl[0])((0, 0, -1))) for q in cr], float)
    vc = np.gradient(cam, axis=0) * fps
    vc[np.linalg.norm(vc, axis=1) > 130] = 0
    cars = [(_track(c, n)) for c in shot["cars"]]
    pos = [F[:, :3] @ B.T for F in cars]
    vel = [np.nan_to_num(np.gradient(p, axis=0) * fps) for p in pos]
    ax = [np.einsum("ij,njk->nik", B, np.nan_to_num(_mats(F))) for F in cars]          # columns: left, up, ahead
    wild = [np.zeros(n) for _ in cars]
    for kind, f, c in events or []:
        g = {"dust": 9.0, "debris": 6.0, "rubber": 2.5, "slide": 3.0, "lockup": 2.0, "spark": 1.5}.get(kind, 0)
        if c < len(cars):
            t = np.arange(n) - (f - 1)
            wild[c] = np.maximum(wild[c], g * np.where(t >= 0, np.exp(-t * dt / .55), 0))
    px = 2 * math.tan(math.radians(float(shot["camera"][0][7]) / 2)) / float(shot.get("height", 1080))
    gain = 2.0 ** -float(scene.view_settings.exposure)
    P = np.zeros((0, 3)); V, A = P.copy(), P.copy(); S = np.zeros((0, 5))            # S: size, turn speed, phase, bend, sink
    pts = np.linspace(-.5, .5, 9)
    mat, made, coll = _material(bpy), 0, scene.collection
    rig = bpy.data.objects.new("fx_bits", None)
    coll.objects.link(rig)
    fr = np.arange(1, n + 1, dtype=np.float32)
    animate(rig, "location", [cam[:, 0], cam[:, 1], cam[:, 2]], fr)
    for f in range(-14, n):
        i = max(0, f)
        if who[i] < 0:
            P, V, A, S = P[:0], V[:0], A[:0], S[:0]
            continue
        sp = float(np.linalg.norm(vc[i]))
        ah = fwd[i] * [1, 1, 0]
        ah /= max(1e-6, np.linalg.norm(ah))
        lf = np.cross([0, 0, 1], ah)
        road = pos[who[i]][i, 2] - .015
        new = []
        # what always hangs over a race track: a few bits in the air, coming in with the road
        m = rng.poisson(k_ * .055 * sp * dt * 24)
        if m:
            o = cam[i] + ah * rng.uniform(5, 26, (m, 1)) + lf * rng.normal(0, 2.6, (m, 1))
            o[:, 2] = road + rng.gamma(1.5, .75, m)
            new.append((o, rng.normal(0, .8, (m, 3)), .8))
        for c, p in enumerate(pos):
            if c == who[i] or not np.isfinite(p[i, 0]):
                continue
            r = p[i] - cam[i]
            a, b = r @ ah, abs(r @ lf)
            v = float(np.linalg.norm(vel[c][i]))
            if not 2 < a < 48 or b > 9 or v < 8:
                continue
            m = min(260, rng.poisson(k_ * (1 - wet) * (2.4 * (v / 45) ** 1.5 * (1 + 2.2 * wild[c][i]) * (1.25 - a / 48)) * dt * 24))
            if m:
                M = ax[c][i]
                o = p[i] + M[:, 0] * rng.choice([-1, 1], (m, 1)) * rng.normal(.78, .16, (m, 1)) - M[:, 2] * rng.uniform(1.2, 2.6, (m, 1))
                o[:, 2] = p[i, 2] + rng.uniform(.03, .35, m)
                u = vel[c][i] * rng.beta(2.0, 3.2, (m, 1)) + M[:, 0] * rng.normal(0, 1.5, (m, 1))
                u[:, 2] = rng.gamma(2.2, 1.25, m) * (1 + .1 * wild[c][i])
                new.append((o + u * rng.random((m, 1)) * dt, u, 1.0))
        for o, u, big in new:
            m = len(o)
            P, V, A = np.concatenate([P, o]), np.concatenate([V, u]), np.concatenate([A, rng.normal(size=(m, 3))])
            S = np.concatenate([S, np.stack([big * rng.lognormal(0, .55, m), rng.lognormal(4.6, .6, m) * rng.choice([-1, 1], m), rng.uniform(0, 6.3, m),
                                             np.where(rng.random(m) < .4, rng.gamma(1.6, .016, m), .002), rng.uniform(.15, .8, m)], 1)])
        if f >= 0 and len(P):
            rel = P - cam[i]
            tau = pts * open_for * dt
            th = S[:, 1, None] * (f * dt + tau[None]) + S[:, 2, None]
            A2 = np.roll(A, 1, 1)
            X = rel[:, None] + (V - vc[i])[:, None] * tau[None, :, None] + (A[:, None] * np.cos(th)[..., None] + A2[:, None] * np.sin(th)[..., None]) * S[:, 3, None, None]
            X[..., 2] = np.maximum(X[..., 2], road + .012 - cam[i, 2])
            dep = X @ fwd[i]
            ok = (dep.min(1) > .35) & (dep[:, 4] < 40)
            X, dep, s = X[ok], dep[ok], S[ok]
            if len(X):
                r = np.linalg.norm(X, axis=2)
                off = np.degrees(np.arccos(np.clip(dep / r, -1, 1)))
                up = X[..., 2] / r
                # the beam: strong straight ahead, a weak spill all round; light falls off with the distance
                E = (np.exp(-(off / 17.0) ** 2) * np.where(up > 0, np.exp(-(up / .16) ** 2), 1) + .16 * np.exp(-(off / 48.0) ** 2)) / (1 + (r / 5.0) ** 2)
                d = np.gradient(X, axis=1)
                long_ = np.linalg.norm(X[:, -1] / dep[:, -1:] - X[:, 0] / dep[:, :1], axis=1) / px
                w = np.maximum(.0009 * s[:, 0, None], .62 * px * dep)                          # half as wide as a pixel and a bit, never thinner
                side = np.cross(d, X)
                side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-9)
                glint = 1 + .55 * np.sin(2.3 * th[ok] + 1.7 * s[:, 2, None])                    # flakes flash as they tumble
                lit = 5.2 * gain * E * s[:, 0, None] * glint / (1 + long_[:, None] / 90) ** .7
                lit *= np.sin(np.pi * (np.arange(9) + .7) / 9.4)[None] ** .5
                keep = lit.max(1) > .02 * gain
                X, side, w, lit = X[keep], side[keep], w[keep], lit[keep]
                m = len(X)
                if m:
                    vs = np.stack([X - side * w[..., None], X + side * w[..., None]], 2).reshape(-1, 3)
                    q = (np.arange(m)[:, None] * 9 + np.arange(8)[None]).ravel() * 2
                    me = bpy.data.meshes.new(f"fx_bits_{f}")
                    me.from_pydata(vs.tolist(), [], np.stack([q, q + 1, q + 3, q + 2], 1).tolist())
                    at = me.attributes.new("lit", "FLOAT_COLOR", "POINT")
                    cc = np.repeat(lit.reshape(-1), 2)[:, None] * [[1.0, .93, .78, 1.0]]
                    at.data.foreach_set("color", cc.astype(np.float32).ravel())
                    me.materials.append(mat)
                    ob = bpy.data.objects.new(me.name, me)
                    ob.parent = rig
                    coll.objects.link(ob)
                    animate(ob, "hide_render", [[1.0, 0.0, 1.0]], np.array([f, f + 1, f + 2], dtype=np.float32), interp="CONSTANT")
                    for a_ in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
                        setattr(ob, a_, False)
                    made += m
        if len(P):
            P = P + V * dt
            V = V * math.exp(-dt / .45) + rng.normal(0, 1.1 * math.sqrt(dt * 4), V.shape) * .35
            V[:, 2] -= 9.81 * S[:, 4] * dt
            low = P[:, 2] < road + .01
            V[low, 2] = np.abs(V[low, 2]) * .4
            P[low, 2] = road + .012
            keep = ((P - cam[i]) @ ah > .2) & (np.abs(P - cam[i]) < 70).all(1)
            P, V, A, S = P[keep], V[keep], A[keep], S[keep]
    print(f"nose camera at night: {made} lines from bits in the headlights, shutter open {open_for:.2f} of a picture", flush=True)
    return made


def _marks(folder, w, h, rng):
    """What a stone leaves in the glass, as the lens sees it: right in front of it, so far out of focus. Two long soft bands (a crack runs
    on past the edge), and a chip: a small smudge full of glints. -> pictures 0..1 on disk"""
    import bpy
    H, W = 540, int(round(540 * w / h))
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    sg = lambda q: 1 / (1 + np.exp(-np.clip(q, -60, 60)))
    soft = lambda d, half, a, b: sg((half + d) / a) * sg((half - d) / b)      # one edge softer than the other
    out = []

    def band(px, py, deg, half, bow, a, b, fade, run):
        t = math.radians(deg)
        u, v = (x - px) * math.cos(t) + (y - py) * math.sin(t), -(x - px) * math.sin(t) + (y - py) * math.cos(t)
        m = soft(v - bow * u * u / H, half * (1 + .12 * u / H), a, b)
        return m * (.72 + .28 * np.sin(u / H * 2.1 + fade)) * (.5 + .5 * np.tanh((u + run) / (.12 * H)))
    out.append(("band", band(W * .235, H * .42, 108, H * .043, .10, 5.0, 8.0, .4, H * 9)))
    out.append(("band", band(W * .20, H * .10, -31, H * .050, .16, 9.0, 6.0, 2.0, H * 9)))
    cx, cy = W * .335, H * .27
    r = np.hypot((x - cx) / 1.25, y - cy)
    n = np.zeros((H, W), np.float32)
    for _ in range(16):                                             # facets of the chip, each a small bent glint
        a_, q = rng.uniform(0, 6.3), rng.uniform(0, H * .030)
        px, py, t, l, k = cx + 1.25 * q * math.cos(a_), cy + q * math.sin(a_), rng.uniform(0, 6.3), rng.uniform(5, 15), rng.uniform(1.8, 4.0)
        u, v = (x - px) * math.cos(t) + (y - py) * math.sin(t), -(x - px) * math.sin(t) + (y - py) * math.cos(t)
        n += rng.uniform(.2, .8) * np.exp(-np.minimum((u / l) ** 2 + ((v - .02 * u * u) / k) ** 2, 60))
    out.append(("chip", np.clip(.42 * np.exp(-(r / (H * .031)) ** 4) + .75 * n * np.exp(-(r / (H * .042)) ** 4), 0, 1.6)))
    files = []
    for i, (kind, m) in enumerate(out):
        im = bpy.data.images.new(f"lmu_lens_{i}", W, H, float_buffer=True, alpha=False)
        im.colorspace_settings.name = "Non-Color"
        px = np.ones((H, W, 4), np.float32)
        px[..., :3] = m[::-1, :, None]
        im.pixels.foreach_set(px.ravel())
        im.filepath_raw = os.path.join(folder, f"lens_mark_{i}.exr")
        im.file_format = "OPEN_EXR"
        im.save()
        files.append((kind, im))
    return files


def stones(shot, events, n):
    """When a stone hits the glass: in the showers (somebody close ahead throwing dirt, his own wheels over a kerb or the grass), spread over
    the shot. -> frames"""
    k = int(float(os.environ.get("LMU_NOSE_STONES", "3")))
    who = riding(shot)
    if who is None or k <= 0 or n < 48:
        return []
    fps, t = float(shot["fps"]), np.arange(n)
    C = np.array([c[:3] for c in shot["camera"]], float)
    s = np.full(n, .02)
    for i, c in enumerate(shot["cars"]):
        F = _track(c, n)[:, :3]
        d = np.nan_to_num(np.linalg.norm(F - C, axis=1), nan=999)
        s += np.where((who != i) & (d < 60), np.exp(-d / 22), 0)
    for kind, f, c in events or []:
        g = {"dust": 1.0, "debris": 1.2, "rubber": .25, "slide": .3, "kerb": .3}.get(kind, 0)
        if g:
            s += g * np.where(t >= f, np.exp(-(t - f) / (.3 * fps)), 0) * (1 if c < len(who) and (who == c).any() else .5)
    s *= who >= 0
    got = []
    edge = np.linspace(.07, .72, k + 1) * n                          # one in each part, so it's seen to get worse
    for a, b in zip(edge[:-1], edge[1:]):
        a, b = int(a), max(int(b) - int(.8 * fps), int(a) + 1)
        got.append(a + int(np.argmax(s[a:b] + 1e-4 * np.cos(np.arange(b - a)))))
    return got


def day_look(scene, shot, night):
    """By day: metered for what's outside (the GoPro look is for a camera in the cockpit, which lets that blow out), highlights kept."""
    if riding(shot) is None or night >= .5 or shot.get("look") != "gopro":
        return False
    v = scene.view_settings
    v.view_transform, v.look = "AgX", "AgX - Medium High Contrast"
    v.exposure = float(shot.get("exposure", 0.0)) - 1.10 + 1.7 * night
    for n in scene.compositing_node_group.nodes:
        if n.type == "BRIGHTCONTRAST":
            n.inputs["Contrast"].default_value = 0.0
        elif n.type == "HUE_SAT":
            n.inputs["Saturation"].default_value = 1.12
    print(f"nose camera by day: exposure {v.exposure:.2f}, highlights kept", flush=True)
    return True


def broken(scene, shot, events, folder, night=1.0):
    """Stones that hit the camera and break its glass (as in the 911 Cup clip): a jolt, and from then on soft pale bands and a glinting
    chip that stay where they are, lit by whatever is bright in the picture. LMU_NOSE_STONES: how many (0 = none)."""
    import bpy
    n = len(shot["camera"])
    at = stones(shot, events, n)
    if not at:
        return []
    ng = scene.compositing_node_group
    out = next(q for q in ng.nodes if q.type == "GROUP_OUTPUT")
    lens = next((q for q in ng.nodes if q.type == "LENSDIST"), None)
    src = lens.outputs[0] if lens else out.inputs[0].links[0].from_socket
    follow = [l.to_socket for l in src.links]
    N, L = ng.nodes.new, ng.links.new
    w, h = scene.render.resolution_x, scene.render.resolution_y
    rng = np.random.default_rng(int(float(shot.get("start_time", 0)) * 10) % 2 ** 31 + 5)
    marks = _marks(folder, w, h, rng)
    px = w * scene.render.resolution_percentage / 100

    def blur(sock, size):
        b = N("CompositorNodeBlur")
        L(sock, b.inputs["Image"])
        b.inputs["Size"].default_value = (size, size)
        try:
            b.inputs["Type"].default_value = "Fast Gaussian"
        except Exception:  # noqa: BLE001
            pass
        return b.outputs[0]

    def mix(kind, fac, a, b):
        m = N("ShaderNodeMix")
        m.data_type, m.blend_type, m.clamp_factor = "RGBA", kind, True
        c = [i for i in m.inputs if i.type == "RGBA"]
        for s, v in ((m.inputs[0], fac), (c[0], a), (c[1], b)):
            if isinstance(v, (int, float, tuple)):
                s.default_value = v
            else:
                L(v, s)
        return next(o for o in m.outputs if o.type == "RGBA")
    glow, near = blur(src, px * .30), blur(src, px * .012)
    cur = src
    shift = scene.camera.data
    jolt = not (shift.animation_data and shift.animation_data.action and any("shift" in c.data_path for l in shift.animation_data.action.layers for s in l.strips
                                                                          for b in s.channelbags for c in b.fcurves))
    x0, y0 = shift.shift_x, shift.shift_y
    t = np.arange(n)
    for i, f in enumerate(at):
        kind, im = marks[i % len(marks)]
        img = N("CompositorNodeImage")
        img.image = im
        sc = N("CompositorNodeScale")
        for k in ("X", "Y"):
            sc.inputs[k].default_value = px / im.size[0]
        L(img.outputs[0], sc.inputs[0])
        tr = N("CompositorNodeTranslate")                               # (its steadying moves the picture, the glass stays)
        L(sc.outputs[0], tr.inputs[0])
        amount = N("ShaderNodeMath")
        amount.operation, amount.label = "MULTIPLY", f"stone {i + 1}"
        L(tr.outputs[0], amount.inputs[0])
        a = np.where(t < f, 0, 1 - .62 * np.exp(-(t - f) / 3.0)) * (1 - .10 * np.sin(t / 19.0 + i))
        for s, v, m in ((amount.inputs[1], a, .004), (tr.inputs["X"], px * .0045 * (np.sin(t / 7.3 + i) + .6 * np.sin(t / 3.1 + 2 * i)), .4),
                        (tr.inputs["Y"], px * .0035 * (np.sin(t / 6.1 + 2 * i) + .6 * np.sin(t / 2.7 + i)), .4)):
            last = None
            for g in range(max(0, f - 1), n):
                if last is None or abs(v[g] - last) > m or g <= f + 8 or g == n - 1:
                    s.default_value = float(v[g])
                    s.keyframe_insert("default_value", frame=g + 1)
                    last = v[g]
        if kind == "chip":
            seen = mix("MULTIPLY", 1.0, glow, (2.9, 2.75, 2.45, 1)) if night > .5 else mix("MULTIPLY", 1.0, glow, (1.25, 1.25, 1.22, 1))
            cur = mix("MIX", _times(N, L, amount.outputs[0], .80 if night > .5 else .55), cur, seen)
        else:
            veil = mix("MULTIPLY", 1.0, glow, (.62, .66, .50, 1) if night > .5 else (.46, .48, .43, 1))
            seen = mix("ADD", 1.0, mix("MULTIPLY", 1.0, near, (.58, .58, .56, 1) if night > .5 else (.36, .36, .35, 1)), veil)
            cur = mix("MIX", _times(N, L, amount.outputs[0], .86), cur, seen)
        if jolt:
            for g in range(f - 1, min(n, f + 9)):
                q = 0 if g < f else math.exp(-(g - f) / 2.2) * (-1) ** (g - f)
                shift.shift_x, shift.shift_y = x0 + .006 * q, y0 + .011 * q
                shift.keyframe_insert("shift_x", frame=g + 1)
                shift.keyframe_insert("shift_y", frame=g + 1)
    r = N("NodeReroute")
    r.label = "lmu_broken"
    L(cur, r.inputs[0])
    for s in follow:
        L(r.outputs[0], s)
    print("nose camera: stones hit the glass at " + ", ".join(f"{f / float(shot['fps']):.1f} s" for f in at), flush=True)
    return at


def _times(N, L, sock, k):
    m = N("ShaderNodeMath")
    m.operation, m.use_clamp = "MULTIPLY", True
    L(sock, m.inputs[0])
    m.inputs[1].default_value = k
    return m.outputs[0]


def grade(scene, shot, night, gain=5.0, hold=.72, wb=(1.0, .985, .70), lift=(.0022, .0040, .0085)):
    """What the camera makes of a picture that is mostly night and partly its own headlights: opened up for the dark, the bright
    places pulled down as a whole so the road keeps its streaks, a soft end to the whites, warm. Right after the lens; takes the place of
    the look's own contrast, which cut everything dark to black here. Matched to the 911 Cup clip."""
    if riding(shot) is None or night < .5:
        return False
    ng = scene.compositing_node_group
    out = next(n for n in ng.nodes if n.type == "GROUP_OUTPUT")
    lens = next((n for n in ng.nodes if n.type == "LENSDIST"), None)
    src = lens.outputs[0] if lens else out.inputs[0].links[0].from_socket
    src = next((n.outputs[0] for n in ng.nodes if n.label == "lmu_broken"), src)
    N, L = ng.nodes.new, ng.links.new

    def m(op, a, b=None):
        n = N("ShaderNodeMath")
        n.operation = op
        for s, v in zip(n.inputs, (a, b)):
            if isinstance(v, (int, float)):
                s.default_value = v
            elif v is not None:
                L(v, s)
        return n.outputs[0]
    sep = N("CompositorNodeSeparateColor")
    L(src, sep.inputs[0])
    for g_ in ng.nodes:                                              # its own headlights on the road: no haze of light over the horizon in the clip
        if g_.type == "GLARE" and g_.name != "lmu_star" and not g_.name.startswith("lmu_star"):
            g_.inputs["Strength"].default_value *= .15
    ch = [m("MULTIPLY", m("MAXIMUM", sep.outputs[i], 0.0), gain) for i in range(3)]
    y = m("ADD", m("ADD", m("MULTIPLY", ch[0], .2126), m("MULTIPLY", ch[1], .7152)), m("MULTIPLY", ch[2], .0722))
    bl = N("CompositorNodeBlur")
    w = scene.render.resolution_x * scene.render.resolution_percentage / 100
    L(m("LOGARITHM", m("ADD", y, 1e-3), math.e), bl.inputs["Image"])
    bl.inputs["Size"].default_value = (w * .136, w * .136)
    try:
        bl.inputs["Type"].default_value = "Fast Gaussian"
    except Exception:  # noqa: BLE001
        pass
    k = m("POWER", m("MAXIMUM", m("DIVIDE", m("EXPONENT", bl.outputs[0]), .42), 1.0), -hold)
    com = N("CompositorNodeCombineColor")
    for i in range(3):
        x = m("ADD", m("MULTIPLY", m("MULTIPLY", ch[i], k), wb[i]), lift[i])
        hi = m("ADD", m("MULTIPLY", m("SUBTRACT", 1.0, m("EXPONENT", m("DIVIDE", m("SUBTRACT", x, .55), -.45))), .45), .55)
        up = m("GREATER_THAN", x, .55)
        L(m("ADD", m("MULTIPLY", hi, up), m("MULTIPLY", x, m("SUBTRACT", 1.0, up))), com.inputs[i])
    L(com.outputs[0], out.inputs[0])
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.0
    print("nose camera at night: graded like the action camera", flush=True)
    return True
