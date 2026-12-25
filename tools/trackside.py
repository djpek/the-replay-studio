"""Small life round the track: trees, grass and ferns leaning in the wind, and clumps of tyre rubber beside the racing line.
LMU_SWAY and LMU_LITTER scale them (0 = off)."""
import math, os
import bpy
import numpy as np
from mathutils import Vector


def sway(amount=1.0):
    """Every plant is a copy on a point with a turn: the wind is added to that turn, stronger in gusts that cross the track."""
    k = amount * float(os.environ.get("LMU_SWAY", "1"))
    if k <= 0:
        return
    n = 0
    for o in bpy.data.objects:
        if not o.name.startswith("lmu_") or o.name.startswith("lmu_crowd"):
            continue
        for md in o.modifiers:
            ng = md.node_group if md.type == "NODES" else None
            if ng is None or ng.get("lmu_sway"):
                continue
            iop = next((x for x in ng.nodes if x.bl_idname == "GeometryNodeInstanceOnPoints"), None)
            if iop is None or not iop.inputs["Rotation"].is_linked:
                continue
            tree = "tree" in o.name
            A, w = ((.0055, 1.3) if tree else (.085, 3.1))
            N, L = ng.nodes.new, ng.links.new
            t = N("GeometryNodeInputSceneTime").outputs["Seconds"]
            pos = N("GeometryNodeInputPosition").outputs[0]
            shift = N("ShaderNodeCombineXYZ")
            for a, v in (("X", -3.2), ("Y", -1.4), ("Z", .35)):
                mm = N("ShaderNodeMath")
                mm.operation = "MULTIPLY"
                L(t, mm.inputs[0])
                mm.inputs[1].default_value = v
                L(mm.outputs[0], shift.inputs[a])
            mv = N("ShaderNodeVectorMath")
            L(pos, mv.inputs[0])
            L(shift.outputs[0], mv.inputs[1])
            gust = N("ShaderNodeTexNoise")
            gust.inputs["Scale"].default_value = .045
            gust.inputs["Detail"].default_value = 1.0
            L(mv.outputs[0], gust.inputs["Vector"])
            quick = N("ShaderNodeTexNoise")
            quick.noise_dimensions = "4D"
            quick.inputs["Scale"].default_value = .9 if tree else 1.7
            quick.inputs["Detail"].default_value = 0.0
            L(pos, quick.inputs["Vector"])
            wt = N("ShaderNodeMath")
            wt.operation = "MULTIPLY"
            L(t, wt.inputs[0])
            wt.inputs[1].default_value = w * .32
            L(wt.outputs[0], quick.inputs["W"])
            c = N("ShaderNodeVectorMath")
            c.operation = "SUBTRACT"
            L(quick.outputs["Color"], c.inputs[0])
            c.inputs[1].default_value = (.5, .5, .5)
            s = N("ShaderNodeMapRange")
            L(gust.outputs[0], s.inputs["Value"])
            for q, v in (("From Min", .32), ("From Max", .68), ("To Min", .5 * A * k), ("To Max", 4.2 * A * k)):
                s.inputs[q].default_value = v
            m = N("ShaderNodeVectorMath")
            m.operation = "SCALE"
            L(c.outputs[0], m.inputs[0])
            L(s.outputs[0], m.inputs["Scale"])
            flat = N("ShaderNodeVectorMath")
            flat.operation = "MULTIPLY"
            L(m.outputs[0], flat.inputs[0])
            flat.inputs[1].default_value = (1, 1, 0)
            ad = N("ShaderNodeVectorMath")
            old = iop.inputs["Rotation"].links[0].from_socket
            L(old, ad.inputs[0])
            L(flat.outputs[0], ad.inputs[1])
            L(ad.outputs[0], iop.inputs["Rotation"])
            ng["lmu_sway"] = 1
            n += 1
    print(f"wind: {n} kinds of plants lean in it", flush=True)


def _clump(rng, long_):
    """one lump of rolled-up tyre rubber: a crooked, lumpy sausage"""
    n, m = (9, 6) if long_ else (6, 6)
    t = np.linspace(0, 1, n)
    th = np.linspace(0, 2 * np.pi, m + 1)[:-1]
    L = .055 if long_ else .022
    rad = (.0050 if long_ else .0075) * np.sqrt(np.clip(np.sin(np.pi * np.clip(t, .04, .96)), 0, 1)) * rng.uniform(.65, 1.35, n)
    c = np.c_[L * (t - .5), .010 * np.sin(rng.uniform(3, 7) * t + rng.uniform(0, 6)) * (1.4 if long_ else .5), .004 + .005 * rng.random() * np.sin(np.pi * t)]
    r = rad[:, None] * rng.uniform(.7, 1.3, (n, m))
    p = (c[:, None] + np.stack([np.zeros((n, m)), r * np.cos(th), r * np.sin(th)], -1)).reshape(-1, 3)
    p[:, 2] -= p[:, 2].min()
    k = np.arange(m)
    f = np.concatenate([np.stack([k + m * a, (k + 1) % m + m * a, (k + 1) % m + m * (a + 1), k + m * (a + 1)], -1) for a in range(n - 1)])
    return p, f


def rubber(marbles, lens, ground, centres):
    """Clumps of tyre rubber beside the racing line, where the cars throw them and never sweep: `marbles` = (lowest x y, cell in m,
    how thick they lie 0..1 per cell) from the lines everybody drove. Only as far as the lens can show one."""
    k = float(os.environ.get("LMU_LITTER", "1"))
    if k <= 0 or marbles is None:
        return 0
    rng = np.random.default_rng(5)
    lo, cell, a = marbles
    iy, ix = np.nonzero(a > .12)
    P = np.c_[lo[0] + (ix + .5) * cell, lo[1] + (iy + .5) * cell]
    C = np.asarray(centres, float)
    # heights: the nearest place a car has been
    keep = np.zeros(len(P), bool)
    z = np.zeros(len(P))
    for s in range(0, len(P), 4000):
        d = ((P[s:s + 4000, None] - C[None, :, :2]) ** 2).sum(2)
        j = d.argmin(1)
        z[s:s + 4000] = C[j, 2]
        keep[s:s + 4000] = d[np.arange(len(j)), j] < 45.0 ** 2
    P, z, w = P[keep], z[keep], a[iy, ix][keep]
    far = lens(np.c_[P, z])
    ok = far < 55
    P, z, w, far = P[ok], z[ok], w[ok], far[ok]
    if not len(P):
        return 0
    drift = .5 + .5 * np.sin(P[:, 0] * .9 + 2.1 * np.sin(P[:, 1] * .7)) * np.sin(P[:, 1] * 1.1 + 1.0)      # they gather in drifts
    want = np.clip(w, 0, 1) ** 1.3 * (.25 + 1.5 * drift ** 2) * 5.0 * cell ** 2 * k
    want *= min(1.0, 60000 / max(1.0, want.sum()))
    n = rng.poisson(want)
    q = np.repeat(np.arange(len(P)), n)
    xy = P[q] + rng.uniform(-.5, .5, (len(q), 2)) * cell
    h = ground(np.c_[xy, z[q]])
    ok = np.isfinite(h) & (np.abs(h - z[q]) < 1.5)
    xy, h = xy[ok], h[ok]
    if not len(xy):
        return 0
    m = bpy.data.materials.new("lmu_rubber_clumps")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.017, .017, .018, 1), .85
    kinds = [_clump(rng, i % 3 == 0) for i in range(9)]
    which = rng.integers(0, 9, len(xy))
    V, F, at = [], [], 0
    for i, (v, f) in enumerate(kinds):
        g = np.flatnonzero(which == i)
        if not len(g):
            continue
        an = rng.uniform(0, 2 * np.pi, len(g))
        s = np.clip(rng.lognormal(-.25, .45, len(g)), .3, 2.2)
        c, sn = np.cos(an), np.sin(an)
        p = v[None] * s[:, None, None]
        p = np.stack([p[..., 0] * c[:, None] - p[..., 1] * sn[:, None], p[..., 0] * sn[:, None] + p[..., 1] * c[:, None], p[..., 2]], -1)
        p += np.c_[xy[g], h[g] + .001][:, None]
        V.append(p.reshape(-1, 3))
        F.append((f[None] + (np.arange(len(g)) * len(v))[:, None, None] + at).reshape(-1, 4))
        at += len(g) * len(v)
    V, F = np.concatenate(V), np.concatenate(F)
    me = bpy.data.meshes.new("lmu_rubber_clumps")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(F) * 4)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 4)
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.materials.append(m)
    me.update()
    ob = bpy.data.objects.new("lmu_rubber_clumps", me)
    bpy.context.scene.collection.objects.link(ob)
    print(f"rubber clumps: {len(xy)} beside the racing line", flush=True)
    return len(xy)


def grain(path, strength=1.0):
    """A sensor's own noise on a finished photo: fine, a little stronger in the mid tones, hardly any colour."""
    k = strength * float(os.environ.get("LMU_GRAIN", "1"))
    if k <= 0:
        return
    import OpenImageIO as oiio
    b = oiio.ImageBuf(path)
    a = b.get_pixels(oiio.UINT8)
    h, w = a.shape[:2]
    rng = np.random.default_rng(1)
    for y in range(0, h, 256):
        t = a[y:y + 256, :, :3].astype(np.float32)
        l = t.mean(2, keepdims=True) / 255
        s = k * (1.0 + 2.6 * np.sqrt(np.clip(l, 0, 1)) * (1.15 - l))
        nl = rng.standard_normal((len(t), w, 1), np.float32)
        nl = (nl + np.roll(nl, 1, 1)) * .72
        t += s * (nl + .35 * rng.standard_normal(t.shape, np.float32))
        a[y:y + 256, :, :3] = np.clip(t + .5, 0, 255).astype(np.uint8)
    out = oiio.ImageBuf(oiio.ImageSpec(w, h, a.shape[2], oiio.UINT8))
    out.set_pixels(b.roi, a)
    out.write(path)
