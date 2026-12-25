"""carparts.py: a game car's meshes taken apart where the real car comes apart. The painted body is one mesh, but the gaps between its
panels are modelled: along them the surface folds sharply. What lies between folds is a panel."""
import math, re
import numpy as np
import bpy


def polys(o):
    me = o.data
    m = np.array(o.matrix_world)
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    p = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    ls, lt, lv = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32), np.empty(len(me.loops), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    me.loops.foreach_get("vertex_index", lv)
    return p, ls, lt, lv


def flood(n, I, J):
    lab = np.arange(n)
    for _ in range(6000):
        mn = np.minimum(lab[I], lab[J])
        new = lab.copy()
        np.minimum.at(new, I, mn)
        np.minimum.at(new, J, mn)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    return lab


def panels(o, fold=24.0, own=.055, world=None):
    """which panel each face belongs to: (label per face, {label: (area, lowest corner, highest corner, middle)})"""
    p, ls, lt, lv = polys(o)
    if world is not None:
        p = world[0]
    n = len(ls)
    _u, w = np.unique(np.round(p / 2e-4).astype(np.int64), axis=0, return_inverse=True)
    w = w.ravel()
    f = np.repeat(np.arange(n), lt)
    nx = np.arange(len(lv)) + 1
    nx[ls + lt - 1] = ls
    a, b = w[lv], w[lv[nx]]
    P = p[lv]
    ln = np.linalg.norm(P - P[nx], axis=1)
    k = a != b
    e = np.minimum(a, b)[k].astype(np.int64) * (w.max() + 1) + np.maximum(a, b)[k]
    s = np.argsort(e, kind="stable")
    e, ff, ln = e[s], f[k][s], ln[k][s]
    same = np.flatnonzero(e[1:] == e[:-1])
    I, J, W = ff[same], ff[same + 1], ln[same]
    p0 = P[ls]
    c = np.cross(P - p0[f], P[nx] - p0[f])
    N = np.stack([np.bincount(f, c[:, j], n) for j in range(3)], 1)
    A = np.linalg.norm(N, axis=1) / 2
    N /= np.maximum(2 * A, 1e-12)[:, None]
    bend = np.degrees(np.arccos(np.clip((N[I] * N[J]).sum(1), -1, 1)))
    lab = flood(n, I[bend < fold], J[bend < fold])
    isl = flood(n, I, J)
    mid = np.stack([np.bincount(f, P[:, j], n) / lt for j in range(3)], 1)
    ar = np.bincount(lab, A, n)
    big = ar >= own
    # everything small goes with the panel it shares the longest edge with
    for _ in range(40):
        x, y = lab[I], lab[J]
        go = (x != y) & (big[x] != big[y])
        if not go.any():
            break
        s_, b_ = np.where(big[x], y, x)[go], np.where(big[x], x, y)[go]
        key = s_.astype(np.int64) * n + b_
        u, inv = np.unique(key, return_inverse=True)
        t = np.bincount(inv, W[go])
        o_ = np.argsort(t)
        to = np.arange(n)
        to[(u // n)[o_]] = (u % n)[o_]                           # (the longest is written last)
        lab = to[lab]
    # islands without a big panel in them: on their own if they amount to something, else with whatever is nearest
    left = np.flatnonzero(~big[lab])
    lab[left] = isl[left] + 0
    ia = np.bincount(isl, A, n)
    solo = np.zeros(n, bool)
    for q in np.unique(isl[left]):
        if ia[q] > .006:
            solo[q] = True
    names = np.unique(lab[np.setdiff1d(np.arange(n), left)]) if len(left) < n else []
    if len(names):
        cen = {q: mid[lab == q] for q in names}
        for q in np.unique(isl[left]):
            if not solo[q]:
                m_ = mid[(isl == q)].mean(0)
                lab[left[isl[left] == q]] = min(names, key=lambda k_: np.linalg.norm(cen[k_] - m_, axis=1).min())
    info = {}
    for q in np.unique(lab):
        on = lab == q
        v = P[on[f]]
        info[int(q)] = (float(A[on].sum()), v.min(0), v.max(0), (mid[on] * A[on][:, None]).sum(0) / max(1e-9, A[on].sum()))
    return lab, info


def name_gt(info):
    """what a GT3's panels are called, from where they are"""
    out, used = {}, {}
    y0, y1 = min(i[1][1] for i in info.values()), max(i[2][1] for i in info.values())
    for q, (ar, lo, hi, c) in sorted(info.items(), key=lambda i: -i[1][0]):
        wide, mid = hi[0] - lo[0], abs(c[0]) < .12
        x, y, z = abs(c[0]), c[1], c[2]
        long_ = hi[1] - lo[1]
        side = " left" if c[0] > 0 else " right"
        if mid:
            side = ""
            if y < y0 + .75 and z < .09:
                n = "Splitter"
            elif y < -1.45 and wide > 1.7:
                n = "Nose (front bumper)"
            elif y < -1.0 and z > .45 and wide > 1.2 and ar > .6:
                n = "Bonnet"
            elif y < -.9 and z > .5:
                n = "Windscreen cowl"
            elif -.6 < y < .3 and z > .9:
                n = "Roof middle"
            elif y < 1.2 and z > .75:
                n = "Engine cover"
            elif y > 1.5 and z > .60 and wide > 1.3:
                n = "Rear deck spoiler"
            elif z > .62:
                n = "Rear deck"
            elif y > 1.6:
                n = "Rear bumper"
            else:
                n = "Middle panel"
        else:
            if y < -1.9 and z < .1:
                n = "Splitter end"
            elif y < -1.7 and z < .42 and ar < .12:
                n = "Dive plane"
            elif y < -1.6 and .32 < z < .52 and ar < .3:
                n = "Headlight surround"
            elif y < -1.05 and z > .40:
                n = "Front fender"
            elif ar > .9 and y < .0:
                n = "Door"
            elif ar > .9:
                n = "Rear fender"
            elif z > .93:
                n = "Roof panel"
            elif y < .3 and z > .7:
                n = "Window frame"
            elif y > 1.4 and .15 < z < .55 and x > .7 and ar < .07:
                n = "Rear louvre"
            elif y > 1.4 and z > .1 and x > .7:
                n = "Rear corner"
            elif -1.2 < y < -.4 and x > .9:
                n = "Door blade"
            elif z < .35 and x > .8:
                n = "Side skirt"
            elif y > .8 and z < .3:
                n = "Diffuser side"
            else:
                n = "Side panel"
        k = n + side
        used[k] = used.get(k, 0) + 1
        out[q] = k if used[k] == 1 else f"{k} {used[k]}"
    return out


def islands(o, own=150):
    """faces that hang together, the little ones with their nearest big neighbour"""
    p, ls, lt, lv = polys(o)
    n = len(ls)
    _u, w = np.unique(np.round(p / 2e-4).astype(np.int64), axis=0, return_inverse=True)
    f, q = np.repeat(np.arange(n), lt), w.ravel()[lv]
    lab = np.arange(q.max() + 1)
    for _ in range(6000):
        mn = np.full(n, 1 << 60)
        np.minimum.at(mn, f, lab[q])
        new = lab.copy()
        np.minimum.at(new, q, mn[f])
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    fl = lab[q[ls]]
    u, inv, cnt = np.unique(fl, return_inverse=True, return_counts=True)
    P = p[lv]
    lo, hi = np.full((len(u), 3), 99.0), np.full((len(u), 3), -99.0)
    np.minimum.at(lo, inv[f], P)
    np.maximum.at(hi, inv[f], P)
    big = np.flatnonzero(cnt >= own)
    to = np.arange(len(u))
    if len(big):
        vol = np.prod(hi[big] - lo[big] + .02, axis=1)
        for i in np.flatnonzero(cnt < own):
            c = (lo[i] + hi[i]) / 2
            d = np.linalg.norm(np.maximum(0, np.maximum(lo[big] - c, c - hi[big])), axis=1)
            to[i] = big[np.argmin(d + .02 * vol)]
    fl = to[inv]
    info = {int(k): (int((fl == k).sum()), P[(fl == k)[f]].min(0), P[(fl == k)[f]].max(0)) for k in np.unique(fl)}
    return fl, info


def take(o, faces, name, coll):
    """a new object with only these faces of o, shaded as they were"""
    import bmesh
    c = o.copy()
    c.data = o.data.copy()
    c.name = c.data.name = name
    me = c.data
    nr = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nr)
    me.attributes.new("lmu_nrm", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", nr)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    keep = np.zeros(len(bm.faces), bool)
    keep[faces] = True
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(~keep)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    at = me.attributes.get("lmu_nrm")
    nr = np.empty(len(me.loops) * 3, np.float32)
    at.data.foreach_get("vector", nr)
    me.attributes.remove(at)
    if len(me.loops):
        me.normals_split_custom_set(nr.reshape(-1, 3).tolist())
    coll.objects.link(c)
    return c


def origin_to_middle(o):
    from mathutils import Matrix, Vector
    v = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    mid = (v.min(0) + v.max(0)) / 2
    o.data.vertices.foreach_set("co", (v - mid).astype(np.float32).ravel())
    M = o.matrix_world @ Matrix.Translation(Vector(mid.tolist()))
    o.parent = None
    o.matrix_world = M
    o.data.update()
