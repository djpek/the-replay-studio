"""sides.py: a side that took a hard knock (the replay's own contacts between the wheels: car_health.sides) gets a new panel at a long stop:
the door and the skirt below the window line. One man undoes it, pulls it off and takes it away; another one comes with the new one, holds
it to the car, pushes it on and does it up."""
import math, re
import bpy
import numpy as np
from mathutils import Matrix
import bodywork, crash, parts
import performer as pf


def stands(st, x):
    """the car in the job's axes at that time"""
    P, Q = st.PQ
    i = int(np.clip((x - st.t0) * st.fps, 0, st.n - 1))
    m = np.eye(4)
    if np.linalg.norm(P[i][:2] - st.J[:2, 3]) < 1.2 and 0 <= (x - st.t0) * st.fps < st.n:
        m[:3, :3] = np.stack([crash.qrot(Q[i], v) for v in np.eye(3)], 1)
        m[:3, 3] = P[i]
        return np.linalg.inv(st.J) @ m
    m[2, 3] = np.mean([w[2] - w[1][2] for w in st.W.values()]) + st.lift
    return m


def cut_out(st, s, W):
    """the panel cut out of the car's own bodywork: ([pieces], its lowest corner, its highest corner), or None. Car axes."""
    root = st.root
    R = float(np.mean([w[2] for w in W.values()]))
    yf, yr, hz = st.hubs["F"][1], st.hubs["R"][1], (st.hubs["F"][2] + st.hubs["R"][2]) / 2
    y0, y1, z1, x0 = yf + 1.42 * R, yr - 1.40 * R, hz + .43, .60 * st.half
    out = []
    for o, p, m in crash.skin(root, st.objs):
        names = [x.name if x else "" for x in o.data.materials] or [""]
        ok = np.array([bool(bodywork.PAINT.search(x)) or bool(bodywork.STUCK.search(x)) for x in names])
        if not ok.any() or bodywork.STAYS.search(o.name) or re.search(r"engine|mirror|chassis", o.name, re.I) or bodywork._is_wing(o, root):
            continue
        q = (s * p[:, 0] > x0) & (p[:, 1] > y0) & (p[:, 1] < y1) & (p[:, 2] < z1)
        if q.sum() < 4:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()

        def look():
            p_ = crash._car_points(o, m)
            ls, lt, mi, lv = bodywork._polys(o.data)
            lo, hi = np.minimum.reduceat(p_[lv], ls, axis=0), np.maximum.reduceat(p_[lv], ls, axis=0)
            return ok[np.minimum(mi, len(names) - 1)], lo, hi, np.add.reduceat(p_[lv], ls, axis=0) / lt[:, None]
        for ax, lim in ((1, y0), (1, y1), (2, z1), (0, s * x0)):
            on, lo, hi, _c = look()
            x = np.flatnonzero(on & (lo[:, ax] < lim - 1e-4) & (hi[:, ax] > lim + 1e-4) & (hi[:, 1] > y0) & (lo[:, 1] < y1) & (lo[:, 2] < z1) & ((s * lo[:, 0] > x0 - .02) | (s * hi[:, 0] > x0 - .02)))
            if len(x):
                bodywork._slice(o, m, x, lim, ax)
        on, _lo, _hi, c = look()
        take = on & (s * c[:, 0] > x0) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] < z1)
        if take.sum() < 2:
            continue
        out.append(crash._part(o, np.flatnonzero(take), f"lmu_side_{o.name}"))
        crash._keep(o, np.flatnonzero(~take))
    if sum(len(q.data.polygons) for q in out) < 30:
        return None
    P = np.concatenate([bodywork.solid(q, crash.in_car(q, root)) for q in out])
    return out, np.percentile(P, .3, axis=0), np.percentile(P, 99.7, axis=0), P


def behind(st, s, lo, hi):
    """what's under it: the side of the tub, two bars, its catches"""
    import pitcrew as pc
    x = s * (.60 * st.half - .015)
    k, d, a = pc._mat("lmu_u_dark", (.004, .004, .005), .9), pc._mat("lmu_link_dark", (.035, .036, .04), .32, .8), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0)
    T = []
    for z in (lo[2] + .09, (lo[2] + hi[2]) / 2 + .03, hi[2] - .07):
        T.append(((x + s * .05, lo[1] + .02, z), (x + s * .05, hi[1] - .02, z), .019, .019, d))
    for y in np.linspace(lo[1] + .18, hi[1] - .18, 4):
        T += [((x + s * .03, y, lo[2] + .05), (x + s * .03, y + .10, hi[2] - .04), .014, .014, d), ((x + s * .05, y, hi[2] - .06), (x + s * .11, y, hi[2] - .06), .010, .010, a)]
    me = pc._tubes(f"lmu_side_frame_{st.key}_{'l' if s > 0 else 'r'}", T, 10)
    v = [(x, lo[1] - .03, lo[2] - .02), (x, hi[1] + .03, lo[2] - .02), (x, hi[1] + .03, hi[2] + .03), (x, lo[1] - .03, hi[2] + .03)]
    q = bpy.data.meshes.new(me.name + "_wall")
    q.from_pydata([tuple(map(float, c)) for c in v], [], [(0, 1, 2, 3)])
    q.materials.append(k)
    return [me, q]


def change(st, side, W, a, b):
    """st: the pit stop, side: 'left' or 'right' (the driver's), from a until b there's time for it (s). Returns when it's done."""
    import pitcrew as pc
    t, g = st.t, st.g
    s = 1.0 if side == "left" else -1.0
    key = "side_" + side
    if key not in st.cuts:
        got = cut_out(st, s, W)
        st.cuts[key] = dict(got=got, keep=got[0] if got else [])
    got = st.cuts[key]["got"]
    if got is None:
        print(f"repair: car {st.key} has no panel on its {side} that comes off", flush=True)
        return a
    here, lo, hi, P = got
    mid = (lo + hi) / 2
    V = lambda q: np.tile(np.asarray(q, float), (len(t), 1))
    nose = lambda v: pf.nrm(np.asarray(v, float) + 1e-9)
    mine = s == g
    C0 = np.asarray(stands(st, a + 2))
    M0 = C0[:3, :3] @ mid + C0[:3, 3]                            # where the panel's middle is while it's on
    w_ = min(st.wall or 5.0, 5.0)
    ye = st.ends[1]
    y_old, y_new = (.55, -.75) if "tail" not in st.mend else (-.15, -1.25)
    store = lambda y: np.array([g * (w_ - (.62 if st.wall else .75)), y])
    fast = float(np.clip((b - a) / 14.0, .74, 1.0))
    U = {}
    x = a + (.2 if mine else 1.6)
    for k_, d_ in (("undo", 2.3), ("off", .42), ("new", 1.15), ("on", .55), ("do", 2.5), ("pat", .5)):
        U[k_] = (x, x + d_ * fast)
        x = U[k_][1]
    e = -1.0 if "tail" in st.mend and "nose" not in st.mend else 1.0      # round which end, if it's on the far side
    yw = st.ends[0 if e < 0 else 1]
    corner = [] if mine else [np.array(q) for q in ((s * 1.95, yw + e * .15), (s * .75, yw + e * 1.15), (g * .95, yw + e * 1.15), (g * 1.95, yw + e * .05))]
    spot = np.array([s * (abs(M0[0]) + .56), M0[1]])
    back = spot + [s * .42, 0]
    look_car = -s * math.pi / 2
    yaw = lambda p_, q_: math.atan2(q_[0] - p_[0], -(q_[1] - p_[1]))
    wall_way = g * math.pi / 2                                   # facing the wall

    def way(t1, P_, v, before):
        """[(when, place)] along P_, there at t1 (before) or off at t1"""
        d = np.r_[0, np.cumsum([math.dist(p_, q_) for p_, q_ in zip(P_[:-1], P_[1:])])]
        return [(t1 + ((q - d[-1]) if before else q) / v, float(p_[0]), float(p_[1])) for q, p_ in zip(d, P_)]

    def facing(path, i0, i1, f0, f1):
        """he looks where he goes, between two places in his path"""
        out = [(path[i0][0], f0)]
        for p_, q_ in zip(path[i0:i1], path[i0 + 1:i1 + 1]):
            if math.dist(p_[1:], q_[1:]) > .3 and q_[0] - p_[0] > .05:
                out.append((p_[0] + .35 * (q_[0] - p_[0]), yaw(p_[1:], q_[1:])))
        out.append((path[i1][0], f1))
        r = [out[0]]
        for q_, a_ in out[1:]:
            if q_ > r[-1][0] + .02:
                r.append((q_, r[-1][1] + math.remainder(a_ - r[-1][1], 2 * math.pi)))
        return r
    H_ = float(hi[2] - lo[2])
    floor = H_ / 2 + .012                                        # how high its middle is when it stands on the ground
    zc = float(M0[2])
    carry = max(zc + .10, floor + .42)
    grip = [np.array([0, d_ * (hi[1] - lo[1]) * .30, H_ / 2 - .02]) for d_ in (-1, 1)]       # from its middle: over its top edge
    flat = np.array([s * (hi[0] - lo[0]) * .5, 0, 0])

    def bearer(p, u_take, u_give, on_car_first):
        """how the panel goes with him: (its middle, its turn) in the job's axes at every time"""
        ya = np.asarray(p.yaw, float)
        f, _l = st.body_axes(p)
        turn = ya - look_car
        near = abs(M0[0] - spot[0])
        k = pf.ease(t, u_take[0], u_take[1]) * (1 - pf.ease(t, u_give[0], u_give[1])) if not on_car_first else None
        return ya, f, turn, near, k
    # ==== the one who takes it off
    start = np.array([g * (w_ - .75), .30]) if st.wall else np.array([g * 3.3, .35])
    put = store(y_old)
    p1 = [spot, back, *corner, put - [g * .58, 0]]
    T_off = U["off"]
    leave = way(T_off[1], p1[1:], 2.5, False)
    t_put = leave[-1][0] + .15
    inn_ = way(U["undo"][0] - .1, [start, *corner[::-1], spot], 3.0, True)
    path = [(st.T0 - 30, *start)] + [q for q in inn_ if q[0] > st.T0 - 29] + [(T_off[0], *spot)] + leave + [(t_put + .55, *p1[-1]), (t_put + 1.5, g * (w_ - .8), y_old - .75), (st.Tgo + 90, g * (w_ - .8), y_old - .75)]
    n0 = 1 + len([q for q in inn_ if q[0] > st.T0 - 29])
    face = facing(path, 0, n0 - 1, -g * math.pi / 2, look_car) + [(T_off[1] + .05, look_car)]
    face = [q for q in face]
    rest = facing(path, n0 + 1, n0 + len(leave), look_car, wall_way)
    face += [(q, face[-1][1] + math.remainder(v - face[-1][1], 2 * math.pi)) for q, v in rest if q > face[-1][0] + .02]
    face.append((t_put + 1.4, face[-1][1] + math.remainder(-g * math.pi / 2 - face[-1][1], 2 * math.pi)))
    face = _mono(face)
    p, rig = st.man(path, face, start=a - 5, until=t_put + 1.6 if not st.wall else None, held=[(U["undo"][0], t_put + .2)])
    f, l = st.body_axes(p)
    psi = np.asarray(p.yaw, float) - look_car
    k_off = pf.ease(t, T_off[0], T_off[1] + .1)
    dist_ = abs(M0[0] - spot[0]) * (1 - k_off) + .47 * k_off
    step = np.sin(2 * math.pi * 1.95 * t) * np.clip(np.linalg.norm(np.gradient(p.xy, t, axis=0), axis=1) / 1.5, 0, 1) * .013
    h = zc + (carry - zc) * pf.ease(t, T_off[0] + .15, T_off[1] + .45) + step
    down = pf.ease(t, t_put - .05, t_put + .45)
    h = h * (1 - down) + floor * down
    X0 = np.c_[p.xy + f[:, :2] * dist_[:, None], h]
    on_ = (t < T_off[0])[:, None]
    X0 = np.where(on_, M0, X0)
    psi = np.where(t < T_off[0], 0.0, psi) * 1.0
    i1 = int(np.clip(np.searchsorted(t, t_put + .47), 0, len(t) - 1))
    X0[i1:], psi[i1:] = X0[i1] + [g * .0, 0, 0], psi[i1]
    lean = .16 * down                                            # (it leans against the wall)
    R0 = pf.rz(psi) @ _ry(lean * -s) @ np.repeat(C0[None, :3, :3], len(t), 0)
    pull = np.sin(np.clip((t - T_off[0]) / (T_off[1] - T_off[0]), 0, 1) * math.pi) * .10        # (its lower edge comes last)
    R0 = R0 @ _ry(s * pull)
    X0 = parts.grounded(X0, R0, parts.corners(P - mid))
    rot = lambda Rm, v: np.einsum("kij,j->ki", Rm, np.asarray(v, float))
    hold = lambda X, Rm: [X + rot(Rm, q + flat * .6) for q in grip]
    edge = lambda seed: [V(M0 + [s * abs(flat[0]) * .8, d_ * (hi[1] - lo[1]) * .33, .02]) + bodywork._busy(t, seed + i, (.02, .18, .15)) for i, d_ in enumerate((-1, 1))]
    # (facing the car from its left, the left hand is the forward one)
    pair = lambda two: two if s > 0 else two[::-1]
    A, B = pair(edge(st.seed + 3)), pair(hold(X0, R0))
    segs = {q: [(U["undo"][0], T_off[0] - .28, A[i], [-s, 0, -.2], [0, 0, 1.0], .5), (T_off[0] - .05, t_put + .42, B[i], rot(R0, [-s * .5, 0, -1.0]), rot(R0, [-s, 0, -.35]), .85)] for i, q in enumerate("LR")}
    S = lambda *k: pf.track(t, list(k))
    deep = S((U["undo"][0] - .4, .02), (U["undo"][0] + .1, .34), (T_off[0], .30), (T_off[1] + .3, .05), (t_put - .15, .06), (t_put + .4, .40), (t_put + .85, .02))
    bend = S((U["undo"][0] - .4, .1), (U["undo"][0] + .1, .52), (T_off[0], .48), (T_off[1] + .3, .06), (t_put - .15, .08), (t_put + .4, .70), (t_put + .9, .05))
    knee = ((t > U["undo"][0] + .15) & (t < T_off[0] - .1)) * 1.0
    p.work(deep, bend, np.clip(deep / .06, 0, 1), [dict(s=q, **pc.follow(t, segs[q], .22)) for q in "LR"], knee=knee, wide=S((U["undo"][0], .2), (t_put, .1), (t_put + .3, .6), (t_put + .9, 0)) * (1 - knee), near=.2)
    p.look(pf.track(t, [(U["undo"][0] - .6, M0), (T_off[1], M0), (t_put - 1.0, [*put, .6]), (t_put + .5, [*put, .2]), (t_put + 1.6, M0)]), .7)
    st.done(p, rig)
    # ==== the one with the new one
    from_ = store(y_new)
    wait = from_ - [g * .56, 0]
    P_ = [wait, *corner[::-1], back, spot] if not mine else [wait, back, spot]
    come = way(U["new"][1], P_[:-1], 2.7 if mine else 3.0, True)
    late = max(0.0, (a - .3) - come[0][0])                        # (he can't go before the car stands)
    if late > 0:
        come = [(q[0] + late, *q[1:]) for q in come]
        for k_ in ("on", "do", "pat"):
            U[k_] = tuple(v + late for v in U[k_])
    pick = come[0][0] - .55
    end = U["pat"][1]
    path = [(st.T0 - 30, *wait)] + come + [(U["on"][1], *spot), (end, *spot)] + way(end + .15, [spot, *corner, np.array([g * (w_ - .8), y_new])], 2.8, False)
    n1 = len(come)
    face = [(st.T0 - 30, wall_way)] + facing(path, 1, n1, wall_way, look_car) + [(end, 0)]
    face[-1] = (end, face[-2][1])
    rest = facing(path, n1 + 2, len(path) - 1, look_car, -g * math.pi / 2)
    face += [(q, face[-1][1] + math.remainder(v - face[-1][1], 2 * math.pi)) for q, v in rest if q > face[-1][0] + .02]
    face = _mono(face)
    p, rig = st.man(path, face, start=a - 6, until=path[-1][0] + .1 if not st.wall else None, held=[(pick, end)])
    f, l = st.body_axes(p)
    k_on = pf.ease(t, U["on"][0] - .1, U["on"][1])
    up = pf.ease(t, pick, pick + .5)
    psi = np.asarray(p.yaw, float) - look_car
    dist_ = .47 * (1 - k_on) + abs(M0[0] - spot[0]) * k_on
    step = np.sin(2 * math.pi * 1.95 * t + 1) * np.clip(np.linalg.norm(np.gradient(p.xy, t, axis=0), axis=1) / 1.5, 0, 1) * .013
    h = floor * (1 - up) + (carry + step) * up
    h = h * (1 - k_on) + zc * k_on
    X1 = np.c_[p.xy + f[:, :2] * dist_[:, None], h]
    i0 = int(np.clip(np.searchsorted(t, pick), 0, len(t) - 1))
    X1[:i0], psi[:i0] = X1[i0], psi[i0]
    settle = pf.ease(t, U["on"][0], U["on"][1])[:, None]
    shake = np.sin(t * 16) * .008 * pf.ease(t, U["on"][0] + .15, U["on"][0] + .3) * (1 - pf.ease(t, U["on"][1] - .08, U["on"][1]))
    X1 = X1 * (1 - settle) + M0 * settle + shake[:, None] * [0, 1.0, .6]
    psi = np.arctan2(np.sin(psi), np.cos(psi)) * (1 - settle[:, 0]) if abs(math.remainder(float(psi[int(np.clip(np.searchsorted(t, U['on'][0]), 0, len(t) - 1))]), 2 * math.pi)) < 1 else psi
    R1 = pf.rz(psi) @ _ry(-s * .16 * (1 - up) - s * .09 * np.sin(np.pi * k_on)) @ np.repeat(C0[None, :3, :3], len(t), 0)
    X1 = parts.grounded(X1, R1, parts.corners(P - mid))
    A, B = pair(edge(st.seed + 9)), pair(hold(X1, R1))
    pats = pair([V(M0 + [s * abs(flat[0]), d_, H_ * .22]) + np.abs(np.sin((t - U["pat"][0]) * 2 * math.pi * 2.0))[:, None] * [s * .13, 0, 0] for d_ in (-.24, .24)])
    segs = {q: [(pick + .02, U["on"][1] + .1, B[i], rot(R1, [-s * .5, 0, -1.0]), rot(R1, [-s, 0, -.35]), .85), (U["do"][0] + .3, U["do"][1] - .1, A[i], [-s, 0, -.2], [0, 0, 1.0], .5), (U["pat"][0] + .12, U["pat"][1], pats[i], [-s, 0, 0], [0, 0, 1.0], .05)] for i, q in enumerate("LR")}
    deep = S((pick - .5, .04), (pick, .42), (pick + .55, .05), (U["on"][0] - .1, .08), (U["on"][1], .18), (U["do"][0] + .35, .33), (U["do"][1], .30), (U["pat"][1], .14), (end + .4, .02))
    bend = S((pick - .5, .1), (pick, .72), (pick + .55, .08), (U["on"][0] - .1, .12), (U["on"][1], .38), (U["do"][0] + .35, .50), (U["do"][1], .46), (U["pat"][1], .30), (end + .4, .05))
    knee = ((t > U["do"][0] + .3) & (t < U["do"][1] - .1)) * 1.0
    p.work(deep, bend, np.clip(deep / .06, 0, 1), [dict(s=q, **pc.follow(t, segs[q], .22)) for q in "LR"], knee=knee, wide=S((pick - .3, .5), (pick + .5, .1), (U["on"][1], .5), (end, .2)) * (1 - knee), near=.2)
    p.look(pf.track(t, [(pick - .5, [*from_, .3]), (pick + .5, [*from_, .8]), (come[-1][0] - .4, M0), (end, M0), (end + 1, [g * 3, y_new, 1.2])]), .7)
    st.done(p, rig)
    st.heard("clips", U["undo"][0] + .2, U["undo"][1] - .1, M0)
    st.heard("off", *T_off, M0)
    st.heard("laid", t_put + .3, t_put + .5, [*put, .1])
    st.heard("seat", U["on"][0] + .3, U["on"][1], M0)
    st.heard("clips", U["do"][0] + .3, U["do"][1] - .1, M0)
    if pc.DRY[0]:
        return end
    F = lambda x_: 1 + (x_ - st.t0) * st.fps
    m0 = np.eye(4)
    m0[:3, 3] = -mid
    L_ = float(hi[1] - lo[1])
    for name, X, Rm, a_, b_, new_ in (("old", X0, R0, T_off[0], 1e9, False), ("new", X1, R1, -1e9, U["on"][1], True)):
        E = bpy.data.objects.new(f"lmu_{name}_{st.key}_{key}", None)
        E.empty_display_size = .1
        st.coll.objects.link(E)
        pc.key_thing(E, st.fr, X, Rm @ np.linalg.inv(C0[:3, :3]) if False else Rm, st.J)
        for o in here:
            m = m0 @ crash.in_car(o, st.root)
            c = bodywork.fresh(o, f"lmu_{name}_{o.name}") if new_ else o.copy()
            if not new_:
                st.coll.objects.link(c)
                c.animation_data_clear()
            c.parent = E
            c.matrix_parent_inverse = Matrix.Identity(4)
            c.delta_location, c.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
            c.matrix_basis = Matrix(m.tolist())
            c.hide_render = c.hide_viewport = False
            crash.thick(c, 4)
            bodywork.unplugged(c)
            pc.shown(c, (F(a_), F(b_)), st.n)
    for o in here:
        n_ = bodywork.fresh(o, o.name + "_new")
        pc.shown(n_, (F(U["on"][1]), 1e9), st.n)
        pc.shown(o, (-1e9, F(T_off[0])), st.n)
    for me in behind(st, s, lo, hi):
        o = pc._obj(me.name, me, st.coll)
        o.parent = st.root
        o.matrix_parent_inverse, o.matrix_basis = Matrix.Identity(4), Matrix.Identity(4)
        pc.shown(o, (F(T_off[0]), F(U["on"][1])), st.n)
    print(f"repair: car {st.key} gets a new panel on its {side} side, {U['undo'][0] - st.T0:.0f}-{end - st.T0:.0f} s after it stopped", flush=True)
    return end


def _ry(a):
    """turns about the car's long axis (y)"""
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)


def _mono(face):
    out = [face[0]]
    for q, a in face[1:]:
        if q > out[-1][0] + .02:
            out.append((q, a))
    return out
