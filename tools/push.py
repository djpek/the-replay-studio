"""push.py: with a broken tail the car goes into its garage, as they do it: up on its jacks, four dollies under the wheels, tail first through
the door with six men at it, the new parts go on in there, and out again for the tyres."""
import copy, math, os
import bpy
import numpy as np
from mathutils import Matrix
import performer as pf

LIFT = 50.0                                                      # shorter than that there's no time for it


def _rz(a):
    c, s, o, e = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, e], -1)], -2)


def dolly_mesh():
    import pitcrew as pc
    me = bpy.data.meshes.get("lmu_dolly")
    if me:
        return me
    r, s, k = pc._mat("lmu_dolly_red", (.42, .03, .02), .4), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), pc._mat("lmu_gun_black", (.02, .02, .022), .45)
    P = []
    for y in (-.24, .24):                                        # the two cradle bars, along the axle, and the frame
        P += [((-.27, y, .062), (.27, y, .062), .026, .026, s)]
    for x in (-.27, .27):
        P += [((x, -.30, .048), (x, .30, .048), .020, .020, r)]
    for x in (-.27, .27):
        for y in (-.31, .31):
            P += [((x - .014, y, .030), (x + .014, y, .030), .030, .030, k), ((x, y, .050), (x, y, .085), .012, .012, s)]
    P += [((.27, 0, .048), (.40, 0, .075), .013, .013, r), ((.40, -.07, .075), (.40, .07, .075), .013, .013, k)]
    return pc._tubes("lmu_dolly", P, 12)


def plan(st, hall, kinds, proto):
    """moves the car (st.PQ, its keys) and builds who and what moves it. Returns (the garage's own stop for bodywork.change, from, until) or None"""
    import pitcrew as pc
    up0, up1 = st.ups[-1]
    if "tail" not in kinds or not hall or not hall.get("spots") or up1 - up0 < LIFT or os.environ.get("LMU_PUSH", "1") == "0":
        return None
    t, g, root = st.t, st.g, st.root
    I = np.linalg.inv(st.J) @ np.asarray(hall["M"], float)       # the garage in the box's axes
    B = np.linalg.inv(I)                                         # (and the box in the garage's)
    bx, by = float(B[0, 3]), float(B[1, 3])
    deep = float(hall.get("deep", 9.0))
    y0_, y1_ = st.ends
    yf, yr = st.hubs["F"][1], st.hubs["R"][1]
    L = (y1_ - (yr - .35 * (yr - yf))) if proto else (y1_ - yr + .2)          # how long what comes off is
    wall = deep - 1.75                                           # (there's a trolley, cases and tyres at the back)
    back = min(wall - .80 - L, .85 + (y1_ - y0_))                # how far in its tail gets
    cy = back - y1_
    if cy < y1_ * -1 + 1.6 or by > -3.6 or abs(bx) > 2.6:        # it doesn't get in there, or the box isn't in front of the door
        return None
    dur = 9.4
    p0, q1 = up0 + 2.3, st.tyres_at - 3.3
    p1, q0 = p0 + dur, q1 - dur
    if q0 - p1 < 11.5:
        return None
    # ---- the ones who don't sit wait beside the door, not in its way
    sits = [q for q in st.spots if q[3]][1:]                     # (not on the chair by the door: the bonnet's put down there)
    ang = math.atan2(I[1, 0], I[0, 0])
    more = []
    for j in range(24):
        px, py = (1 if j % 2 else -1) * (3.0 + .56 * (j // 2)), -.55 - .42 * (j // 2 % 2)
        q = I @ np.array([px, py, 0, 1.0])
        more.append((q[0], q[1], ang + (0.0 if j % 3 else .5), False))
    st.spots = sits + more
    # ---- the way: turns on the spot first, then straight in
    u = np.linspace(0, 1, 400)
    e = lambda a, b: pf.ease(u, a, b)
    v = e(0, .12) * (.30 + .70 * e(.30, .46)) * (1 - e(.80, 1.0)) + 1e-4
    S = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]
    S = S / S[-1] * (cy - by)
    a1 = math.atan2(I[1, 0], I[0, 0])

    def way(x):
        """at time x: its middle (box axes), how far it's turned, 0..1 how far in"""
        w = np.where(x < (p1 + q0) / 2, np.clip((x - p0) / dur, 0, 1), np.clip((q1 - x) / dur, 0, 1))
        s = np.interp(w, u, S)
        k = np.clip(s / 1.45, 0, 1)
        k = k * k * (3 - 2 * k)
        gx, gy = bx * (1 - np.clip(s / 2.6, 0, 1) ** 2 * (3 - 2 * np.clip(s / 2.6, 0, 1))), by + s
        return (I[:2, :2] @ np.stack([gx, gy]) + I[:2, 3:4]).T, a1 * k, s / S[-1]
    dz = float(I[2, 3])
    Pq, Qq = st.PQ
    x = st.t0 + np.arange(st.n) / st.fps
    on = (x > p0 - .1) & (x < q1 + .1)
    c, a, w = way(x)
    Ji = np.linalg.inv(st.J)
    P_ = Pq @ Ji[:3, :3].T + Ji[:3, 3]
    N = np.einsum("kij,kj->ki", _rz(a), P_) + np.c_[c, dz * w]
    N = N @ st.J[:3, :3].T + st.J[:3, 3]
    h = np.stack([np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)], 1)              # (both turn about the same upright axis)
    Qn = np.stack([h[:, 0] * Qq[:, 0] - h[:, 3] * Qq[:, 3], h[:, 0] * Qq[:, 1] - h[:, 3] * Qq[:, 2],
                   h[:, 0] * Qq[:, 2] + h[:, 3] * Qq[:, 1], h[:, 0] * Qq[:, 3] + h[:, 3] * Qq[:, 0]], 1)
    Pq[on], Qq[on] = N[on], Qn[on]
    fr = np.arange(1, st.n + 1, dtype=np.float32)
    root.rotation_mode = "QUATERNION"
    pc.ANIMATE[0](root, "location", Pq.T.tolist(), fr)
    pc.ANIMATE[0](root, "rotation_quaternion", Qq.T.tolist(), fr)
    c, a, w = way(t)
    R = _rz(a)
    here = lambda q: np.einsum("kij,kj->ki", R, np.broadcast_to(np.asarray(q, float), (len(t), 3))) + np.c_[c, dz * w]      # a place on the car, in box axes
    # ---- the dollies
    d0, d1 = up0 + .55, q1 + .15
    side = {}
    for tag, W in st.W.items():
        m = 1.0 if W[1][0] > 0 else -1.0
        out = 1 - pf.ease(t, d0 + .35, d0 + 1.05) * (1 - pf.ease(t, d1 + .25, d1 + .95))
        side[(("F" if W[1][1] < 0 else "R"), m)] = np.stack([W[1][0] + m * (.05 + .85 * out), np.full(len(t), W[1][1]), 0 * t], 1)

    def crew():
        k_ = st.k
        st.k = len(st.spots) - 6
        # ---- the ones who do it. Places on the car: who walks along with it stands there
        sk = st.skin

        def skin(xx, front, z):
            q = sk[(np.abs(sk[:, 0] - xx) < .13) & (np.abs(sk[:, 2] - z) < .10) & ((sk[:, 1] < 0) == front)]
            return float(q[:, 1].min() if front else q[:, 1].max()) if len(q) else (y0_ if front else y1_)
        gar = lambda px, py: tuple(float(k) for k in (I @ np.array([px, py, 0, 1.0]))[:2])          # a place in the garage's axes
        trk = lambda q, f0, f1: [(float(k), *map(float, here((*q, 0))[int(np.clip(np.searchsorted(t, k), 0, len(t) - 1)), :2])) for k in np.arange(f0, f1 + .01, .2)]
        turn = lambda q, f0, f1: [(float(k), q + float(a[int(np.clip(np.searchsorted(t, k), 0, len(t) - 1))])) for k in np.arange(f0, f1 + .01, .2)]
        half = st.half
        wide = 1.0 if float(hall.get("right", 2.4)) >= float(hall.get("left", 2.4)) else -1.0      # (the side with the chairs)
        sw = float(np.sign((I[:3, :3] @ [1.0, 0, 0])[1]) or 1.0)

        def man(path, face, spans, down, lean, wide=.0, knee=0.0, eyes=None, dolly=None, stays=False):
            p, rig = st.man(path, face, start=up0 - 7.0, until=None if stays else path[-1][0])
            if dolly is not None:                                    # he has it in his hand on the way there, and takes it along afterwards
                q, m = dolly
                h_ = "R" if m > 0 else "L"
                f, l = st.body_axes(p)
                i_ = int(np.clip(np.searchsorted(t, path[-1][0]), 0, len(t) - 1))
                up_ = .80 - .52 * pf.ease(t, path[-1][0] - .2, path[-1][0] + .5) * (0 if not stays else 1)
                hand_ = np.c_[p.xy, up_] + l * (.31 if h_ == "L" else -.31) + f * .06
                k = np.maximum(1 - pf.ease(t, d0 - .30, d0 + .05), pf.ease(t, d1 + .95, d1 + 1.30))[:, None]
                X = here(q) * (1 - k) + (hand_ - [0, 0, .40]) * k
                A, B_ = R[:, :, 0] * m, R[:, :, 1] * m               # its handle's direction, and across
                A = pf.nrm(A * (1 - k) + np.array([0, 0, 1.0]) * k + 1e-6)
                B_ = pf.nrm(B_ * (1 - k) + f * k + 1e-6)
                B_ = pf.nrm(B_ - (B_ * A).sum(1, keepdims=True) * A)
                o = pc._obj("lmu_dolly", dolly_mesh(), st.coll)
                pc.key_thing(o, st.fr, X, np.stack([A, B_, np.cross(A, B_)], -1), st.J)
                inn_ = l * (-1 if h_ == "L" else 1)
                spans = spans + [(h_, st.t0 - 50, d0 - .28, hand_, inn_, np.array([0, 0, -1.0]), .85), (h_, d1 + 1.12, path[-1][0] + (.2 if stays else 3.0), hand_, inn_, np.array([0, 0, -1.0]), .85)]
            H = [dict(s=h_, **pc.follow(t, [q[1:] for q in spans if q[0] == h_], .25)) for h_ in "LR"]
            k = np.maximum(H[0]["w"], H[1]["w"])
            p.work(down, lean, np.clip(np.maximum(k, down / .06), 0, 1), H, knee=knee, wide=wide)
            p.look(eyes if eyes is not None else here((0, 0, .8)), .4 * k)
            st.done(p, rig)
        V = lambda q: here(q)
        dirn = lambda q: np.einsum("kij,j->ki", R, np.array(q, float))
        Z = lambda *q: pf.track(t, [(a_, b_) for a_, b_ in q])
        # two push at the nose, going in
        for m in (1.0, -1.0):
            xx = m * .46
            fy = skin(xx, True, .55)
            foot = (xx, fy - .66)
            rest = (m * 1.9, y0_ - .55)
            path = [(st.T0 - 30, *rest), (up0 + .9, *rest), (p0 - .35, *foot)] + trk(foot, p0 - .1, p1 + .1) + [(p1 + 1.5, *gar(-m * 3.3 if I[0, 0] < -9 else m * 3.3, -1.7)), (p1 + 2.6, *gar(m * 3.6, -1.5))]
            hands = [(h_, p0 - .25, p1 - .1, V((xx + d * .17, fy - .015, .62)), dirn((0, 1.0, 0)), dirn((0, .15, 1.0)), .15) for h_, d in (("L", 1.0), ("R", -1.0))]
            dn = Z((p0 - .8, 0), (p0 - .2, .12), (p0 + 2.6, .15), (p1 - 1.4, .08), (p1 + .2, 0.0))
            man(path, [(st.T0 - 30, math.pi)] + turn(math.pi, p0 - .5, p1 + .1) + [(p1 + 1.0, math.pi + a1)], hands, dn, .15 + 4.6 * dn, .25 * (dn > .05))
        # four at the wheels: the dollies, a hand on it on the way; the ones at the back push it out again
        for (end, m), dol in side.items():
            wy = float(dol[0, 1])
            foot = (m * (half + .46), wy + (.10 if end == "F" else -.10))
            far = (m * (half + 1.1), wy)
            beyond = m * g < 0                                       # on the other side of the car: round its nose or its tail
            rim = (y0_ - .85) if end == "F" else (y1_ + .85)
            yaw = -m * math.pi / 2                                   # facing the car
            go = math.pi if True else 0
            walk = lambda k0, k1, ya: [(z_, ya + (yaw - ya) * 0) for z_ in ()]
            path = [(st.T0 - 30, *far), (up0 - .4, *far)] if not beyond else [(st.T0 - 30, g * 1.9, rim), (up0 - 2.6, g * 1.9, rim), (up0 - 1.4, -g * 1.25, rim), (up0 - .5, *far)]
            path += [(d0 + .15, *foot), (d0 + 1.15, *foot)] + trk(foot, p0 - .1, p1)
            face = [(st.T0 - 30, yaw), (d0 + 1.2, yaw)]
            f_in = yaw + m * 1.05                                    # (half turned to where it goes: its tail)
            f_in = math.pi - m * .55
            f_in = f_in if abs(f_in - yaw) < math.pi else f_in - 2 * math.pi
            face += turn(f_in, p0 + .3, p1)
            top = sk[(np.abs(sk[:, 1] - wy) < .12) & (sk[:, 0] * m > half - .22)]
            hx, hz = (float(np.percentile(np.abs(top[:, 0]), 60)), float(np.percentile(top[:, 2], 90))) if len(top) > 4 else (half - .1, .8)
            near = "R" if m > 0 else "L"                             # (facing its tail the car is on this hand's side)
            knob = here(dol + np.array([m * .40, 0, .09]))
            grab = [(h_, d0, d0 + 1.12, knob + dirn((0, d * .06, 0)), dirn((-m, 0, -.2)), dirn((0, 0, -1.0)), .7) for h_, d in (("L", .9), ("R", -.9))]
            carry = [(near, p0 + .1, p1 - .2, V((m * hx, wy, hz + .015)), np.tile([0, 0, -1.0], (len(t), 1)), dirn((-m * .5, .8, 0)), .15)]
            dn = [(d0 - .5, 0), (d0, .46), (d0 + 1.05, .44), (d0 + 1.6, 0)]
            if end == "F":
                aside = gar((1 if (B @ np.array([*foot, 0, 1]))[0] > -99 else 1) * m * 2.2, -1.0)
                px, py = m * (3.0 + .56 * 3), -.97                       # outside: the others need the way to its nose
                path += [(p1 + 1.0, *gar(m * 1.62, -.35)), (p1 + 2.3, *gar(px, py)), (q0 - 2.9, *gar(px, py)), (q0 - 1.5, *gar(m * 1.62, -.30))]
                path += trk(foot, q0 - .1, q1)
                face += [(p1 + 2.2, a1 + math.pi - m * .4), (q0 - 2.9, a1 + math.pi - m * .4), (q0 - 1.0, a1 + m * .55)]
                back_f = m * .55
                face += turn(back_f, q0 + .2, q1)
                carry.append(("L" if m > 0 else "R", q0 + .1, q1 - .2, V((m * hx, wy, hz + .015)), np.tile([0, 0, -1.0], (len(t), 1)), dirn((-m * .5, -.8, 0)), .15))
                foot2 = foot
            else:                                                    # they stay in the garage, then push at its tail
                fy = skin(m * .46, False, .70)
                tail = (m * .50, fy + .62)
                own = gar(2.62 * m, back - .10) if m * wide > 0 else gar(2.02 * m, back + .52)      # behind the last chair; behind the cabinets
                path += [(p1 + 1.5, *own), (q0 - 2.2, *own), (q0 - 1.0, *gar(m * 1.6, back + .5)), (q0 - .3, *trk(tail, q0, q0)[0][1:])] + trk(tail, q0, q1 + .05)
                face += [(p1 + 1.0, a1 + yaw), (q0 - 1.4, a1 + yaw), (q0 - .4, a1)] + turn(0.0, q0, q1)
                for h_, d in (("L", -1.0), ("R", 1.0)):
                    carry.append((h_, q0 - .15, q1 - .1, V((m * .50 - d * .17, fy + .015, .74)), dirn((0, -1.0, 0)), dirn((0, -.15, 1.0)), .15))
                dn += [(q0 - .7, 0), (q0 - .1, .11), (q1 - 2.6, .13), (q1 - .1, .05)]
                foot2 = foot
            out_ = [(h_, d1 + .1, d1 + .95, knob + dirn((0, d * .06, 0)), dirn((-m, 0, -.2)), dirn((0, 0, -1.0)), .7) for h_, d in (("L", .9), ("R", -.9))]
            path += [(d1 + .05, *foot2), (d1 + .98, *foot2)]
            if beyond:                                               # behind the car, out of everybody's way, until it's gone
                path += [(d1 + (2.45 if end == "F" else 1.6), m * (half + .95), y1_ + (1.0 if end == "R" else .5)), (d1 + (3.0 if end == "F" else 2.0), m * (half + (.35 if end == "R" else 1.0)), y1_ + 1.5)]
            else:                                                    # between the wheels that lie there, and in
                path += [(d1 + 1.6, m * (half + 1.0), wy * .35), (d1 + 2.4, m * (half + 2.6), wy * .12)]
            face += [(d1 + .05, yaw), (d1 + 1.0, yaw), (d1 + 1.7, yaw)]
            dn += [(d1 - .25, 0), (d1 + .15, .46), (d1 + .95, .44), (d1 + 1.4, 0)]
            dn = Z(*dn)
            path = [q for i, q in enumerate(path) if i == 0 or q[0] > path[i - 1][0]]
            man(path, face, grab + carry + out_, dn, .12 + 1.3 * dn + (1.8 * np.minimum(dn, .16)), .3 * (dn > .05), (dn > .3) * 1.0, None, (dol, m), beyond)
        st.k = k_

    # ---- what's done in there has axes of its own
    JG = st.J @ np.block([[_rz(np.array([a1]))[0], np.array([*way(np.array([p1 + .01]))[0][0], dz])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    s2 = copy.copy(st)
    s2.J, s2.T0, s2.spots, s2.gate, s2.den, s2.ups = JG, p1 - 1.7, [], None, None, [(up0, up1)]
    room = (float(hall.get("left", 2.4)), float(hall.get("right", 2.4)))
    s2.g = 1.0 if room[1] >= room[0] else -1.0
    s2.inside = dict(wall=wall - cy, door=-cy, mid=0.0, side=(room[1], room[0]))
    # a place outside for each of those who do the front: beside the door, on his side
    J2 = np.linalg.inv(np.block([[_rz(np.array([a1]))[0], np.array([*way(np.array([p1 + .01]))[0][0], dz])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
    free = [tuple((J2 @ np.array([q[0], q[1], 0, 1.0]))[:2]) for q in more[8:len(more) - 6]]
    taken = {}

    def park(s):
        L_ = [q for q in free if q[0] * s > 0]
        k = taken[s] = taken.get(s, -1) + 1
        return tuple(float(v) for v in L_[k % len(L_)])
    s2.park, s2.parked, s2.chain, s2.wing_next = park, taken, {}, 0 if "wing" not in kinds else 1 if st.wing_gone else 2
    st.trip = dict(p0=p0, p1=p1, q0=q0, q1=q1)
    print(f"garage: car {st.key} is pushed in {p0 - st.T0:.0f}-{p1 - st.T0:.0f} s after it stopped, its tail {back:.1f} m deep, and out again at {q0 - st.T0:.0f}-{q1 - st.T0:.0f} s", flush=True)
    return s2, p1, q0 - 1.3, crew
