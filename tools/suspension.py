"""suspension.py: a corner that took a knock. Two men: one undoes the nut, the other takes the wheel off and lays it down; the bent link
comes out and a new one goes in, one with the spanner, the other holding; then the wheel goes back on.
skew: how such a wheel stands until then."""
import math, re
import bpy
import numpy as np
from mathutils import Matrix, Quaternion
import bodywork, crash
import performer as pf


def link_mesh(L, bent):
    """a toe link along x, its middle at the origin, its ends balls in forks"""
    import pitcrew as pc
    name = f"lmu_toelink_{'bent' if bent else 'new'}_{int(L * 1000)}"
    me = bpy.data.meshes.get(name)
    if me:
        return me
    k, s, g = pc._mat("lmu_link_dark", (.035, .036, .04), .32, .8), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), pc._mat("lmu_link_gold", (.52, .33, .06), .30, .9)
    x = np.linspace(-L / 2 + .05, L / 2 - .05, 9)
    u = x / (L / 2)
    y = np.zeros(9) if not bent else .058 * np.exp(-((u - .18) / .42) ** 2)
    z = np.zeros(9) if not bent else -.040 * np.exp(-((u - .10) / .38) ** 2)
    P = np.stack([x, y, z], 1)
    T = [(P[i], P[i + 1], .0115, .0115, k) for i in range(8)]
    for s_, q in ((-1, P[0]), (1, P[-1])):
        e = np.array([s_ * L / 2, 0, 0])
        T += [(q, q + (e - q) * .45, .0150, .0150, g), (q + (e - q) * .45, e, .0080, .0080, s), (e - [0, 0, .013], e + [0, 0, .013], .0165, .0165, s)]
    return pc._tubes(name, T, 12)


def ratchet_mesh():
    """its head at the origin, the handle along +x"""
    import pitcrew as pc
    s, k, b = pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), pc._mat("lmu_gun_black", (.02, .02, .022), .45), pc._mat("lmu_tool_red", (.38, .02, .015), .4)
    return pc._tubes("lmu_ratchet", [((0, 0, -.045), (0, 0, .012), .012, .012, s), ((0, 0, -.004), (0, 0, .018), .021, .021, s), ((.012, 0, .006), (.13, 0, .006), .0075, .0075, s), ((.13, 0, .006), (.25, 0, .006), .0135, .0145, k), ((.25, 0, .006), (.262, 0, .006), .0145, .012, b)], 12)


def skew(st, W, tag, until):
    """the wheel stands askew until it's been mended (s)"""
    import pitcrew as pc
    if pc.DRY[0]:
        return
    t_, hub, R, rim, L = W[tag]
    n, root = st.n, st.root
    x = st.t0 + np.arange(n) / st.fps
    k = 1 - pf.ease(x, until - .02, until)
    if k.max() <= 0:
        return
    sg = 1.0 if hub[0] > 0 else -1.0
    qd = Quaternion((0, 0, 1), sg * math.radians(4.2)) @ Quaternion((0, 1, 0), -sg * math.radians(3.4))
    qs = [Quaternion().slerp(qd, float(v)) for v in k]
    fr = np.arange(1, n + 1, dtype=np.float32)
    for o in L:
        if o.parent is not None and any(o.parent == p for p in L):
            continue
        up = np.array(o.matrix_parent_inverse) if o.parent == root or not o.parent else crash.in_car(o.parent, root) @ np.array(o.matrix_parent_inverse)
        B = up[:3, :3]
        s = np.linalg.norm(B, axis=0)
        qb = Matrix((B / s).tolist()).to_quaternion()
        at = crash.in_car(o, root)[:3, 3]
        dl = np.array([np.array(q.to_matrix()) @ (at - hub) - (at - hub) for q in qs]) @ np.linalg.inv(B).T + np.array(o.delta_location, float)
        for c in crash._curves(o):
            if c.data_path == "delta_location":
                dl[:, c.array_index] += np.array([c.evaluate(i + 1) for i in range(n)]) - o.delta_location[c.array_index]
        if o.rotation_mode != "QUATERNION":
            if any(c.data_path == "rotation_euler" for c in crash._curves(o)):
                continue                                         # (it's turned another way: left as it is)
            q0 = o.matrix_basis.to_quaternion()
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = q0
        dq = np.array([tuple(qb.inverted() @ q @ qb) for q in qs])
        pc.ANIMATE[0](o, "delta_location", dl.T.tolist(), fr)
        pc.ANIMATE[0](o, "delta_rotation_quaternion", dq.T.tolist(), fr)
    print(f"repair: car {st.key} has its {tag} wheel askew", flush=True)


def mend(st, W, tag, U0, U1, strip=False, link=True):
    """the job, from U0 to U1 (s). The car is up on its jacks all the time.
    strip: a rear wheel that's off while the bodywork is, a new one goes on; without `link` they look after the brake and the upright."""
    import pitcrew as pc
    t, g = st.t, st.g
    U1 = min(U1, U0 + 44)
    if U1 - U0 < 12:
        return False
    c = st.corner(tag, W, int(np.clip((U0 + .3 - st.t0) * st.fps, 0, st.n - 1)))
    at, H, s, w2, R = c["at"], c["H"], c["s"], c["w2"], c["R"]
    e = -1.0 if H[1] < 0 else 1.0
    a2 = U1 - 4.0                                                # it's done: the wheel goes back on
    a1 = U0 + 2.5 + .30 * (a2 - U0 - 2.5)                        # the old link's undone
    near = lambda x: int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))
    out, up_ = np.array([s, 0, 0]), np.array([0, 0, 1.0])
    nose = lambda q: pf.nrm(np.asarray(q, float) + 1e-7)
    V = lambda q: np.broadcast_to(np.asarray(q, float), (len(t), 3))
    yaw = lambda a, b: math.atan2(b[0] - a[0], -(b[1] - a[1]))
    xy = lambda q: (float(q[0]), float(q[1]))
    Po, Pi = at(-.225, -.09, H[2] - .105), at(-.27, -.50, H[2] - .075)       # where the link goes: low down beside the disc, from the upright to the gearbox (or the rack)
    Lk = float(np.linalg.norm(Po - Pi))
    O = at(1.22, 1.46, w2) if not strip else at(.35, 1.85, w2)  # the wheel lies there
    new_at, old_at, gun_at = at(.30, 1.12, .022), at(.02, 1.42, .022), at(-.42, 1.22, .058)
    side_ = s * g > 0                                            # the car's garage side: straight there; else round its end
    ye, y0 = st.ends[0 if e < 0 else 1], st.ends[0]
    x_ = min(4.4, (st.wall or 9.0) - .45)
    far = (g * x_, H[1] + e * .55) if side_ else (g * x_, ye - e * .75)       # where they come from
    around = [] if side_ else [(g * 1.7, ye + e * .55), (s * 1.75, ye + e * .55)]
    home = [] if side_ else [(s * 1.75, .1), (s * 1.6, y0 - .15), (s * .7, y0 - .95), (g * 1.3, y0 - .80), (g * 1.9, y0 + .5)]
    ends_ = (g * x_, -.75), (g * x_, -1.4)

    def walk(t1, last, back=False, v=2.9, who=0):
        """[(when, place)] from the garage to `last`, there at t1 (or away from it from t1 on)"""
        P = [far, *around, last] if not back else [ends_[who] if not side_ else far, *home[::-1], last]
        P = P[::-1] if back else P
        d = np.r_[0, np.cumsum([math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(P[:-1], P[1:])])]
        return [(t1 + (q if back else q - d[-1]) / v, *p) for q, p in zip(d, P)]
    # ---- the wheel
    X = [(U0 + .70, H, out), (U0 + .90, at(0, .28, H[2] - .015), out), (U0 + 1.14, at(.06, .60, .50), nose(out + up_ * .35)), (U0 + 1.50, at(.62, 1.14, .40), nose(out * .45 + up_)), (U0 + 1.86, O, up_),
         (a2 + .42, O, up_), (a2 + .78, at(.62, 1.12, .42), nose(out * .45 + up_)), (a2 + 1.16, at(-.05, .62, H[2] + .03), nose(out + up_ * .22)), (a2 + 1.42, at(0, .24, H[2] + .008), out), (a2 + 1.62, H, out)]
    Wx, Wa = pf.track(t, [(q[0], q[1]) for q in X]), nose(pf.track(t, [(q[0], q[2]) for q in X]))
    st.discs += [(*xy(O), U0 + 1.9, a2 + .4)]
    # ==== who takes the wheel: it off, down; holds the link and the upright; it on again
    pull, lay, kneel = at(-.02, 1.00), at(.46, 1.80), at(.95, .30) if H[1] >= 0 else at(.62, .74)      # (at the front the bodywork's round the wheel)
    round_ = not side_                                           # (round the front, before the tail's taken away)
    early = round_ and not strip                                 # (the nut's undone meanwhile)
    Un = U0 if not early else max(st.T0 + 3.35, U0 - 5.0)         # when the gun's on the nut
    hold1, hold2 = (s * (st.half + 1.35), H[1] + e * .55), (s * (st.half + 1.30), H[1] - e * .62)
    if strip:
        lay, kneel = at(.30, 1.12), at(.62, .74)
        hold1, hold2 = (s * (st.half + 1.05), H[1] - e * 1.65), (s * (st.half + 1.05), H[1] - e * 2.40)
    come1 = walk(U0 - .30, xy(pull)) if not round_ else bodywork.round_front(st, (g * x_, -1.05), hold1, st.T0 + .10, (Un - .55) if early else st.T0 + 3.7, 1.95) + [(U0 - .75, *hold1), (U0 - .30, *xy(pull))]
    path = ([(st.T0 - 30, *far)] if not round_ else []) + come1 + [(U0 + .92, *xy(pull)), (U0 + 1.55, *xy(lay)), (U0 + 1.95, *xy(lay)), (U0 + 2.75, *xy(at(.80, 1.02))), (U0 + 3.25, *xy(kneel)), (a2 - .75, *xy(kneel)), (a2 - .15, *xy(at(.62, 1.30))),
            (a2 + .30, *xy(lay)), (a2 + .55, *xy(lay)), (a2 + 1.15, *xy(pull)), (a2 + 2.70, *xy(pull))] + walk(a2 + 2.78, xy(pull), True)[1:]
    eyes = [(U0 - .4, H), (U0 + 1.0, H), (U0 + 1.5, O), (U0 + 2.0, O), (U0 + 3.0, H), (a1 - .1, Po), (a1 + .3, Pi), (a2 - .9, H), (a2 + .2, O), (a2 + .55, O), (a2 + 1.2, H), (a2 + 2.6, H)]
    where = lambda x: [np.interp(x, [q[0] for q in path], [q[i] for q in path]) for i in (1, 2)]
    face = [(st.T0 - 30, -g * math.pi / 2)] + [(q, yaw(where(q), b)) for q, b in eyes] + [(a2 + 3.2, g * math.pi / 2)]
    p, rig = st.man(path, _turn(face), start=U0 - 6, until=path[-1][0] + .02, held=[(U0 + 3.2, a2 - .8)])
    f, l = st.body_axes(p)
    l_ = nose(l - (l * Wa).sum(1, keepdims=True) * Wa)
    tyre = lambda sg: (Wx + l_ * sg * (R + .004), -l_ * sg, nose(f * .8 - up_ * .3), .40)
    shake = np.sin(t * 9.5)[:, None] * (np.sin(t * .9 + 1) > .55)[:, None] * out * .012
    segs = {"L": [], "R": []}
    left_up = 1.0 if ((np.array(xy(kneel)) - H[:2]) @ [0, 1]) * s * 1.0 > 0 else -1.0      # (kneeling behind it, which hand is the outer one)
    ahead = nose(at(1.0, 0, 0) - at(0, 0, 0))                    # along the car, to where he kneels
    hold_up = (V(at(.205, -.02, H[2] - .075)) + shake, -ahead, nose(-out * .75 - up_ * .35), .7)      # round the disc's edge, from his side
    mid_ = (Po + Pi) / 2
    grip_l = (V(at(.17, -.20, H[2] - .115)) + pc_busy(t, st.seed + 11, (.05, .02, .015)), up_, nose(-out - ahead * .3), .9)      # under the lower wishbone
    for h, sg in (("L", 1.0), ("R", -1.0)):
        segs[h] += [(U0 + .10, U0 + 1.90, *tyre(sg)), (a2 + .40, a2 + 1.98, *tyre(sg))]
        outer = sg * left_up > 0
        segs[h] += [(U0 + 3.35, a2 - .85, *(hold_up if outer else grip_l))]
    S = lambda *k: pf.track(t, list(k))
    down = S(*([(Un - .6, 0), (Un - .2, .13), (U0 - .8, .12)] if early else [(U0 - .3, 0)]), (U0 + .05, .20), (U0 + .75, .20), (U0 + 1.1, .10), (U0 + 1.6, .42), (U0 + 1.9, .45), (U0 + 2.4, .05), (U0 + 3.0, .30), (U0 + 3.4, .45), (a2 - .85, .45), (a2 - .3, .04), (a2 + .1, .15), (a2 + .42, .45), (a2 + .85, .20), (a2 + 1.3, .18), (a2 + 1.9, .16), (a2 + 2.5, .02))
    lean = S(*([(Un - .6, .1), (Un - .2, .34), (U0 - .8, .32)] if early else [(U0 - .3, .1)]), (U0 + .05, .50), (U0 + .8, .45), (U0 + 1.1, .55), (U0 + 1.7, 1.10), (U0 + 1.9, 1.15), (U0 + 2.4, .25), (U0 + 3.4, .62), (a2 - .85, .62), (a2 - .3, .15), (a2 + .42, 1.15), (a2 + .85, .60), (a2 + 1.4, .45), (a2 + 2.5, .10))
    knee = ((t > U0 + 3.15) & (t < a2 - .75)) * 1.0
    wide = S(*([(Un - .6, 0), (Un - .2, .45), (U0 - .8, .45)] if early else [(U0 - .3, 0)]), (U0 + .1, .5), (U0 + 1.9, .7), (U0 + 2.5, .1), (a2 - .2, .1), (a2 + .4, .7), (a2 + 1.9, .5), (a2 + 2.5, 0))
    p.work(down, lean, np.clip(down / .06, 0, 1), [dict(s=h, **pc.follow(t, segs[h], .22)) for h in "LR"], knee=knee, wide=wide * (1 - knee))
    p.look(pf.track(t, eyes), .85 * pf.ease(t, U0 - 1, U0) * (1 - pf.ease(t, a2 + 2.6, a2 + 3.2)))
    st.done(p, rig)
    st.wheel_copy(c, Wx, Wa, near(U0 + .70), "old", U0 + .70, a2 + (1.62 if not strip else .42))
    if strip:                                                    # (a fresh one goes back on)
        st.wheel_copy(c, Wx, Wa, near(a2 + 1.62), "new", a2 + .42, a2 + 1.62)
    for o in c["src"]:
        pc.shown(o, (1 + (U0 + .70 - st.t0) * st.fps, 1 + (a2 + 1.62 - st.t0) * st.fps), st.n, inside=False)
    st.heard("wheel", U0 + 1.84, U0 + 1.92, O)

    # ==== who has the gun and the spanner
    gun_, spot = at(-.52, 1.02), at(-.30, .66)
    come2 = walk(U0 - .42, xy(gun_), v=3.1) if not round_ else bodywork.round_front(st, (g * x_, -1.72), xy(gun_), st.T0 + .38, Un - .42, 1.95) + [(Un + .72, *xy(gun_)), (Un + 1.25, *hold2), (U0 - .45, *hold2)] if early else \
        bodywork.round_front(st, (g * x_, -1.72), hold2, st.T0 + .38, st.T0 + 3.9, 1.95) + [(U0 - 1.1, *hold2), (U0 - .42, *xy(gun_))]
    path = ([(st.T0 - 30, far[0], far[1] - e * .7)] if not round_ else []) + come2 + ([(U0 + .72, *xy(gun_))] if not early else []) + [(U0 + 1.5, *xy(at(-.55, 1.32))), (U0 + 1.9, *xy(at(-.40, 1.10))), (U0 + 2.35, *xy(spot)), (a2 - .35, *xy(spot)), (a2 + .25, *xy(at(-.72, .92))), (a2 + 2.60, *xy(at(-.72, .92))), (a2 + 3.10, *xy(at(-.62, 1.42))), (a2 + 3.45, *xy(at(-.62, 1.42)))] + walk(a2 + 3.50, xy(at(-.62, 1.42)), True, who=1)[1:]
    eyes = [(Un - .5, H), (U0 + .7, H), (U0 + 1.4, gun_at), (U0 + 1.9, gun_at), (U0 + 2.3, Po), (a1 + .5, Pi), (a1 + .9, old_at), (a1 + 1.45, new_at), (a1 + 2.0, Pi), (a1 + 5, Po), (a2 - .4, Po), (a2 + .1, gun_at), (a2 + .35, gun_at), (a2 + 1.3, H), (a2 + 2.5, H), (a2 + 3.05, old_at), (a2 + 3.35, old_at)]
    face = [(st.T0 - 30, -g * math.pi / 2)] + [(q, yaw(where2(path, q), b) if not U0 + 2.2 < q < a2 - .3 else yaw(xy(spot), H)) for q, b in eyes] + [(a2 + 4.0, g * math.pi / 2)]
    p, rig = st.man(path, _turn(face), start=U0 - 6, until=path[-1][0] + .02, held=[(U0 + 2.3, a2 - .4)])
    f, l = st.body_axes(p)
    # the gun: on the nut, on the ground, on the nut
    nut = lambda m: H + out * (w2 - .03 + .20 + m)
    by = np.c_[p.xy, np.full(len(t), .76)] + f * .24 - l * .27
    K = [(Un - .22, nut(.09), 0), (Un - .02, nut(0), 0), (Un + .64, nut(0), 0), (Un + .76, nut(.12), 0), (U0 + 1.70, gun_at, 1), (a2 + .22, gun_at, 1), (a2 + .90, at(-.42, .92, .56), 0), (a2 + 1.52, nut(.10), 0), (a2 + 1.70, nut(0), 0), (a2 + 2.42, nut(0), 0), (a2 + 2.55, nut(.12), 0)]
    G = pf.track(t, [(q[0], q[1]) for q in K])
    lies = pf.track(t, [(q[0], float(q[2])) for q in K])
    hip = np.maximum.reduce([1 - pf.ease(t, Un - .62, Un - .24), pf.ease(t, Un + .80, Un + 1.05) * (1 - pf.ease(t, U0 + 1.25, U0 + 1.66)), pf.ease(t, a2 + 2.60, a2 + 2.95)])[:, None]
    G = G * (1 - hip) + by * hip
    d = nose(-out * (1 - hip) * (1 - lies[:, None]) + (f * .75 + l * .15 - up_ * .55) * hip + np.array([-s * .3, -e, 0]) * lies[:, None])
    buzz = ((t > Un) & (t < Un + .64)) | ((t > a2 + 1.70) & (t < a2 + 2.42))
    G = G + buzz[:, None] * np.random.default_rng(st.seed % 2**32).normal(0, .0035, (len(t), 3))
    st.heard("gun", Un, Un + .64, H)
    st.heard("gun", a2 + 1.70, a2 + 2.42, H)
    y_ = pf.nrm(np.cross(st.at([.02, 0, 1.0]), d))
    z_ = np.cross(d, y_)
    cl, sl = np.cos(lies * math.pi / 2)[:, None], np.sin(lies * math.pi / 2)[:, None]
    y_, z_ = y_ * cl + z_ * sl, z_ * cl - y_ * sl
    Rg = np.stack([d, y_, z_], -1)
    rg = lambda v: np.einsum("kij,j->ki", Rg, np.array(v, float))
    # the links and the spanner
    rng = np.random.default_rng((st.seed + 3) % 2**32)
    dirL = nose(Po - Pi)
    ax = lambda q, d_: (V(q), nose(V(d_)))
    phases = [(U0 + 2.55, U0 + 2.55 + .55 * (a1 - U0 - 2.55), Po), (U0 + 2.55 + .60 * (a1 - U0 - 2.55), a1 - .05, Pi), (a1 + 2.35, a1 + 2.35 + .45 * (a2 - .5 - a1 - 2.35), Pi), (a1 + 2.35 + .50 * (a2 - .5 - a1 - 2.35), a2 - .55, Po)]
    J = np.zeros((len(t), 3))
    J[:] = Po
    on = np.zeros(len(t))
    for x0, x1, q in phases:
        k = pf.ease(t, x0 - .22, x0)[:, None]
        J = J * (1 - k) + np.asarray(q) * k
        on = np.maximum(on, pf.ease(t, x0 - .15, x0) * (1 - pf.ease(t, x1, x1 + .15)))
    turn = .5 * np.sin(2 * math.pi * 1.75 * t) * np.clip(1.6 * np.sin(t * .8 + st.seed) + 1.1, 0, 1)
    base = math.atan2((spot[1] - H[1]) + .10 * e, (spot[0] - H[0]))
    an = base + turn * .85
    hd = nose(np.stack([np.cos(an), np.sin(an), np.full(len(t), .10)], 1))        # the spanner's handle
    ready = np.c_[p.xy, np.full(len(t), .62)] + f * .30 - l * .24
    tool = J * on[:, None] + ready * (1 - on[:, None])
    hd = nose(hd * on[:, None] + (f * .3 + up_ * .2 - l * .9) * (1 - on[:, None]))
    palm_z = nose(up_ - hd * hd[:, 2:3])
    in_hand = lambda a_, b_: pf.ease(t, a_, a_ + .16) * (1 - pf.ease(t, b_, b_ + .22))
    carry = np.c_[p.xy, np.full(len(t), .52)] + f * .46 + l * .12
    def loose(a_, b_, q0, q1, d0, d1):
        """a link from one place to the other by his left hand"""
        m = (np.asarray(q0) + np.asarray(q1)) / 2 * [1, 1, 0] + [0, 0, .40]
        P = pf.track(t, [(a_, q0), ((a_ + b_) / 2, m + out * .18), (b_, q1)])
        D = nose(pf.track(t, [(a_, d0), ((a_ + b_) / 2, nose(np.asarray(d0) + np.asarray(d1) + [0, 0, .25])), (b_, d1)]))
        return P, D
    mid = (Po + Pi) / 2
    old_x, old_d = loose(a1, a1 + .95, mid, old_at, dirL, nose([.25 * s, e, 0]))
    k = pf.ease(t, a2 + 3.22, a2 + 3.62)[:, None]                # nothing's left lying there: he takes the old one with him
    old_x, old_d = old_x * (1 - k) + carry * k, nose(old_d * (1 - k) + (l * .9 + f * .35 + up_ * .1) * k)
    new_x, new_d = loose(a1 + 1.35, a1 + 2.10, new_at, mid, nose([-.15 * s, e, 0]), dirL)
    lay = lambda P, D: (P + up_ * .012, -up_, nose(np.cross(D, up_) * -s * e), .92)
    segs = {"R": [(st.T0 - 40, U0 + 1.72, G + rg([-.122, -.021, -.11]), rg([0, 1.0, 0]), rg([1.0, 0, -.25]), 1.0), (U0 + 2.30, a2 - .45, tool + hd * .19, -palm_z, nose(np.cross(palm_z, hd)), .95), (a2 + .18, 1e6, G + rg([-.122, -.021, -.11]), rg([0, 1.0, 0]), rg([1.0, 0, -.25]), 1.0)],
            "L": [(Un - .25, Un + .66, G + rg([.03, 0, .065]), rg([0, .25, -1.0]), rg([.45, -1.0, 0]), .62), (U0 + 2.45, a1 - .30 if link else a2 - .50, V(mid + dirL * .06) + pc_busy(t, st.seed + 5, (.03, .02, .02)), -up_, nose([-s * .4, -e, 0]), .85), (a1 - .02, a1 + .97, *lay(old_x, old_d)), (a1 + 1.33, a1 + 2.35, *lay(new_x, new_d)),
                  (a1 + 2.60, a2 - .50 if link else a1 + 2.6, V(mid - dirL * .04) + pc_busy(t, st.seed + 9, (.05, .03, .03)), -up_, nose([-s * .4, -e, 0]), .85), (a2 + 1.50, a2 + 2.44, G + rg([.03, 0, .065]), rg([0, .25, -1.0]), rg([.45, -1.0, 0]), .62), (a2 + 3.10, 1e6, *lay(old_x, old_d))]}
    down = S((Un - .6, .05), (Un - .1, .30), (Un + .66, .30), (Un + 1.0, .06), *([(Un + 1.4, .13), (U0 + .6, .10)] if early else []), (U0 + 1.35, .20), (U0 + 1.70, .46), (U0 + 1.95, .42), (U0 + 2.3, .45), (a2 - .45, .45), (a2 - .1, .30), (a2 + .22, .46), (a2 + .60, .16), (a2 + 1.55, .30), (a2 + 2.45, .30), (a2 + 2.8, .20), (a2 + 3.12, .46), (a2 + 3.30, .46), (a2 + 3.75, .02))
    lean = S((Un - .6, .2), (Un - .1, .75), (Un + .66, .75), (Un + 1.0, .35), *([(Un + 1.4, .30), (U0 + .8, .30)] if early else []), (U0 + 1.70, 1.0), (U0 + 2.3, .60), (a2 - .45, .60), (a2 - .1, .6), (a2 + .22, 1.0), (a2 + .65, .4), (a2 + 1.55, .75), (a2 + 2.45, .75), (a2 + 2.8, .60), (a2 + 3.12, 1.0), (a2 + 3.30, 1.0), (a2 + 3.8, .10))
    if not link:
        segs["L"] = [q_ for q_ in segs["L"] if q_[1] - q_[0] > .1 and not (a1 - .1 < q_[0] < a1 + 2.0) and q_[0] < a2 + 3]
    reachy = in_hand(a1 + .55, a1 + 1.75) * bool(link)          # (he twists round to what lies behind him)
    knee = np.maximum(((t > U0 + 2.1) & (t < a2 - .35)) * 1.0, ((t > a2 + 1.45) & (t < a2 + 2.5)) * 1.0)
    p.work(down, lean + .25 * reachy, np.clip(down / .06, 0, 1), [dict(s=h, **pc.follow(t, segs[h], .20)) for h in "LR"], knee=knee, wide=S((Un - .4, .1), (Un, .8), (Un + .7, .7), (Un + 1.2, .3), (U0 + 1.25, .1), (a2 - .3, 0), (a2 + 1.4, .3), (a2 + 2.9, 0)) * (1 - knee))
    p.look(pf.track(t, eyes), .85 * pf.ease(t, U0 - 1, U0) * (1 - pf.ease(t, a2 + 2.7, a2 + 3.3)))
    st.done(p, rig)
    if pc.DRY[0]:
        return True
    if link:
        skew(st, W, tag, U0 + .9)
    F = lambda x: 1 + (x - st.t0) * st.fps
    o = pc._obj("lmu_wheel_gun", pc.gun_mesh(), st.coll)
    pc.key_thing(o, st.fr, G, Rg, st.J)
    end = "F" if e < 0 else "R"
    if getattr(st, "boom_y", None):
        k_ = np.hanning(17)[1:-1]
        rx = np.convolve(np.pad(np.clip(G[:, 0] * 1.05, -2.0 if g > 0 else -3.0, 3.0 if g > 0 else 2.0), 7, "edge"), k_ / k_.sum(), "valid")
        ro = bpy.data.objects.new("lmu_roller", None)
        st.coll.objects.link(ro)
        ro.empty_display_size = .05
        pc.key_thing(ro, st.fr, np.stack([rx, np.full(len(t), st.boom_y[end]), np.full(len(t), pc.BOOM - .03)], 1), np.repeat(pc.I3[None], len(t), 0), st.J)
        st.hang(o, (-.12, 0, -.24), ro, .42, .0125, "lmu_gun_hose", (.72, .60, .02))
    o = pc._obj("lmu_ratchet", ratchet_mesh(), st.coll)
    pc.key_thing(o, st.fr, tool, np.stack([hd, np.cross(palm_z, hd), palm_z], -1), st.J)
    pc.shown(o, (F(U0 + 2.25), F(a2 - .25)), st.n)

    def bar(P, D):
        y = nose(np.cross(st.at([0, 0, 1.0]), D))
        return P, np.stack([D, y, np.cross(D, y)], -1)
    if strip:
        pc.tyre_look.changed(c["src"], F(a2 + 1.62), F(st.Tgo + 1.0), 6.0 * st.fps)
    if not link:
        for x0, x1, _q in phases:
            st.heard("ratchet", x0, x1, H)
        print(f"repair: car {st.key} has its {tag} wheel off, {U0 - st.T0:.0f}-{U1 - st.T0:.0f} s after it stopped", flush=True)
        return True
    for me, a_, b_, P, D in ((link_mesh(Lk, True), -1e9, 1e9, old_x, old_d), (link_mesh(Lk, False), a1 + 1.30, 1e9, new_x, new_d)):
        o = pc._obj("lmu_link", me, st.coll)
        bent = me.name.startswith("lmu_toelink_bent")
        pc.key_thing(o, st.fr, *bar(P, D), st.J)
        # (on the car it belongs to the car: a copy that goes along with it)
        Ci = np.linalg.inv(st.stands_at(U0 + 3) if hasattr(st, "stands_at") else np.eye(4))
        q = o.copy()
        q.animation_data_clear()
        st.coll.objects.link(q)
        m = np.eye(4)
        x, r = bar(st.at(mid), nose(st.at(dirL)))
        m[:3, :3], m[:3, 3] = r[0], x[0]
        q.parent = st.root
        q.matrix_parent_inverse = Matrix.Identity(4)
        q.rotation_mode = "QUATERNION"
        q.matrix_basis = Matrix((Ci @ m).tolist())
        if bent:
            pc.shown(q, (-1e9, F(a1)), st.n)
            pc.shown(o, (F(a1), 1e9), st.n)
        else:
            pc.shown(q, (F(a1 + 2.10), 1e9), st.n)
            pc.shown(o, (-1e9, F(a1 + 2.10)), st.n)
    st.heard("ratchet", phases[0][0], phases[0][1], H)
    for x0, x1, _q in phases[1:]:
        st.heard("ratchet", x0, x1, H)
    print(f"repair: car {st.key} gets a new link at its {tag} corner, {U0 - st.T0:.0f}-{U1 - st.T0:.0f} s after it stopped", flush=True)
    return True


def where2(path, x):
    return [np.interp(x, [q[0] for q in path], [q[i] for q in path]) for i in (1, 2)]


def pc_busy(t, seed, size):
    import bodywork
    return bodywork._busy(t, seed, size)


def _turn(face):
    """the same way round all the time: no spinning through the back"""
    out = [face[0]]
    for q, a in face[1:]:
        p = out[-1][1]
        out.append((q, p + math.remainder(a - p, 2 * math.pi)))
    return [k for i, k in enumerate(out) if i == 0 or k[0] > out[i - 1][0]]
