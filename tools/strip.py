"""strip.py: a prototype's rear taken apart for a repair, the way Alpine did it at COTA 2025 (WEC Full Access): the panel at the very back
with the wing comes off, then the engine cover with the fin (bodywork.py), then both rear wheels and the floor with the diffuser, until
only the gearbox, the brakes and the suspension stand there; it all goes back on before the new tail. LMU_STRIP=0 leaves it out."""
import math
import bpy
import numpy as np
from mathutils import Matrix

import bodywork, crash, parts, suspension
import performer as pf


def rear(st, W, T, bent=None):
    """T: when what happens to the tail (bodywork.change). Both wheels, and the floor. bent: the corner that gets a new link meanwhile"""
    if "pods" not in T or "work" not in T:
        return False
    tags = sorted((q for q in W if W[q][1][1] >= 0), key=lambda q: W[q][1][0] * st.g)          # the far one first
    for i, tag in enumerate(tags):
        suspension.mend(st, W, tag, T["lay"][0] + (.95 if i else 1.30), T["bring"][1] - (.25 if i else .05), strip=True, link=tag == bent)
    under(st, T)
    return True


def under(st, T):
    """one man behind the car: gets the floor with the diffuser off, looks after what's over it, and puts the new one on"""
    import pitcrew as pc
    got = (st.cuts.get("floor") or {}).get("got") or []
    if sum(len(p.data.polygons) for _o, p in got) < 40:
        print(f"repair: car {st.key} has no floor that comes off", flush=True)
        return
    t, g, root = st.t, st.g, st.root
    here = [p for _o, p in got]
    P = np.concatenate([bodywork.solid(o, crash.in_car(o, root)) for o in here])
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    mid = (lo + hi) / 2 * [0, 1, 1]
    hw, hl = float(max(-lo[0], hi[0])), float(hi[1] - lo[1]) / 2
    low = parts.corners(P)
    fr = lambda x: int(np.clip((x - st.t0) * st.fps, 0, st.n - 1))
    F = lambda x: 1 + (x - st.t0) * st.fps
    a, b = T["work"][0] + .35, T["bring"][0] - .75               # from when he's there until the new one's on and he's gone
    C0, C1 = st.stands_at(a), st.stands_at(b)
    c0, c1 = C0[:3, :3] @ mid + C0[:3, 3], C1[:3, :3] @ mid + C1[:3, 3]
    arm = hl + .36                                               # how far behind its middle he stands
    ye = st.ends[1]
    wall = getattr(st, "wall", None) if not getattr(st, "inside", None) else None
    # ---- where the old one ends up, and where the new one waits: on top of the pit wall, or on the ground
    old_at, old_yaw = np.array([-g * 2.35, ye + 3.55]), -g * math.pi / 2
    new_at, new_yaw = (np.array([g * (wall + .30), ye + .25]), g * math.pi / 2) if wall else (np.array([g * (st.half + 1.75), ye + .55]), g * math.pi / 2)
    new_z = (st.wall_h + .015 - (float(P[:, 2].min()) - mid[2])) if wall else 0.0
    # ---- when
    u = dict(free=a + 2.6)                                       # the bolts are out
    u["back"], u["turn"], u["down"] = u["free"] + .95, u["free"] + 2.7, u["free"] + 3.45
    u["again"] = u["down"] + 2.0                                 # behind the car again, for what's to be done there
    u["shut"] = b                                                # the new one's fixed
    u["on"] = b - 1.9
    u["there"] = u["on"] - 1.15
    u["pick"] = u["there"] - 2.7
    u["go"] = u["pick"] - 2.0
    if u["go"] - u["again"] < 1.0:
        print(f"repair: car {st.key}: no time to change the floor", flush=True)
        return
    # ---- his way: the piece hangs in front of him, so his way is the piece's
    f_of = lambda y: np.array([math.sin(y), -math.cos(y)])
    behind = lambda c, y, d=arm: tuple(np.asarray(c[:2], float) - f_of(y) * d)
    x_ = (wall or 4.2) - .45
    home = (g * x_, ye - .15)
    path = [(st.T0 - 30, *home), (a - 1.9, *home), (a - .9, g * 1.15, ye + .75), (a, *behind(c0, 0.0)), (u["free"], *behind(c0, 0.0)),
            (u["back"], *behind(c0 + [0, .62, 0], 0.0)), ((u["back"] + u["turn"]) / 2, *behind(np.array([-g * .85, ye + 1.55]), old_yaw * .45)), (u["turn"], *behind(old_at, old_yaw)), (u["down"], *behind(old_at, old_yaw)),
            (u["again"] - .25, *behind(c0, 0.0, arm - .25)), (u["go"], *behind(c0, 0.0, arm - .25)), (u["go"] + .9, g * .75, ye + .80), (u["pick"] - .15, *behind(new_at, new_yaw)), (u["pick"] + .35, *behind(new_at, new_yaw)),
            ((u["pick"] + u["there"]) / 2 + .1, *behind(np.array([g * 1.05, ye + .95]), new_yaw * .55)), (u["there"], *behind(c1 + [0, .62, 0], 0.0)), (u["on"], *behind(c1, 0.0)), (u["shut"], *behind(c1, 0.0)),
            (b + .55, g * .95, ye + .80), (b + 1.5, *home), (b + 90, *home)]
    face = [(st.T0 - 30, -g * math.pi / 2), (a - 1.9, -g * math.pi / 2), (a - .5, 0.0), (u["back"], 0.0), (u["turn"], old_yaw), (u["down"] + .25, old_yaw), (u["again"] - .4, 0.0), (u["go"], 0.0), (u["pick"] - .5, new_yaw),
            (u["pick"] + .40, new_yaw), (u["there"] - .15, 0.0), (b, 0.0), (b + 1.3, -g * math.pi / 2), (b + 90, -g * math.pi / 2)]
    p, rig = st.man(path, face, held=[(u["free"], u["down"]), (u["pick"], u["on"])], until=b + 1.5 if wall else None)
    e = pf.ease

    def way(c, x0, x1, z, first):
        """the piece's middle and turn: on the car at c, in front of him between x0 and x1, z its height"""
        k = np.clip(np.arange(len(t)), int(np.searchsorted(t, x0)), int(np.searchsorted(t, x1)))
        yaw = p.yaw[k]
        m = p.xy[k] + np.stack([np.sin(yaw), -np.cos(yaw)], 1) * arm
        w = (e(t, x0, x0 + .30) if first else 1 - e(t, x1 - .35, x1))[:, None]
        m = m * w + np.asarray(c[:2]) * (1 - w)
        return np.c_[m, z], pf.rz(yaw * w[:, 0])
    carry = .74
    z0 = pf.track(t, [(u["free"], c0[2]), (u["back"] - .25, c0[2] + .03), (u["back"] + .45, carry), (u["turn"], carry - .05), (u["down"] - .06, .02), (u["down"] + 9, .02)])
    M0, R0 = way(c0, u["free"], u["down"], z0, True)
    z1 = pf.track(t, [(u["pick"], new_z), (u["pick"] + .55, max(carry, new_z + .12)), (u["there"] - .30, carry - .10), (u["there"] + .25, c1[2] + .05), (u["on"], c1[2])])
    M1, R1 = way(c1, u["pick"], u["on"], z1, False)
    tip = .09 * e(t, u["back"], u["back"] + .4) * (1 - e(t, u["turn"], u["down"]))
    X0, X1 = (M - np.einsum("kij,j->ki", R, mid) for M, R in ((M0, R0), (M1, R1)))
    X0, R0 = parts.turned(X0, R0, mid, tip + parts.rock(t, u["down"] - .04, .035, 3.6, 7.0), .02 * np.sin(t * 5.1) * e(t, u["back"], u["back"] + .3) * (1 - e(t, u["turn"], u["down"])))
    X1, R1 = parts.turned(X1, R1, mid, .09 * e(t, u["pick"] + .1, u["pick"] + .6) * (1 - e(t, u["there"], u["there"] + .4)), .02 * np.sin(t * 5.1 + 1) * e(t, u["pick"], u["pick"] + .5) * (1 - e(t, u["there"], u["there"] + .2)))
    X0, X1 = parts.grounded(X0, R0, low), parts.grounded(X1, R1, low)
    # ---- his hands: at its edge, the driver in the right one while there are bolts
    rot = lambda Rm, v: np.einsum("kij,j->ki", Rm, np.array(v, float))
    on = lambda X, R, x: X + rot(R, mid + [x, hl - .02, 0])
    grip = lambda X, R, s_: (on(X, R, s_ * min(.36, hw - .1)), rot(R, [0, -.2, 1.0]), rot(R, [0, -1.0, .15]), .75)
    f, l = st.body_axes(p)
    busy = lambda c, x, sd, hz: np.broadcast_to(c + [x, .30, .16], (len(t), 3)) + bodywork._busy(t, st.seed + sd, (.16, .10, .10), hz)
    segs = {}
    for h, s_ in (("L", 1.0), ("R", -1.0)):                      # (he looks to the front of the car: his left is at +x)
        segs[h] = [(a + .1, u["free"] - .25, busy(c0, s_ * .22, 3 if s_ > 0 else 8, 1.1), [0, -.4, .9], [0, -1.0, .1], .7),
                   (u["free"] - .10, u["down"] + .03, *grip(X0, R0, s_)),
                   (u["again"] + .2, u["go"] - .25, busy(c0, s_ * .20, 13 if s_ > 0 else 18, .9), [0, -.6, -.8], [0, -1.0, -.1], .6),
                   (u["pick"] - .05, u["on"] + .10, *grip(X1, R1, s_)),
                   (u["on"] + .35, u["shut"] - .2, busy(c1, s_ * .24, 23 if s_ > 0 else 28, 1.2), [0, -.4, .9], [0, -1.0, .1], .7)]
    S = lambda *k: pf.track(t, list(k))
    kn = np.maximum.reduce([e(t, a - .1, a + .35) * (1 - e(t, u["free"] + .30, u["free"] + .85)), e(t, u["again"] - .1, u["again"] + .35) * (1 - e(t, u["go"] - .4, u["go"])), e(t, u["there"] - .05, u["there"] + .35) * (1 - e(t, u["shut"] - .15, u["shut"] + .30))])
    bend = np.maximum(e(t, u["turn"] - .25, u["down"] - .05) * (1 - e(t, u["down"] + .05, u["down"] + .55)), .35 * e(t, u["pick"] - .4, u["pick"]) * (1 - e(t, u["pick"] + .3, u["pick"] + .8)) * (0 if wall else 2.8))
    p.work(np.maximum(.46 * kn, .44 * bend), .08 + .62 * kn + .95 * bend, np.maximum(kn, bend), [dict(s=h, **pc.follow(t, segs[h], .22)) for h in "LR"], knee=(kn > .5) * 1.0, wide=.5 * bend)
    eyes = [(a - .5, c0), (u["free"], c0), (u["back"] + .3, [-g * .6, ye + 1.2, .5]), (u["down"], [*old_at, .1]), (u["again"] - .6, c0), (u["go"] - .2, c0), (u["pick"] - .5, [*new_at, .8]), (u["pick"] + .3, [*new_at, .8]), (u["there"], c1), (b, c1), (b + 1.0, [0, ye + 1.0, .8])]
    p.look(pf.track(t, [(q, np.asarray(v, float)) for q, v in eyes]), .7 * e(t, a - .8, a) * (1 - e(t, b, b + .8)))
    st.done(p, rig)
    st.heard("driver", a + .3, u["free"] - .3, c0)
    st.heard("off", u["free"], u["free"] + .35, c0)
    st.heard("laid", u["down"] - .08, u["down"], [*old_at, .1])
    st.heard("seat", u["on"] - .15, u["on"], c1)
    st.heard("driver", u["on"] + .45, u["shut"] - .3, c1)
    if pc.DRY[0]:
        return
    for name, X, Rm, a_, b_, new_ in (("old", X0, R0, u["free"], 1e9, False), ("new", X1, R1, -1e9, u["on"], True)):
        E = bpy.data.objects.new(f"lmu_floor_{name}_{st.key}", None)
        E.empty_display_size = .1
        st.coll.objects.link(E)
        pc.key_thing(E, st.fr, X, Rm, st.J)
        for o in here:
            m = crash.in_car(o, root)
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
    for o in here:                                               # on the car: the old one until it's off, then the new one
        pc.shown(bodywork.fresh(o, o.name + "_new"), (F(u["on"]), 1e9), st.n)
        pc.shown(o, (-1e9, F(u["free"])), st.n)
    print(f"repair: car {st.key} gets a new floor, {a - st.T0:.0f}-{b - st.T0:.0f} s after it stopped ({2 * hw:.2f} x {2 * hl:.2f} m)", flush=True)
