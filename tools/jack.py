"""jack.py: how a car stands in its pit box. The game slides it into place while it's on its jacks and only lifts it for new tyres
or right before it leaves; here it stops where it will stand, and goes up when its crew needs it up."""
import math, os, sys
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crash

LIFT = .112             # how far the body goes up on its jacks (m): the wheels hang down by some 5 cm and are clear of the ground
HANG = .053


def ease(x, a, b):
    u = np.clip((x - a) / max(1e-6, b - a), 0, 1)
    return u * u * (3 - 2 * u)


def upness(x, ups):
    """0 on the ground, 1 up: it jumps up in a fifth of a second and drops in less"""
    u = np.zeros(len(x))
    for a, b in ups:
        r = np.clip((x - a) / .24, 0, 1)
        k = 1 - (1 - r) ** 2 + .05 * np.sin(np.clip((x - a - .16) / .30, 0, 1) * math.pi)        # (a bit too far, then it settles)
        d = 1 - np.clip((x - b) / .13, 0, 1) ** 2
        u = np.maximum(u, np.where(x < b, k, d) * (x > a))
    return u


TURN = (2.55, .80)      # from when until when it's turned before it goes (s before that)


def _yaw(q):
    """which way it stands (about the upright). q: w, x, y, z"""
    v = crash.qrot(np.asarray(q, float), np.array([0, 1.0, 0]))
    return math.atan2(-v[0], v[1])


def turned(P, Q, stop, t0, fps, n):
    """How far the game has turned it, from how it stopped to how it goes (rad), and moved it (m)."""
    T0, Tgo = stop[0], stop[1]
    if T0 < t0 or Tgo > t0 + (n - 1) / fps or Tgo - T0 < 6:
        return 0.0, 0.0
    f0, f1 = (int(np.clip(round((q - t0) * fps), 0, n - 1)) for q in (T0 + .3, Tgo))
    return math.remainder(_yaw(Q[f1]) - _yaw(Q[f0]), 2 * math.pi), float(np.linalg.norm((P[f1] - P[f0])[:2]))


def settle(root, objs, W, P, Q, stop, ups, t0, fps, n, animate, cam=None, turn=False):
    """P, Q (its place and turn in every frame) and its keys: it rolls to where it'll stand, stands there still, up during `ups`, and
    drives off from there. Changes P and Q in place; returns the frame that shows it standing.
    turn: it's turned on its jacks (TURN) to how it stands in the replay when it goes."""
    x = t0 + np.arange(n) / fps
    T0, Tgo = stop[0], stop[1]
    lifted = np.zeros(n, bool)
    for a, b in stop[2]:
        lifted |= (x > a - .15) & (x < b + .5)
    there = (x > T0 + .1) & (x < Tgo - .1)
    still = np.flatnonzero(there & ~lifted)
    if len(still) < 3:
        still = np.flatnonzero(there)
        if len(still) < 3:
            return None
        low = 1.0                                                # (only seen on its jacks)
    else:
        low = 0.0
    if turn:                                                 # (as it stood before that)
        a0 = _yaw(Q[int(np.clip(round((T0 + .3 - t0) * fps), 0, n - 1))])
        k = np.array([abs(math.remainder(_yaw(Q[i]) - a0, 2 * math.pi)) < .06 for i in still])
        still = still[k] if k.sum() > 2 else still
    m = np.median(P[still], 0)
    i0 = int(still[np.argmin(np.linalg.norm(P[still] - m, axis=1))])
    Pf, Qf = P[i0].copy(), Q[i0] / np.linalg.norm(Q[i0])
    Pf[2] -= low * .060
    u = upness(x, ups)
    f0, f1 = (int(np.clip(round((q - t0) * fps), 0, n - 1)) for q in (T0, Tgo))
    was = P.copy()
    w = np.where(x < T0, ease(x, T0 - 2.6, T0) if x[0] < T0 else 1.0, np.where(x > Tgo, 1 - ease(x, Tgo, Tgo + 2.6), 1.0))
    dP = np.where((x < T0)[:, None], Pf - P[f0], np.where((x > Tgo)[:, None], Pf - P[f1], 0.0))
    if T0 < x[0]:
        dP[x < T0] = 0
    P[:] = np.where(((x >= T0) & (x <= Tgo))[:, None], Pf + np.outer(u, [0, 0, LIFT]), P + dP * w[:, None])
    k = np.hanning((max(3, int(.55 * fps)) | 1) + 2)[1:-1]       # (it comes to rest, it doesn't stop dead)
    m_ = len(k) // 2
    for f in (f0,):                                              # (when it goes it's the replay alone, from the first moment it moves there)
        a, b = max(m_ + 1, f - 2 * m_), min(n - m_ - 1, f + 2 * m_)
        if b > a:
            flat = P[:, :2].copy()
            for j in (0, 1):
                P[a:b, j] = np.convolve(flat[a - m_:b + len(k) - 1 - m_, j], k / k.sum(), "valid")[:b - a]
    s = np.sign((Q @ Qf))[:, None]
    ref = np.where((x < T0)[:, None], Q[f0], Q[f1])
    Qw = Q.copy()
    way = np.where(((x >= T0) & (x <= Tgo))[:, None], Qf * s, Q + (Qf * s - ref * np.sign((ref * Q).sum(1))[:, None]) * w[:, None])
    Q[:] = way / np.linalg.norm(way, axis=1, keepdims=True)
    if turn:
        P1, Q1 = was[f1].copy(), Qw[f1] / np.linalg.norm(Qw[f1])
        k = ease(x, Tgo - TURN[0], Tgo - TURN[1])
        k = k * (.55 + .45 * k) / (.55 + .45)                    # (it takes a moment to get going)
        c = float(np.clip(Qf @ Q1, -1, 1))
        Q1, c = (Q1, c) if c >= 0 else (-Q1, -c)
        an = math.acos(c)
        S = (np.outer(np.sin((1 - k) * an), Qf) + np.outer(np.sin(k * an), Q1)) / max(1e-9, math.sin(an)) if an > 1e-4 else np.repeat(Q1[None], n, 0)
        on = (x > Tgo - TURN[0]) & (x <= Tgo)
        P[on] = (Pf + np.outer(k, P1 - Pf) + np.outer(u, [0, 0, LIFT]))[on]
        Q[on] = S[on]
        P[x > Tgo], Q[x > Tgo] = was[x > Tgo], Qw[x > Tgo]       # and it's the replay alone from the moment it goes
    fr = np.arange(1, n + 1, dtype=np.float32)
    root.rotation_mode = "QUATERNION"
    animate(root, "location", P.T.tolist(), fr)
    animate(root, "rotation_quaternion", Q.T.tolist(), fr)
    # ---- the wheels hang down while it's up, and carry it while it isn't
    v = np.where(x < T0, ease(x, T0 - .35, T0), np.where(x > Tgo, 1 - ease(x, Tgo, Tgo + .35), 1.0))
    for tag, (t, _hub, _R, _rim, L) in W.items():
        h = crash.hub_track(t, root, n)[:, 2]
        g = float(np.median(h[still])) + low * HANG
        dz = (g - HANG * u - h) * v
        if np.abs(dz).max() < 5e-4:
            continue
        for o in L:
            if o.parent is not None and any(o.parent == p for p in L):
                continue
            up = np.eye(4)
            if o.parent:
                up = (crash.in_car(o.parent, root) if o.parent != root else np.eye(4)) @ np.array(o.matrix_parent_inverse)
            d = np.outer(dz, [0, 0, 1.0]) @ np.linalg.inv(up[:3, :3]).T + np.array(o.delta_location, float)
            for c in crash._curves(o):
                if c.data_path == "delta_location":
                    d[:, c.array_index] += np.array([c.evaluate(k + 1) for k in range(n)]) - o.delta_location[c.array_index]
            animate(o, "delta_location", d.T.tolist(), fr)
        S = crash.TYRES.get(t.name)
        if S:
            f = np.asarray(S["flat"], float)
            press = float(np.median(f[still]))
            S["flat"] = f + ((press if not low else .010) * (1 - u) + .002 * u - f) * v
            S["hub"] = crash.hub_track(t, root, n)
            crash.set_tyre(S, n, animate)
    # ---- a camera that's bolted to it comes along
    ob = bpy.context.scene.camera
    if cam is not None and ob is not None and len(cam) >= n:
        rides = np.linalg.norm(np.asarray(cam)[:n] - was, axis=1) < 2.7
        if rides[there].mean() > .8:
            d = (P - was) * rides[:, None] + np.array(ob.delta_location, float)
            for c in crash._curves(ob):
                if c.data_path == "delta_location":
                    d[:, c.array_index] += np.array([c.evaluate(k + 1) for k in range(n)]) - ob.delta_location[c.array_index]
            animate(ob, "delta_location", d.T.tolist(), fr)
    print(f"pit box: it stands {np.linalg.norm((was[f0] - Pf)[:2]):.2f} m from where it first stopped, up at " + ", ".join(f"{a - T0:.1f}-{b - T0:.1f}" for a, b in ups) + " s", flush=True)
    return i0
