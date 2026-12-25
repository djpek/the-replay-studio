"""3D spectators for the grandstands and banks: bodies in several shapes, posed and dressed, each action as a short loop of poses.
python3 people.py OUT.npz   -> verts / faces / part labels for every mesh, and a table (body, action, frame -> mesh)"""
import sys, json, numpy as np
from skimage.measure import marching_cubes
import fast_simplification as fs
from multiprocessing import Pool
SKIN, HAIR, TOP, LEGS, SHOE, HAT, DARK = range(7)
rot = lambda ax, a: (lambda c, s: np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax]))(np.cos(np.radians(a)), np.sin(np.radians(a)))

BODIES = [  # height, girth, shoulder half width, hip half width, hair, hat, coat length, bust
    dict(h=1.78, g=1.00, sh=.180, hip=.098, hair="short", hat=None, coat=.10, bust=0),
    dict(h=1.66, g=.88, sh=.150, hip=.108, hair="long", hat=None, coat=.02, bust=.55),
    dict(h=1.83, g=1.28, sh=.200, hip=.118, hair="short", hat="cap", coat=.06, bust=0),
    dict(h=1.70, g=.93, sh=.152, hip=.105, hair="tail", hat=None, coat=.22, bust=.4),
    dict(h=1.75, g=1.05, sh=.182, hip=.100, hair="short", hat="beanie", coat=.14, bust=0),
    dict(h=1.36, g=.84, sh=.130, hip=.080, hair="short", hat="cap", coat=.04, bust=0),
]
# action: (sitting, frames, seconds a loop)
ACTIONS = dict(idle=(0, 4, 5.0), pockets=(0, 4, 6.0), crossed=(0, 4, 6.0), film=(0, 4, 3.0), clap=(0, 8, .62), wave=(0, 8, 1.1), cheer=(0, 8, .9),
               sit=(1, 4, 5.0), sitlean=(1, 4, 6.0), sitfilm=(1, 4, 3.0), sitclap=(1, 8, .62), sitcheer=(1, 8, 1.0))


def pose(b, act, t):
    """Joint places (metres, facing -y, feet at z 0) at phase t (0..1)."""
    H, sit = b["h"], ACTIONS[act][0]
    w = np.sin(2 * np.pi * t)
    w2 = np.cos(2 * np.pi * t)
    up, fo, th, sh = .172 * H, .150 * H, .245 * H, .243 * H
    J = {}
    lean = {"idle": 2, "pockets": -2, "crossed": 0, "film": 1, "clap": 3, "wave": 1, "cheer": -3, "sit": 6, "sitlean": 30, "sitfilm": 8, "sitclap": 12, "sitcheer": 0}[act]
    lean += 1.0 * w
    hipz = (sh + .040 * H + .03) if sit else .527 * H + (.018 * abs(w) if act == "cheer" else 0)
    sway = 0 if sit else .012 * w
    J["hip"] = hip = np.array([sway, 0 if not sit else .05, hipz])
    S = rot("x", lean) @ rot("y", 1.5 * w2)                 # (leaning forward = towards -y)
    F = lambda v: hip + S @ np.array(v) * [1, 1, 1]
    S = rot("x", lean) @ rot("y", 1.5 * w2)
    J["belly"], J["chest"], J["neck"] = F([0, -.004, .10 * H]), F([0, .004, .205 * H]), F([0, .012, .300 * H])
    nod = -lean * .75 + (4 * w if act in ("cheer", "sitcheer") else 1.5 * w)
    HR = S @ rot("x", nod) @ rot("z", 5 * w2)
    J["HR"], J["S"] = HR, S
    J["head"] = J["neck"] + HR @ np.array([0, -.012, .092 * H])
    for s, k in ((1, "L"), (-1, "R")):
        J["sho" + k] = sho = F([s * b["sh"], .008, .275 * H])
        # upper arm (down by the side), forearm, as turns
        ph = w if s > 0 else -w
        A = dict(idle=(8, 0, 14), pockets=(16, 24, 32), crossed=(12, -34, 0), film=(16, -58 - 2 * w, 0), clap=(14, -38, 0), wave=(8, 0, 12), cheer=(22, 0, 0),
                 sit=(9, -26, 0), sitlean=(12, -52, 0), sitfilm=(16, -56 - 2 * w, 0), sitclap=(14, -40, 0), sitcheer=(22, 0, 0))[act]
        U = S @ rot("y", -s * A[0]) @ rot("x", A[1])
        el = sho + U @ np.array([0, 0, -up])
        tgt = None
        if act == "pockets": tgt = hip + S @ np.array([s * (b["hip"] + .085), -.02, .01])
        elif act == "crossed": tgt = J["chest"] + S @ np.array([-s * .10, -.165 * b["g"] ** .5 - .02 * (s > 0), -.045 + .02 * s])
        elif act in ("film", "sitfilm"): tgt = J["head"] + S @ np.array([s * .055, -.34, -.02])
        elif act in ("clap", "sitclap"): tgt = J["chest"] + S @ np.array([s * (.022 + .075 * (1 + w2) / 2), -.33, .03])
        elif act == "wave" and s > 0:
            el = sho + S @ np.array([.16, -.05, .17]) * up / .30
            tgt = el + S @ (rot("y", 22 * w) @ np.array([0, -.03, 1.0])) * fo
        elif act in ("cheer", "sitcheer"):
            el = sho + S @ np.array([s * .15, -.05, .22 + .05 * ph]) * up / .30
            tgt = el + S @ (rot("y", s * (6 + 14 * ph)) @ np.array([0, -.10, 1.0])) * fo
        elif act == "sit": tgt = hip + np.array([s * .085, -.36, .075])
        elif act == "sitlean": tgt = hip + np.array([s * .045, -.47, .10])
        if tgt is None:
            ha = el + S @ rot("y", -s * 2) @ rot("x", -A[2]) @ np.array([0, 0, -fo])
        elif act in ("wave", "cheer", "sitcheer"):
            ha = tgt
        else:                                             # elbow where both bones reach
            d = tgt - sho
            L = np.clip(np.linalg.norm(d), .12, (up + fo) * .985)
            d = d / np.linalg.norm(d)
            ha = sho + d * L
            a = (up ** 2 - fo ** 2 + L ** 2) / (2 * L)
            r = np.sqrt(max(up ** 2 - a ** 2, 0))
            hint = np.array([s * .8, .35 if act != "pockets" else .9, -.8])
            hint = hint - d * hint.dot(d)
            el = sho + d * a + hint / np.linalg.norm(hint) * r
        J["elb" + k], J["han" + k] = el, ha
        J["hj" + k] = hj = hip + np.array([s * b["hip"], 0, -.01])
        if sit:
            sp = 1.25 if s > 0 else 1.05
            kn = hj + np.array([s * .055 * sp, -th * .985, .035])
            fz = .075
            an = np.array([kn[0] + s * .01, kn[1] + (.02 if s > 0 else -.06), fz])
        else:
            st = .035 if s > 0 else -.01
            an = np.array([s * (b["hip"] + .035), .02 - st, .075])
            m = (hj + an) / 2
            L = np.linalg.norm(hj - an)
            m[1] -= np.sqrt(max(((th + sh) / 2) ** 2 - (L / 2) ** 2, 0)) * .7
            kn = m
        J["kne" + k], J["ank" + k] = kn, an
    return J


def cone(P, a, b, ra, rb):
    ba = b - a
    h = np.clip(((P - a) @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(P - a - h[..., None] * ba, axis=-1) - (ra + (rb - ra) * h)


def ell(P, c, r, R=np.eye(3)):
    q = (P - c) @ R
    k0 = np.linalg.norm(q / r, axis=-1)
    return (k0 - 1) * min(r) * np.clip(k0, .6, 1.6) ** .25


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def build(job):
    bi, act, fi, res, tris = job
    b = BODIES[bi]
    J = pose(b, act, fi / ACTIONS[act][1])
    g, H = b["g"] ** .5, b["h"]
    s = H / 1.75
    pts = np.array([v for k, v in J.items() if v.ndim == 1])
    lo, hi = pts.min(0) - .22, pts.max(0) + .24
    lo[2] = -.01
    ax = [np.arange(lo[i], hi[i], res) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    S, HR = J["S"], J["HR"]
    # clothes: torso, coat, sleeves
    top = ell(P, J["chest"], np.array([.168 * s * g * (b["sh"] / .2) ** .6, .118 * s * g, .185 * s]), S)
    top = smin(top, ell(P, J["belly"], np.array([.152 * s * g, .115 * s * g * (1.12 if g > 1.1 else 1), .17 * s]), S), .08)
    top = smin(top, ell(P, J["hip"] + S @ np.array([0, 0, .02]), np.array([(b["hip"] + .075) * g, .118 * s * g, .115 * s]), S), .06)
    if b["bust"]:
        top = smin(top, ell(P, J["chest"] + S @ np.array([0, -.075, .0]), np.array([.115, .065 + .02 * b["bust"], .062]) * s, S), .05)
    top = smin(top, cone(P, J["shoL"] - S @ [.02, 0, .012], J["shoR"] + S @ [.02, 0, -.012], .056 * s * g, .056 * s * g), .06)
    for k in "LR":
        top = smin(top, cone(P, J["neck"] + S @ np.array([0, .01, -.01]), J["sho" + k], .050 * s, .050 * s * g), .05)
    top = smin(top, cone(P, J["neck"] + S @ np.array([0, .01, -.03]), J["neck"] + S @ np.array([0, .004, .028]), .072 * s * g, .058 * s), .03)       # collar
    if not ACTIONS[act][0]:                               # the hem: straight all round, a little wider than the hips
        q = (P - J["hip"]) / np.array([(b["hip"] + .082) * g, .128 * s * g, 1.0])
        skirt = (np.linalg.norm(q[:, :2], axis=1) - 1.0 - .25 * np.maximum(0, -q[:, 2])) * .12
        hem = -.035 - b["coat"] - q[:, 2] + .006 * np.sin(9 * np.arctan2(q[:, 1], q[:, 0]))
        top = smin(top, np.maximum(np.maximum(skirt, hem), q[:, 2] - .12), .055)
        top = np.maximum(top, hem)
    for k in "LR":
        arm = smin(cone(P, J["sho" + k], J["elb" + k], .056 * s * g, .047 * s * g), cone(P, J["elb" + k], J["han" + k], .049 * s * g, .038 * s * g), .02)
        top = smin(top, arm, .035)
    # trousers, shoes
    legs = ell(P, J["hip"] - [0, 0, .015], np.array([(b["hip"] + .068) * g, .112 * s * g, .10 * s]))
    shoe = np.full(len(P), 9.)
    for k in "LR":
        legs = smin(legs, smin(cone(P, J["hj" + k], J["kne" + k], .083 * s * g, .060 * s * g), cone(P, J["kne" + k], J["ank" + k], .061 * s * g, .049 * s), .02), .03)
        a = J["ank" + k]
        shoe = np.minimum(shoe, smin(cone(P, np.array([a[0], a[1] + .035, .045]), np.array([a[0] * 1.02, a[1] - .135 * s, .036]), .046 * s, .037 * s), P[:, 2] * -1 + .004, -.004) if False else
                          np.maximum(cone(P, np.array([a[0], a[1] + .035, .048]), np.array([a[0] * 1.03, a[1] - .135 * s, .036]), .047 * s, .040 * s), .004 - P[:, 2]))
    # skin: head, neck, hands
    hr, hc = np.array([.074, .094, .114]) * (s if H > 1.5 else s * 1.22), J["head"] + HR @ np.array([0, 0, .055 * s])
    hq = (P - hc) @ HR
    head = ell(P, hc, hr, HR)
    head = smin(head, ell(P, hc + HR @ (np.array([0, -.030, -.070]) * hr / [.074, .094, .114]), hr * [.74, .66, .50], HR), .03)       # jaw
    head = smin(head, ell(P, hc + HR @ np.array([0, -hr[1] * 1.02, -hr[2] * .16]), np.array([.013, .018, .024]) * s, HR), .012)          # nose
    for e in (1, -1):
        head = smin(head, ell(P, hc + HR @ np.array([e * hr[0] * .99, .008, -hr[2] * .10]), np.array([.010, .020, .030]) * s, HR), .006)
        head = -smin(-head, ell(P, hc + HR @ np.array([e * .030, -hr[1] * 1.0, .012]), np.array([.018, .014, .013]) * s, HR), .012)     # eye sockets
    skin = smin(head, cone(P, J["neck"], J["head"], .050 * s, .047 * s), .02)
    for k in "LR":
        d = J["han" + k] - J["elb" + k]
        d /= np.linalg.norm(d)
        c = J["han" + k] + d * .055 * s
        skin = np.minimum(skin, smin(cone(P, J["han" + k], c, .029 * s, .034 * s), cone(P, c, c + d * .072 * s, .030 * s, .018 * s), .02))
    # hair, hats
    hair = ell(P, hc + HR @ np.array([0, .014, .016]), hr * 1.115, HR)
    cut = np.maximum(hq[:, 1] * -1 - hr[1] * .52 - np.maximum(0, hr[2] * .62 - hq[:, 2]) * -.55 * 0, 0)
    front = (-hq[:, 1] - hr[1] * .35) * .8 + (hr[2] * .42 - hq[:, 2]) * .6                 # the face stays free
    low = -hr[2] * .35 - hq[:, 2]
    if b["hair"] == "short":
        hair = np.maximum(np.maximum(hair, front), low)
    else:
        hair = np.maximum(hair, front)
        if b["hair"] == "long":
            back = ell(P, hc + HR @ np.array([0, .052, -.10]) * 1.0, np.array([.088, .060, .175]) * s, HR)
            hair = smin(hair, np.maximum(back, front), .03)
        else:
            hair = np.maximum(hair, low * .8)
            hair = smin(hair, cone(P, hc + HR @ np.array([0, .105, .02]), hc + HR @ np.array([0, .135, -.17]), .032 * s, .016 * s), .02)
    hat = np.full(len(P), 9.)
    if b["hat"] == "cap":
        hat = np.maximum(ell(P, hc + HR @ np.array([0, .006, .030]), hr * 1.16, HR), hr[2] * .30 - hq[:, 2])
        q = hq - np.array([0, -hr[1] * 1.30, hr[2] * .36])
        brim = np.maximum(np.linalg.norm(q[:, :2] / [1.0, 1.15], axis=1) - .068 * s, np.abs(q[:, 2] + 1.6 * q[:, 0] ** 2 / .1 * .1) - .009)
        hat = np.minimum(hat, brim)
    elif b["hat"] == "beanie":
        hat = np.maximum(ell(P, hc + HR @ np.array([0, .008, .036]), hr * 1.19, HR), hr[2] * .22 - hq[:, 2])
    dark = np.full(len(P), 9.)
    if act in ("film", "sitfilm"):
        c = (J["hanL"] + J["hanR"]) / 2 + np.array([0, -.05, .055])
        q = np.abs(P - c) - np.array([.078, .008, .040])
        dark = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - .004
    parts = np.stack([skin, hair, top, legs, shoe, hat, dark])
    # what's worn on top wins where two touch
    f = np.minimum.reduce([skin, hair, smin(top, legs, .012), shoe, hat, dark]).reshape([len(a) for a in ax])
    v, fc, _, _ = marching_cubes(f, 0.0, spacing=(res,) * 3)
    v = v + lo
    v, fc = fs.simplify(v.astype(np.float32), fc.astype(np.int32), target_count=tris, agg=5)
    # part of each face, from the fields at its middle
    m = v[fc].mean(1)
    ix = tuple(np.clip(np.round((m - lo) / res).astype(int), 0, [len(a) - 1 for a in ax]).T)
    ix_ = ix
    lab = (parts.reshape(7, *f.shape)[(slice(None),) + ix] - np.array([0, .004, .001, 0, .004, .008, .01])[:, None]).argmin(0)
    return job, v.astype(np.float32), fc.astype(np.uint16), lab.astype(np.uint8)


if __name__ == "__main__":
    out, res, tris = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .0085, int(sys.argv[3]) if len(sys.argv) > 3 else 1700
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    jobs = [(b, a, f, res, tris) for b in range(len(BODIES)) for a in ACTIONS for f in range(ACTIONS[a][1]) if not only or (a in only and f in (0, 2))]
    V, F, L, T = [], [], [], []
    with Pool() as p:
        for (b, a, f, _, _), v, fc, l in p.imap(build, jobs, chunksize=4):
            T.append((b, list(ACTIONS).index(a), f, sum(map(len, V)), len(v), sum(map(len, F)), len(fc)))
            V.append(v); F.append(fc); L.append(l)
    np.savez_compressed(out, v=np.concatenate(V), f=np.concatenate(F), l=np.concatenate(L), table=np.array(T), actions=json.dumps(ACTIONS), heights=np.array([b["h"] for b in BODIES]))
    print(len(T), "meshes", sum(map(len, V)), "verts", sum(map(len, F)), "faces")
