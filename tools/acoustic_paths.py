# Sound paths for a shot, traced through the real track model (Blender, headless):
#   blender -b <track .blend> --python tools/acoustic_paths.py -- <shot.json> <out.npz>
#
# For every car, every ACOUSTIC_STEP-th frame (default 3):
#   delta    detour (m) the sound has to take over / round whatever blocks the
#            straight line exhaust -> camera (0 = clear line of sight)
#   rear_cos how much the camera is behind the car (1 = straight behind, the
#            exhaust side; -1 = in front, the body shadows the exhaust)
# Echoes: hard surfaces (walls, barriers, buildings, stands, rock, tarmac edges)
# round a still camera are found with rays from the camera and merged into up
# to ACOUSTIC_TAPS reflector patches (point, normal, size, hardness); for each
# car / frame the gain of every patch (0 when the car can't see it).
# Reverb: how enclosed the camera is (share of rays hitting something hard).
# engine_audio.py turns these into occlusion filtering, echoes and reverb.
import bpy, sys, os, re, json, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

a = sys.argv[sys.argv.index("--") + 1:]
shot_path, out_path = a[0], a[1]
shot = json.load(open(shot_path))
STEP = int(os.environ.get("ACOUSTIC_STEP", "3"))
K = int(os.environ.get("ACOUSTIC_TAPS", "12"))
NR = int(os.environ.get("ACOUSTIC_RAYS", "1500"))

SKIP = re.compile(r"FOLIAGE|TREE|BUSH|HEDGE|SKY|CLOUD|DECAL|SHADOW|FENCE|CHAIN|NET|CROWD|FLAG|BIRD|LIGHTBEAM|GLOW|LMU_", re.I)
HARD = re.compile(r"WALL|BARRIER|ARMCO|CONC|BLD|BUILD|PIT|STAND|GSTAND|TSO|ROCK|CLIFF|GLASS|METAL|BRIDGE|TYRE|TIRE|SAFER|GANTRY|ADVERT|PODIUM|TOWER|STEEL|BRICK", re.I)
SOFT = re.compile(r"GRASS|TERRAIN|GRVL|GRAVEL|SAND|DIRT|FOREST", re.I)


def cv(p):                       # Bevy (Y up) -> Blender (Z up)
    return Vector((p[0], -p[2], p[1]))


def bevy(v):
    return [v[0], v[2], -v[1]]


# ---- one BVH of the solid track model, with a hardness per triangle ----
dg = bpy.context.evaluated_depsgraph_get()
V_all, T_all, H_all = [], [], []
nv = 0
for o in bpy.context.scene.objects:
    if o.type != "MESH" or not o.data.polygons:
        continue
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    if not nt:
        oe.to_mesh_clear()
        continue
    mats = [(m.name if m else "") for m in me.materials]
    tv = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    tm = np.empty(nt, dtype=np.int32)
    me.loop_triangles.foreach_get("material_index", tm)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world)
    W = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    oe.to_mesh_clear()
    ext = W.max(0) - W.min(0)
    if ext[:2].max() > 30000:
        continue                                  # sky domes
    name = o.name
    keep = np.ones(nt, dtype=bool)
    hard = np.full(nt, 0.35, dtype=np.float32)
    for mi, mn in enumerate(mats):
        sel = tm == mi
        tag = f"{mn} {name}"
        if SKIP.search(tag):
            keep[sel] = False
        elif HARD.search(tag):
            hard[sel] = 0.9
        elif SOFT.search(tag):
            hard[sel] = 0.15
        elif re.search(r"ROAD|RD|ASPH|TRACK|RUNOFF|KERB|CURB|RMBL", tag, re.I):
            hard[sel] = 0.6
    if not keep.any():
        continue
    tri = tv.reshape(-1, 3)[keep]
    V_all.append(W)
    T_all.append(tri + nv)
    H_all.append(hard[keep])
    nv += len(W)
V = np.concatenate(V_all)
T = np.concatenate(T_all)
HARDNESS = np.concatenate(H_all)
print(f"acoustics: {len(T)} triangles in the sound model", flush=True)
bvh = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(t) for t in T], all_triangles=True)
del V_all, T_all


def clear(p, q, slack=0.4):
    d = q - p
    L = d.length
    if L < 1e-3:
        return True
    hit = bvh.ray_cast(p, d / L, max(0.0, L - slack))
    return hit[0] is None


def detour(p, q):
    """Shortest of a set of bent paths p -> E -> q round / over what blocks the
    line (E raised above, or pushed sideways at a few points along it)."""
    d = q - p
    L = d.length
    hit = bvh.ray_cast(p, d / L, L - 0.4)
    if hit[0] is None:
        return 0.0
    t_hit = max(0.05, min(0.95, (hit[0] - p).length / L))
    side = d.cross(Vector((0, 0, 1)))
    side = side.normalized() if side.length > 1e-6 else Vector((1, 0, 0))
    best = 1e9
    for t in sorted({t_hit, 0.25, 0.5, 0.75}):
        base = p + d * t
        for h in (1.0, 2.0, 3.5, 5.5, 8.0, 12.0, 18.0, 26.0, 38.0, 55.0, 80.0):
            if h >= best:
                break
            for off in (Vector((0, 0, h)), side * h, -side * h):
                e = base + off
                if clear(p, e) and clear(e, q):
                    best = min(best, (e - p).length + (q - e).length - L)
                    break
    return min(best, 120.0)


# ---- camera, cars ----
cams = shot["camera"]
nf = shot["frame_count"]
fidx = np.arange(0, nf, STEP)
camB = [cv(cams[min(i, len(cams) - 1)][0:3]) for i in fidx]
static = max((c - camB[0]).length for c in camB) < 1.0
print(f"acoustics: {len(fidx)} frames, camera {'still' if static else 'moving'}", flush=True)


def fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


DIRS = fib_dirs(NR)


def survey(c):
    """Rays from the camera: hit points, normals, hardness; enclosure stats."""
    pts, nrm, hd, rng = [], [], [], []
    hard_hits = 0
    for d in DIRS:
        dv = Vector(d)
        h = bvh.ray_cast(c, dv, 300.0)
        if h[0] is None:
            continue
        k = HARDNESS[h[2]]
        pts.append(tuple(h[0]))
        nrm.append(tuple(h[1]))
        hd.append(k)
        rng.append(h[3])
        if k > 0.5 and d[2] > -0.2:
            hard_hits += 1
    return np.array(pts), np.array(nrm), np.array(hd), np.array(rng), hard_hits / NR


pts, nrm, hd, rng, enclosure = survey(camB[0])
mean_rng = float(np.mean(rng)) if len(rng) else 300.0
# reflector patches: merge hard hits on a 6 m grid with similar facing
patches = []
if static and len(pts):
    sel = hd > 0.5
    P, N_, Hh, R_ = pts[sel], nrm[sel], hd[sel], rng[sel]
    dOmega = 4 * math.pi / NR
    cells = {}
    for p, n, h, r in zip(P, N_, Hh, R_):
        key = (int(p[0] // 6), int(p[1] // 6), int(p[2] // 6), int(round(n[0] * 2)), int(round(n[1] * 2)), int(round(n[2] * 2)))
        c = cells.setdefault(key, [np.zeros(3), np.zeros(3), 0.0, 0.0, 0])
        c[0] += p
        c[1] += n
        c[2] += h
        c[3] += r * r * dOmega            # area this ray stands for
        c[4] += 1
    for c in cells.values():
        p = c[0] / c[4]
        n = c[1] / max(1e-6, np.linalg.norm(c[1]))
        area = c[3]
        r = np.linalg.norm(p - np.array(camB[0]))
        patches.append((area * (c[2] / c[4]) / max(r, 5.0), p, n, area, c[2] / c[4]))
    patches.sort(key=lambda x: -x[0])
    patches = patches[:K]
print(f"acoustics: enclosure {enclosure:.2f}, mean ray {mean_rng:.0f} m, {len(patches)} echo patches", flush=True)

cars = shot["cars"]
ids = [c.get("id") for c in cars]
delta = np.zeros((len(cars), len(fidx)), dtype=np.float32)
rear = np.zeros((len(cars), len(fidx)), dtype=np.float32)
pg = np.zeros((len(cars), len(fidx), len(patches)), dtype=np.float32)


def nose_of(q):                  # Bevy nose = q * +Z
    x, y, z, w = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


for ci, car in enumerate(cars):
    fr = car["frames"]
    for j, i in enumerate(fidx):
        f = fr[i] if i < len(fr) else None
        if f is None:
            delta[ci, j] = 120.0
            continue
        nose = nose_of(f[3:7]) if len(f) >= 7 else np.array([0, 0, 1.0])
        nose[1] = 0
        nose /= max(1e-6, np.linalg.norm(nose))
        ex = np.array(f[0:3]) - nose * 2.0 + np.array([0, 0.45, 0])     # the exhaust, at the tail
        s = cv(ex)
        c = camB[j]
        if (s - c).length > 450:
            delta[ci, j] = 120.0
            continue
        delta[ci, j] = detour(c, s)
        to_cam = np.array(bevy(c - s))
        to_cam[1] = 0
        rear[ci, j] = float(np.dot(-nose, to_cam / max(1e-6, np.linalg.norm(to_cam))))
        for k, (_, p, n, area, h) in enumerate(patches):
            P = Vector(p)
            inc = P - s
            d1 = inc.length
            if d1 < 1.0 or not clear(s, P, 0.8):
                continue
            n_v = Vector(n)
            refl = (inc / d1) - 2 * (inc / d1).dot(n_v) * n_v
            out = (c - P).normalized()
            spec = max(0.0, refl.dot(out)) ** 6
            facing = max(0.0, -(inc / d1).dot(n_v))
            pg[ci, j, k] = h * facing * (0.15 + 0.85 * spec) * min(1.0, math.sqrt(area) / max(d1, 1.0))
    if ci % 5 == 0:
        print(f"  car {ci + 1}/{len(cars)}", flush=True)

np.savez_compressed(out_path, step=STEP, frames=fidx, ids=np.array([str(i) for i in ids]), delta=delta, rear_cos=rear,
                    patch_pos=np.array([bevy(Vector(p[1])) for p in patches], dtype=np.float32).reshape(-1, 3),
                    patch_gain=pg, enclosure=enclosure, mean_range=mean_rng, static=static)
blocked = (delta[(delta > 0) & (delta < 120)])
print(f"acoustics: done -> {out_path}; occluded {100 * (delta > 0.5).mean():.0f}% of car-frames "
      f"(median detour {np.median(blocked) if len(blocked) else 0:.1f} m)", flush=True)
