"""Where the scanned trees go on each track: every billboard tree card in the
track model (a vertical quad with a tree material; palms, hedges, bushes and
tree-line walls skipped) becomes 1-4 trees at its spot, scaled to its height.
Narrow cards get conifers, wide ones the leafy tree.

Both the studio viewport and the Blender render read the result, so they show
the same trees:
  models/pbr/trees/placements/<track>.json
    {"variants": [...], "hide_materials": [...], "min_h": 3.0,
     "trees": [[x, y, z, variant, scale, yaw], ...]}     (glTF/studio coords, Y up)

python3 tools/tree_placements.py [track ...]    (default: every track in models/lmu/tracks)
"""
import glob, json, math, os, re, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
TREES = os.path.join(MODELS, "pbr", "trees")
TREE_MAT_RE = re.compile(r"^(FOLIAGE_TREES?[A-Z0-9_]*|TREE[A-Z0-9]?|FOLIAGE_?0?\d+)$", re.I)
TREE_SKIP_RE = re.compile(r"PALM|HEDGE|BUSH|SHRUB|LINE|GRASS", re.I)
MIN_H = float(os.environ.get("LMU_TREE_MIN_H", "1.0"))
CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load_glb(path):
    b = open(path, "rb").read()
    jl = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20:20 + jl])
    return g, b, 20 + jl + 8


def accessor(g, b, bin0, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    off = bin0 + v.get("byteOffset", 0) + a.get("byteOffset", 0)
    n = NC[a["type"]]
    dt = np.dtype(CT[a["componentType"]])
    stride = v.get("byteStride", 0) or dt.itemsize * n
    cnt = a["count"]
    if stride == dt.itemsize * n:
        return np.frombuffer(b, dt, count=cnt * n, offset=off).reshape(cnt, n).copy()
    raw = np.frombuffer(b, np.uint8, count=stride * (cnt - 1) + dt.itemsize * n, offset=off)
    return np.stack([np.frombuffer(raw[k * stride:k * stride + dt.itemsize * n].tobytes(), dt) for k in range(cnt)])


def node_mat(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(n.get("scale", [1, 1, 1]))
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


def islands(I, nv):
    """Vertex islands of a triangle list (label propagation)."""
    lab = np.arange(nv)
    flat = I.ravel()
    owner = np.repeat(np.arange(len(I)), 3)
    for _ in range(30):
        fm = np.full(len(I), nv, dtype=np.int64)
        np.minimum.at(fm, owner, lab[flat])
        new = lab.copy()
        np.minimum.at(new, flat, fm[owner])
        if np.array_equal(new, lab):
            break
        lab = new
    used = np.unique(flat)
    r = lab[used]
    o = np.argsort(r, kind="stable")
    return np.split(used[o], np.nonzero(np.diff(r[o]))[0] + 1)


def cards_of(track_glb):
    """[(Q world verts Y-up)] for each tree card, and the tree material names."""
    g, b, bin0 = load_glb(track_glb)
    mats = [m.get("name", "") for m in g.get("materials", [])]
    want = {i for i, m in enumerate(mats) if TREE_MAT_RE.match(m) and not TREE_SKIP_RE.search(m)}
    out = []

    def walk(i, P):
        n = g["nodes"][i]
        M = P @ node_mat(n)
        if "mesh" in n:
            for p in g["meshes"][n["mesh"]]["primitives"]:
                if p.get("material") not in want or "indices" not in p:
                    continue
                V = accessor(g, b, bin0, p["attributes"]["POSITION"]).astype(np.float64)
                V = V @ M[:3, :3].T + M[:3, 3]
                I = accessor(g, b, bin0, p["indices"]).ravel().astype(np.int64).reshape(-1, 3)
                for grp in islands(I, len(V)):
                    out.append(V[grp])
        for c in n.get("children", []):
            walk(c, M)
    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out, sorted(mats[i] for i in want)


def place(cards, idx):
    variants = sorted(idx)
    con = [v for v in variants if idx[v].get("kind") == "conifer" and idx[v]["height"] > 4.0]
    leafy = [v for v in variants if idx[v].get("kind") != "conifer"] or con
    vi = {v: k for k, v in enumerate(variants)}
    trees = []
    for Q in cards:
        h = Q[:, 1].max() - Q[:, 1].min()
        if len(Q) < 3 or h < MIN_H:
            continue
        hz = Q[:, [0, 2]]
        ctr = hz.mean(0)
        xy = hz - ctr
        ev, evec = np.linalg.eigh(xy.T @ xy)
        ax = evec[:, -1]
        proj = xy @ ax
        w = proj.max() - proj.min()
        if w > h * 3:
            continue
        n = int(np.clip(round(w / (0.55 * h)), 1, 4))
        seed = int(abs(ctr[0] * 7.13 + ctr[1] * 3.71) * 100) & 0x7FFFFFFF
        rng = np.random.default_rng(seed)
        base = Q[:, 1].min()
        for k in range(n):
            off = ((k + 0.5) / n - 0.5) * w * 0.8 if n > 1 else 0.0
            x = ctr[0] + ax[0] * off + rng.normal(0, 0.4)
            z = ctr[1] + ax[1] * off + rng.normal(0, 0.4)
            pool = leafy if w / n > 0.85 * h else con
            v = pool[rng.integers(len(pool))]
            s = h / idx[v]["height"] * rng.uniform(0.9, 1.08)
            trees.append([round(float(x), 2), round(float(base), 2), round(float(z), 2), vi[v], round(float(s), 3),
                          round(float(rng.uniform(0, 2 * math.pi)), 3)])
    return variants, trees


def main():
    idx = json.load(open(os.path.join(TREES, "trees.json")))
    tracks = sys.argv[1:] or sorted(os.path.basename(f)[:-len(".lite.glb")]
                                    for f in glob.glob(os.path.join(MODELS, "lmu", "tracks", "*.lite.glb")))
    os.makedirs(os.path.join(TREES, "placements"), exist_ok=True)
    for t in tracks:
        f = os.path.join(MODELS, "lmu", "tracks", f"{t}.lite.glb")
        if not os.path.exists(f):
            print(t, "not found")
            continue
        cards, hide = cards_of(f)
        variants, trees = place(cards, idx)
        json.dump({"variants": variants, "hide_materials": hide, "min_h": MIN_H, "trees": trees},
                  open(os.path.join(TREES, "placements", f"{t}.json"), "w"), separators=(",", ":"))
        print(f"{t}: {len(cards)} cards -> {len(trees)} trees  (replaces {', '.join(hide) or 'none'})", flush=True)


if __name__ == "__main__":
    main()
