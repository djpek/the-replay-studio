#!/usr/bin/env python3
"""The studio window's models made ready for the graphics card: X.lite.glb -> X.fast.glb.

usage: fast_live.py [file.lite.glb ...]     (none: every track and car that has no up-to-date one)

The same model with the work done beforehand that the studio otherwise did at every start, on one core, with the window
frozen: pictures in the card's own format with all their smaller sizes (a quarter to an eighth of the memory), points that
are the same joined (the game's tracks come with three to every triangle) and point data nothing uses left out."""
import ctypes, glob, io, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native

LMU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu")
VERSION = 2
FMT = {(1, True): 134, (1, False): 133, (5, False): 141, (7, True): 146, (7, False): 145}      # Vulkan's numbers
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def ktx2(im, kind, srgb, cut=False):
    """A PIL picture as a KTX2 file with every smaller size. cut: see-through where alpha is low; the smaller sizes keep as
    much of a fence or a leaf standing as the full one shows."""
    L = native.lib("live")
    if im.width % 4 or im.height % 4:
        from PIL import Image
        im = im.resize(((im.width + 3) // 4 * 4, (im.height + 3) // 4 * 4), Image.BILINEAR)
    px = np.ascontiguousarray(np.asarray(im.convert("RGBA")))
    w, h, levels = im.width, im.height, []
    while True:
        if kind == 5:
            # the card works out the third direction from these two: longer than 1 together it's not a number, and black
            v = px[..., :2].astype(np.float32) / 127.5 - 1
            long = np.sqrt((v ** 2).sum(-1, keepdims=True))
            if (long > 0.98).any():
                px = px.copy()
                px[..., :2] = np.round((v * np.minimum(1, 0.98 / np.maximum(long, 1e-6)) + 1) * 127.5)
        out = np.empty(((w + 3) // 4) * ((h + 3) // 4) * (8 if kind == 1 else 16), np.uint8)
        L.squeeze(ptr(px), w, h, kind, ptr(out))
        levels.append(out.tobytes())
        if w == 1 and h == 1:
            break
        nw, nh = max(1, w // 2), max(1, h // 2)
        half = np.empty((nh, nw, 4), np.uint8)
        L.halve(ptr(px), w, h, ptr(half))
        if cut:
            half[..., 3] = np.minimum(255, half[..., 3] * 1.22)
        px, w, h = half, nw, nh
    # a smallest possible description block (the format number above says it all)
    model, block = {1: (128, 8), 5: (132, 16), 7: (134, 16)}[kind]
    n = {1: 1, 5: 2, 7: 1}[kind]
    body = struct.pack("<IHHBBBBBBBB8B", 0, 2, 24 + 16 * n, model, 1, 2 if srgb else 1, 0, 3, 3, 0, 0, block, *([0] * 7))
    for k in range(n):
        body += struct.pack("<HBBIII", 64 * k, block * 8 // n - 1, k, 0, 0, 0xffffffff)
    dfd = struct.pack("<I", 4 + len(body)) + body
    at = 80 + 24 * len(levels)
    head = b"\xabKTX 20\xbb\r\n\x1a\n" + struct.pack("<9I", FMT[kind, srgb], 1, im.width, im.height, 0, 0, 1, len(levels), 0) \
        + struct.pack("<4I2Q", at, len(dfd), 0, 0, 0, 0)
    pos, places = at + len(dfd), [None] * len(levels)
    data = b""
    for k in reversed(range(len(levels))):
        pad = -pos % 16
        data += b"\0" * pad
        pos += pad
        places[k] = struct.pack("<3Q", pos, len(levels[k]), len(levels[k]))
        data += levels[k]
        pos += len(levels[k])
    return head + b"".join(places) + dfd + data


def lighter_tree(name, cols, tri, mid):
    """A tree's triangles for the studio window: (point data, triangles). Always without the sheets of bark that thin
    branches melted into when the tree was simplified. mid = the version for 100 m and on: a fifth of the leaves, each
    bigger to fill the same crown, and the thicker half of the wood."""
    pos = cols[0]
    t = pos[tri]
    side = np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1)
    area2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    wood = any(k in name.lower() for k in ("bark", "branch", "trunk"))
    if wood:
        out = np.hypot(t.mean(1)[:, 0], t.mean(1)[:, 2]) > 0.5
        keep = ~((area2 / np.maximum(side, 1e-6) > 0.08) & out)
        if mid and keep.sum() > 400:
            keep &= area2 >= np.quantile(area2[keep], 0.6)
        return cols, tri[keep]
    if not mid or len(tri) < 1000:
        return cols, tri
    pick = np.sort(np.random.default_rng(1).permutation(len(tri))[:len(tri) // 5])
    flat = tri[pick].reshape(-1)
    new = [c[flat] for c in cols]
    p = new[0].reshape(-1, 3, 3)
    m = p.mean(1, keepdims=True)
    new[0] = (m + (p - m) * 2.1).reshape(-1, 3).astype(np.float32)
    return new, np.arange(len(flat)).reshape(-1, 3)


def convert(src, dst, mid=False):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    t0 = time.time()
    raw = np.memmap(src, np.uint8, "r")
    jl = struct.unpack("<I", raw[12:16].tobytes())[0]
    g = json.loads(raw[20:20 + jl].tobytes())
    bin_ = raw[20 + jl + 8:]
    views, acc = g["bufferViews"], g["accessors"]
    car = "/bases/" in os.path.abspath(src)
    tree = "/pbr/trees/" in os.path.abspath(src)
    if mid:                                              # its pictures are the near one's (the studio puts them on)
        for p in (p for m in g["meshes"] for p in m["primitives"]):
            p["extras"] = {"mat": p.pop("material", 0)}
        wear = g.pop("materials", [])
        g.pop("textures", None), g.pop("images", None)
    cutout = {srcs_ for m in g.get("materials", []) if m.get("alphaMode") == "MASK" or tree
              for srcs_ in [m.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")] if srcs_ is not None}
    cutout = {g["textures"][k].get("source") for k in cutout}

    def rows(i):
        a = acc[i]
        v, t, c = views[a["bufferView"]], TYPE[a["componentType"]], COUNT[a["type"]]
        at, size = v.get("byteOffset", 0) + a.get("byteOffset", 0), np.dtype(t).itemsize * c
        step = v.get("byteStride") or size
        if step == size:
            return bin_[at:at + size * a["count"]].view(t).reshape(-1, c)
        return np.lib.stride_tricks.as_strided(bin_[at:], (a["count"], step))[:, :size].copy().view(t).reshape(-1, c)

    # which pictures are colours, which bumps; which materials read the second set of coordinates
    use, second = {}, set()
    srcs = [t.get("source") for t in g.get("textures", [])]

    def seen(t, role, mi):
        if isinstance(t, dict) and "index" in t:
            use.setdefault(srcs[t["index"]], set()).add(role)
            tx = (t.get("extensions") or {}).get("KHR_texture_transform") or {}
            if tx.get("texCoord", t.get("texCoord", 0)) == 1:
                second.add(mi)
    for mi, m in enumerate(g.get("materials", [])):
        pb = m.get("pbrMetallicRoughness", {})
        seen(pb.get("baseColorTexture"), "colour", mi)
        seen(m.get("emissiveTexture"), "colour", mi)
        seen(m.get("normalTexture"), "bump", mi)
        seen(pb.get("metallicRoughnessTexture"), "plain", mi)
        seen(m.get("occlusionTexture"), "plain", mi)
        for e in (m.get("extensions") or {}).values():
            for k, t in e.items() if isinstance(e, dict) else ():
                seen(t, "bump" if "ormal" in k else "colour" if "olor" in k else "plain", mi)

    # points joined: once for each set of point data, however many parts draw from it
    L = native.lib("live")
    sets, new_acc, chunks = {}, [], []

    def add(data, target=None):
        chunks.append((data, target))
        return len(chunks) - 1

    def join(names, ids):
        cols = [rows(i) for i in ids]
        if tree:                                         # tints come as whole numbers
            cols = [c if c.dtype == np.float32 else (c / np.iinfo(c.dtype).max).astype(np.float32) for c in cols]
        if any(c.dtype != np.float32 for c in cols):
            return None
        full = np.ascontiguousarray(np.concatenate(cols, 1))
        key, at = full.copy(), 0
        for n, c in zip(names, cols):                    # told apart no finer than anyone could see
            if n == "NORMAL":
                key[:, at:at + 3] = np.round(key[:, at:at + 3] * 256) / 256
            elif n.startswith("TEXCOORD"):
                key[:, at:at + 2] = np.round(key[:, at:at + 2] * 65536) / 65536
            at += c.shape[1]
        key += 0.0                                       # -0 is 0
        n = len(full)
        remap, out = np.empty(n, np.uint32), np.empty_like(key)
        k = L.weld(ptr(key), ctypes.c_int64(n), ctypes.c_int64(key.shape[1] * 4), ptr(remap), ptr(out))
        first = np.empty(k, np.int64)
        first[remap[::-1]] = np.arange(n)[::-1]
        res, at = [], 0
        for c in cols:
            res.append(np.ascontiguousarray(full[first, at:at + c.shape[1]]))
            at += c.shape[1]
        return remap, res
    prims = [p for m in g["meshes"] for p in m["primitives"]]
    for p in prims:
        for k in [k for k in p["attributes"] if k.startswith("COLOR_") and k != "COLOR_0"]:
            p["attributes"].pop(k)
        if not mid and p.get("material") not in second:
            p["attributes"].pop("TEXCOORD_1", None)
        if "targets" not in p and "indices" in p and p.get("mode", 4) == 4 and "JOINTS_0" not in p["attributes"]:
            sets.setdefault(tuple(p["attributes"].items()), []).append(p)
    before = sum(acc[p["attributes"]["POSITION"]]["count"] for p in prims)
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        joined = dict(zip(sets, ex.map(lambda s: join([n for n, _i in s], [i for _n, i in s]), sets)))

        def picture(i):
            im = g["images"][i]
            if "bufferView" not in im:
                return None
            v = views[im["bufferView"]]
            data = bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]].tobytes()
            try:
                pic = Image.open(io.BytesIO(data))
                pic.load()
            except Exception as e:  # noqa: BLE001
                print(f"picture {im.get('name')}: {e}")
                return None
            roles = use.get(i, {"colour"})
            if min(pic.size) < 4 or pic.mode in ("I", "I;16", "F") or "colour" in roles and len(roles) > 1:
                return None
            see = "A" in pic.getbands() and np.asarray(pic.getchannel("A")).min() < 255 or "transparency" in pic.info
            kind = 5 if roles == {"bump"} else 7 if see or car else 1
            return ktx2(pic, kind, "colour" in roles, kind == 7 and i in cutout)
        pics = dict(zip(range(len(g.get("images", []))), ex.map(picture, range(len(g.get("images", []))))))

    def accessor(a, lim=False):
        a = np.ascontiguousarray(a)
        d = {"bufferView": add(a.tobytes(), 34963 if a.dtype.kind == "u" else 34962), "componentType": {np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125,
             np.dtype(np.float32): 5126}[a.dtype], "count": len(a), "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[a.shape[1]]}
        if lim:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        new_acc.append(d)
        return len(new_acc) - 1
    kept, done, after = {}, set(), 0

    def keep(i):                                         # taken over as it is
        if i not in kept:
            a = dict(acc[i])
            r = rows(i)
            a.pop("byteOffset", None)
            a["bufferView"] = add(np.ascontiguousarray(r).tobytes())
            new_acc.append(a)
            kept[i] = len(new_acc) - 1
        return kept[i]
    for s, ps in sets.items():
        if not joined[s]:
            continue
        remap, res = joined[s]
        if tree and len(ps) == 1:
            p = ps[0]
            mats = wear if mid else g["materials"]
            nm = mats[p["extras"]["mat"] if mid else p.get("material", 0)].get("name", "")
            cols, tri = lighter_tree(nm, res, remap[rows(p["indices"])[:, 0]].reshape(-1, 3), mid)
            if len(tri):
                used = np.unique(tri)
                back = np.zeros(len(cols[0]), np.uint32)
                back[used] = np.arange(len(used))
                p["attributes"] = {n: accessor(c[used], n == "POSITION") for (n, _i), c in zip(s, cols)}
                p["indices"] = accessor(back[tri.reshape(-1)].astype(np.uint16 if len(used) < 65535 else np.uint32)[:, None])
                after += len(used)
                done.add(id(p))
                continue
        att = {n: accessor(r, n == "POSITION") for (n, _i), r in zip(s, res)}
        after += len(res[0])
        for p in ps:
            ix = remap[rows(p["indices"])[:, 0]]
            t = ix.reshape(-1, 3)
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            if len(t):
                ix = t.reshape(-1)
            p["indices"] = accessor(ix.astype(np.uint16 if len(res[0]) < 65535 else np.uint32)[:, None])
            p["attributes"] = dict(att)
            done.add(id(p))
    for p in prims:
        if id(p) not in done:
            after += acc[p["attributes"]["POSITION"]]["count"]
            p["attributes"] = {k: keep(v) for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = keep(p["indices"])
            for t in p.get("targets", []):
                for k in t:
                    t[k] = keep(t[k])
    for sk in g.get("skins", []):
        if "inverseBindMatrices" in sk:
            sk["inverseBindMatrices"] = keep(sk["inverseBindMatrices"])
    for an in g.get("animations", []):
        for sm in an["samplers"]:
            sm["input"], sm["output"] = keep(sm["input"]), keep(sm["output"])
    small = 0
    for i, im in enumerate(g.get("images", [])):
        if "bufferView" not in im:
            continue
        v = views[im["bufferView"]]
        if pics.get(i):
            im["bufferView"], im["mimeType"] = add(pics[i]), "image/ktx2"
            small += 1
        else:
            im["bufferView"] = add(bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]].tobytes())
    g["accessors"], g["bufferViews"], at = new_acc, [], 0
    for d, target in chunks:
        at += -at % 16
        g["bufferViews"].append({"buffer": 0, "byteOffset": at, "byteLength": len(d), **({"target": target} if target else {})})
        at += len(d)
    g["buffers"] = [{"byteLength": at + -at % 4}]
    g.setdefault("asset", {})["extras"] = {"fast_live": VERSION}
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(dst + ".tmp", "wb") as f:
        f.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(js) + at + -at % 4, len(js), 0x4E4F534A) + js + struct.pack("<II", at + -at % 4, 0x004E4942))
        here = 0
        for d, _t in chunks:
            f.write(b"\0" * (-here % 16))
            here += -here % 16 + len(d)
            f.write(d)
        f.write(b"\0" * (-here % 4))
    os.utime(dst + ".tmp", (time.time(), max(time.time(), os.path.getmtime(src))))
    os.replace(dst + ".tmp", dst)
    print(f"{os.path.basename(dst)}: {os.path.getsize(src) / 1e6:.0f} -> {os.path.getsize(dst) / 1e6:.0f} MB, points {before / 1e6:.2f} -> {after / 1e6:.2f} M, "
          f"{small} of {len(g.get('images', []))} pictures, {time.time() - t0:.1f} s", flush=True)


def convert_picture(src, srgb):
    """One livery picture -> <name>.ktx2"""
    from PIL import Image
    im = Image.open(src)
    im.load()
    if min(im.size) < 4 or im.mode in ("I", "I;16", "F"):
        return
    open(src + ".tmp", "wb").write(ktx2(im, 7, srgb))
    os.replace(src + ".tmp", src + ".ktx2")


def pictures(files):
    """(file, is it a colour) for livery pictures, by what their livery.json uses them for"""
    out = []
    for d in {os.path.dirname(f) for f in files}:
        roles = {}
        try:
            for m in json.load(open(os.path.join(d, "livery.json"))).get("materials", {}).values():
                for role, f in m.items():
                    roles[os.path.join(d, f)] = role
        except Exception:  # noqa: BLE001
            continue
        out += [(f, roles[f] in ("base_color", "emissive")) for f in files if f in roles]
    return out


def main():
    given = [os.path.abspath(f) for f in sys.argv[1:] if not f.endswith(".glb")]
    if not sys.argv[1:]:
        given = [f for f in glob.glob(os.path.join(os.path.abspath(LMU), "liveries", "*", "*")) if f.endswith((".png", ".jpg"))
                 and not (os.path.exists(f + ".ktx2") and os.path.getmtime(f + ".ktx2") >= os.path.getmtime(f))]
    if given and native.lib("live"):
        t0 = time.time()
        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            n = len(list(ex.map(lambda a: convert_picture(*a), pictures(given))))
        print(f"{n} livery pictures, {time.time() - t0:.1f} s", flush=True)
    if sys.argv[1:]:
        sys.argv[1:] = [f for f in sys.argv[1:] if f.endswith(".glb")]
        if not sys.argv[1:]:
            return
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(LMU, "bases", "*.lite.glb"))) + sorted(glob.glob(os.path.join(LMU, "tracks", "*.lite.glb"))) \
        + sorted(f for f in glob.glob(os.path.join(LMU, "..", "pbr", "trees", "*_lod[12].glb")))
    if not native.lib("live"):
        sys.exit("needs gcc")
    for f in files:
        dst = f.replace(".lite.glb", ".glb")[:-4] + ".fast.glb"
        if not sys.argv[1:] and os.path.exists(dst) and os.path.getmtime(dst) >= max(os.path.getmtime(f), os.path.getmtime(os.path.splitext(__file__)[0] + ".version")):
            continue
        try:
            convert(f, dst)
            if "/pbr/trees/" in os.path.abspath(f) and f.endswith("_lod1.glb"):
                convert(f, f.replace("_lod1.glb", "_mid.glb"), True)
        except Exception as e:  # noqa: BLE001
            print(f"{os.path.basename(f)}: stays as it is ({type(e).__name__} {e})", flush=True)
            if sys.argv[1:]:
                raise


if __name__ == "__main__":
    main()
