"""Every picture on the card only as big as this shot can show it.

For each surface: how many metres one repeat of its picture covers, and how close it comes to the camera while it's in
view -> how many pixels of it a frame can show. Bigger copies can't be seen, but they fill an 8 GB card, and once it's
full Cycles runs from system memory at a fraction of the speed. Small copies are kept in the texture cache folder."""
import hashlib, math, os, re
import bpy
import numpy as np
from mathutils import Vector

PLAIN = ("Non-Color", "Raw", "Linear Rec.709", "Generic Data")
PLANTS = re.compile(r"^(flower_|grass_medium|fern_|searsia)", re.I)
TEX_DIR = os.path.expanduser(os.environ.get("LMU_TEX_DIR", "~/.cache/lmu-replay-studio/textures"))
SHARP = float(os.environ.get("LMU_TEX_SHARP", "1.3"))      # texels for every pixel of the frame


def head(im):
    """(w, h, bits) from the file itself: im.size would decode the whole picture."""
    try:
        if im.packed_file:
            h = im.packed_file.data[:32]
        else:
            with open(bpy.path.abspath(im.filepath_raw), "rb") as f:
                h = f.read(32)
        if h[:4] == b"\x89PNG":
            return int.from_bytes(h[16:20], "big"), int.from_bytes(h[20:24], "big"), h[24]
    except OSError:
        pass
    r = (im.size[0], im.size[1], 32 if im.is_float else 8)
    im.buffers_free()
    return r


def plan(im, lim):
    """(where the small copy goes, what it's made from: a file's path or the packed bytes) or None if it can't be."""
    if im.source != "FILE" or im.is_dirty:
        return None
    path = bpy.path.abspath(im.filepath_raw)
    if im.packed_file:
        src = im.packed_file.data
        n = len(src)
        h = hashlib.sha1(src[:65536])
        h.update(src[n // 2:n // 2 + 65536])
        h.update(src[-65536:] + str(n).encode())
        key = "p" + h.hexdigest()[:19]
    elif os.path.isfile(path):
        st = os.stat(path)
        src, key = path, hashlib.sha1(f"{os.path.abspath(path)} {st.st_size} {st.st_mtime_ns}".encode()).hexdigest()[:20]
    else:
        return None
    stem = re.sub(r"[^\w.-]", "_", os.path.splitext(os.path.basename(im.filepath_raw.replace("\\", "/")) or im.name)[0])
    # alpha that isn't see-through but something else (a wall's advert mask, a road's gloss): the colour under it counts even where it's 0
    straight = "s" if im.alpha_mode == "CHANNEL_PACKED" or re.search(r"_albr(__|\.|$)", stem, re.I) else ""
    return os.path.join(TEX_DIR, f"{key}_{lim}h{straight}", stem + ".png"), src, os.path.splitext(im.filepath_raw)[1].lower()


def make(dst, src, ext, lim):
    """Writes the small copy (8 bits a channel, at most lim px). Runs on many cores at once: nothing of Blender's in here."""
    import OpenImageIO as oiio
    if os.path.exists(dst):
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    raw = None
    if not isinstance(src, str):
        raw = os.path.join(os.path.dirname(dst), "raw" + (ext or (".jpg" if src[:2] == b"\xff\xd8" else ".png")))
        with open(raw, "wb") as f:
            f.write(src)
        src = raw
    try:
        if os.path.dirname(dst).endswith("hs"):
            keep = oiio.ImageSpec()
            keep.attribute("oiio:UnassociatedAlpha", 1)
            buf = oiio.ImageBuf(src, 0, 0, keep)
        else:
            buf = oiio.ImageBuf(src)
        sp = buf.spec()
        if buf.has_error or not sp.width:
            return False
        k = min(1.0, lim / max(sp.width, sp.height))
        if k < 1:
            # (a PNG's see-through parts don't darken what's beside them: the reader weighs colours by alpha itself)
            buf = oiio.ImageBufAlgo.resize(buf, filtername="triangle", roi=oiio.ROI(0, max(1, int(sp.width * k)), 0, max(1, int(sp.height * k)), 0, 1, 0, sp.nchannels), nthreads=1)
        buf.set_write_format(oiio.UINT8)
        if buf.spec().nchannels in (3, 4):                     # grey all over: one channel, a quarter of the memory
            a = buf.get_pixels(oiio.UINT8)
            if (a[::7, ::7, 0] == a[::7, ::7, 1]).all() and (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all() \
                    and (a.shape[2] == 3 or (a[..., 3] == 255).all()):
                buf = oiio.ImageBufAlgo.channels(buf, (0,))
                buf.set_write_format(oiio.UINT8)
        buf.specmod().attribute("png:compressionLevel", 1)
        if not buf.write(dst + ".tmp.png"):
            return False
        os.replace(dst + ".tmp.png", dst)
        return True
    finally:
        if raw:
            os.remove(raw)


def use(im, dst):
    space, alpha = im.colorspace_settings.name, im.alpha_mode
    im.filepath_raw = dst
    if im.packed_file:
        im.unpack(method="REMOVE")
    im.reload()
    im.colorspace_settings.name, im.alpha_mode = space, alpha
    im.buffers_free()


def _tiling(node):
    """(uv map name or None, repeats) of an image node, or None when its coordinates aren't plain UVs."""
    s = node.inputs["Vector"]
    k = 1.0
    for _ in range(8):
        if not s.is_linked:
            return None, k
        n = s.links[0].from_node
        if n.type == "UVMAP":
            return n.uv_map, k
        if n.type == "TEX_COORD":
            return (None, k) if s.links[0].from_socket.name == "UV" else None
        if n.type == "ATTRIBUTE":
            return n.attribute_name, k
        if n.type == "MAPPING":
            if not n.inputs["Scale"].is_linked:
                v = n.inputs["Scale"].default_value
                k *= max(1e-3, min(abs(v[0]), abs(v[1])))
            s = n.inputs["Vector"]
        elif n.type == "VECT_MATH" and n.operation in ("SCALE", "MULTIPLY"):
            if n.operation == "SCALE":
                k *= max(1e-3, abs(n.inputs["Scale"].default_value)) if not n.inputs["Scale"].is_linked else 1.0
            elif not n.inputs[1].is_linked:
                v = n.inputs[1].default_value
                k *= max(1e-3, min(abs(v[0]), abs(v[1])))
            s = n.inputs[0]
        elif n.type == "VECT_MATH":
            s = n.inputs[0]
        else:
            return None
    return None


_COVER = {}
_MESH = [None, None]


def _mesh_arrays(me):
    if _MESH[0] != me.name:
        n = len(me.polygons)
        mi, ls = np.empty(n, np.int32), np.empty(n, np.int32)
        lv, co = np.empty(len(me.loops), np.int32), np.empty(3 * len(me.vertices), np.float32)
        me.polygons.foreach_get("material_index", mi)
        me.polygons.foreach_get("loop_start", ls)
        me.loops.foreach_get("vertex_index", lv)
        me.vertices.foreach_get("co", co)
        _MESH[:] = [me.name, (mi, ls, lv, co.reshape(-1, 3), {})]
    return _MESH[1]


def metres_per_repeat(me, mat_i, uv, scale):
    """How many metres one repeat of the picture covers on that material's faces (the stretched ones count: 85% are finer)."""
    key = (me.name, mat_i, uv)
    if key not in _COVER:
        _COVER[key] = None
        layer = (me.uv_layers.get(uv) if uv else None) or me.uv_layers.active or (me.uv_layers[0] if me.uv_layers else None)
        np_ = len(me.polygons)
        if layer is not None and np_:
            mi, ls, lv, co, uvs = _mesh_arrays(me)
            f = np.flatnonzero(mi == mat_i)
            if len(f) > 4000:
                f = f[np.linspace(0, len(f) - 1, 4000).astype(int)]
            if len(f):
                if layer.name not in uvs:
                    uvs[layer.name] = np.empty(2 * len(me.loops), np.float32)
                    layer.data.foreach_get("uv", uvs[layer.name])
                l = ls[f][:, None] + np.arange(3)
                p, q = co[lv[l]], uvs[layer.name].reshape(-1, 2)[l]
                a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
                e, g = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
                b = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0])
                ok = (a > 1e-9) & (b > 1e-10)
                if ok.any():
                    r, w = np.sqrt(a[ok] / b[ok]), a[ok]
                    o = np.argsort(r)
                    c = np.cumsum(w[o])
                    _COVER[key] = float(r[o][np.searchsorted(c, 0.85 * c[-1])])
    v = _COVER[key]
    return None if v is None else v * scale


def views(scene, frames):
    """Per frame: camera matrix, its place, pixels a metre at 1 m, half field of view tangents."""
    cam, r = scene.camera, scene.render
    w, h = r.resolution_x * r.resolution_percentage / 100, r.resolution_y * r.resolution_percentage / 100
    out = []
    for f in frames:
        scene.frame_set(f)
        t = max(math.tan(cam.data.angle_x / 2), math.tan(cam.data.angle / 2)) if w >= h else math.tan(cam.data.angle_y / 2)
        half = max(w, h) / 2
        out.append((np.array(cam.matrix_world.inverted()), np.array(cam.matrix_world.translation), half / t, t * w / max(w, h), t * h / max(w, h)))
    return out


def fit(scene, n, budget=None):
    """Shrinks what's bigger than the shot can show. -> (pictures shrunk, MB before, MB after)"""
    frames = sorted(set(np.linspace(1, n, min(n, max(12, min(60, n // 5)))).astype(int).tolist()))
    top = {}

    def root(o):
        if o.name not in top:
            top[o.name] = o.name if o.parent is None else root(o.parent)
        return top[o.name]
    obs = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons) and o.material_slots and o.users_collection
           and (not o.hide_render or (o.animation_data and o.animation_data.action))]
    movers = {}
    for o in obs:
        r = bpy.data.objects[root(o)]
        if r.animation_data and r.animation_data.action:
            movers[r.name] = []
    box = {}
    scene.frame_set(1)
    inv = {r: bpy.data.objects[r].matrix_world.inverted() for r in movers}
    for o in obs:
        m = inv[root(o)] @ o.matrix_world if root(o) in movers else o.matrix_world
        b = np.array([tuple(m @ Vector(c)) for c in o.bound_box])
        box[o.name] = (b.min(0), b.max(0))
    V = []
    for f, v in zip(frames, views(scene, frames)):
        V.append(v)
        scene.frame_set(f)                               # (views() has been through them all: the cars stood at the last one)
        for r in movers:
            movers[r].append(np.array(bpy.data.objects[r].matrix_world))
    scene.frame_set(1)
    # the most pixels a metre of each object gets, over the shot
    C = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], float)
    best = {}
    groups = {}
    for o in obs:
        groups.setdefault(root(o) if root(o) in movers else None, []).append(o.name)
    for r, names in groups.items():
        lo, hi = np.array([box[k][0] for k in names]), np.array([box[k][1] for k in names])
        pts = lo[:, None] + (hi - lo)[:, None] * C
        px = np.zeros(len(names))
        for i, (M, at, k, tx, ty) in enumerate(V):
            if r is None:
                W, eye = M, at
            else:
                R = movers[r][i]
                W, eye = M @ R, np.linalg.inv(R)[:3, :3] @ at + np.linalg.inv(R)[:3, 3]
            d = np.linalg.norm(np.maximum(0, np.maximum(lo - eye, eye - hi)), axis=1)
            q = pts @ W[:3, :3].T + W[:3, 3]
            z = -q[..., 2]
            out = (z < 0).all(1) | (q[..., 0] > z * tx * 1.05 + 0.5).all(1) | (q[..., 0] < -z * tx * 1.05 - 0.5).all(1) \
                | (q[..., 1] > z * ty * 1.05 + 0.5).all(1) | (q[..., 1] < -z * ty * 1.05 - 0.5).all(1)
            # out of the picture it can still be seen in paint and glass: a quarter is plenty
            px = np.maximum(px, k / np.maximum(d, 0.4) * np.where(out, 0.25, 1.0))
        for i, k_ in enumerate(names):                   # a whole wood in one mesh: the nearest tree counts, not the box round it
            far = bpy.data.objects[k_].get("lmu_near_m")
            if far:
                px[i] = max(v[2] for v in V) / max(far, 1.0)
        best.update(zip(names, px))
    need, front = {}, set()
    # as seen from 12 m, or as big in the picture as that: a long lens brings a car 100 m away just as close
    near_px = min(max(v[2] for v in V) / 12.0, 110.0)
    for o in obs:
        for i, s in enumerate(o.material_slots):
            m = s.material
            if not m or not m.node_tree:
                continue
            for nd in m.node_tree.nodes:
                if nd.type != "TEX_IMAGE" or not nd.image or nd.image.source != "FILE":
                    continue
                t = _tiling(nd)
                cover = metres_per_repeat(o.data, i, t[0], 1.0 / t[1]) if t else None
                if cover is None:
                    cover = 4.0                    # placed some other way (triplanar, projected): a guess on the big side
                else:
                    cover *= max(o.matrix_world.to_scale())
                need[nd.image.name] = max(need.get(nd.image.name, 0.0), best[o.name] * cover * SHARP)
                if root(o) in movers and best[o.name] > near_px:
                    front.add(nd.image.name)
    # how big each one stays; when all of them together don't fit the card next to the shapes, all get a little smaller,
    # the ones that carry no colour (bumps, gloss, dirt masks) first
    items = []
    for im in bpy.data.images:
        if not im.users or im.source != "FILE" or im.name not in need and not PLANTS.match(im.name):
            continue
        w, h, bits = head(im)
        if not w:
            continue
        px, top = need.get(im.name, 1024.0), 8192
        if PLANTS.match(im.name):
            top = 512 if im.name.lower().startswith("flower") else 1024
        items.append((im, w, h, bits, px, top, im.colorspace_settings.name in PLAIN))

    # paint and stickers of the cars close by: text on them is what looks blurred first, so they never give way
    paint = {im.name for im in bpy.data.images if im.name in front and im.colorspace_settings.name not in PLAIN
             and re.search(r"[/\\\\](Liveries|custom)[/\\\\]", im.filepath_raw)}

    def cap_of(it, k):
        im_, w, h, _bits, px, top, plain = it
        if im_.name in paint:
            return int(min(max(w, h), top, max(64, 2 ** (math.ceil(2 * math.log2(max(1.0, px * 1.5))) / 2)))) // 4 * 4
        if im_.name in front:                                # a car close by: what the eye goes to. The track gives way first
            k = min(1.0, k * 1.9)
        big = min(max(w, h), top)
        want = min(px, 2.0 * big) * k * (0.6 if plain else 1.0)
        if k < 1.0:
            want = min(want, big * k ** 0.5 * (0.7 if plain else 1.0))
        return int(min(big, max(64, 2 ** (math.ceil(2 * math.log2(max(1.0, want))) / 2)))) // 4 * 4

    def total(k):
        return sum(w * h * (cap_of(it, k) / max(w, h)) ** 2 * 4 for it in items for w, h in (it[1:3],)) / 1e6
    k = 1.0
    while budget and total(k) > budget and k > 0.1:
        k *= 0.9
    before, after, todo = 0.0, total(k), []
    for it in items:
        im, w, h, bits, _px, _top, _plain = it
        cap = cap_of(it, k)
        before += w * h * (4 if bits == 8 else 8) / 1e6
        if max(w, h) > cap or bits != 8 or w * h > 500000:
            try:
                p = plan(im, cap)
            except Exception as e:  # noqa: BLE001
                print(f"texture {im.name}: {type(e).__name__} {e}", flush=True)
                p = None
            if p:
                todo.append((im, p[0], p[1], p[2], cap))
    if os.environ.get("LMU_TEX_REPORT"):
        L = sorted(((round(it[1] * it[2] * (cap_of(it, k) / max(it[1:3])) ** 2 * 4 / 1e6), max(it[1:3]), cap_of(it, k), round(it[4]), it[0].name) for it in items), key=lambda x: -x[0])
        print("texture report", len(L), round(k, 2), L[:40], flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        first = {}
        for _im, dst, src, ext, cap in todo:
            if dst not in first:
                first[dst] = ex.submit(make, dst, src, ext, cap)
    shown = sorted({(cap_of(it, k), max(it[1:3])) for it in items if it[0].name in paint}, reverse=True)
    print(f"paint of the {len(paint)} pictures on close cars: {shown[:12]} px (kept, of); the rest at {k:.2f}", flush=True)
    shrunk = 0
    for im, dst, *_ in todo:
        try:
            if first[dst].result():
                use(im, dst)
                shrunk += 1
        except Exception as e:  # noqa: BLE001
            print(f"texture {im.name}: {type(e).__name__} {e}", flush=True)
    return shrunk, before, after
