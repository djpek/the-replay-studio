"""Render an LMU Replay Studio shot in Blender.

    blender -b --factory-startup --python tools/render_blender.py -- <shot.json>

Builds the scene (track model or generated track, car models with animated
wheels/steering, block cars, camera, sun + sky), saves scene.blend next to the
shot so it can be tweaked by hand, renders PNG frames and joins them into an
MP4 with ffmpeg. Prints STUDIO_* lines that the studio reads for progress.

Coordinates in shot.json are Bevy space (Y up, -Z forward); Blender is Z up.
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

import bpy
import numpy as np
import mathutils
from mathutils import Matrix, Quaternion, Vector


_PROGRESS = None
T_START = time.time()


def say(kind, msg=""):
    """Progress line for the studio. Also written to progress.log so the render
    keeps going (and can be followed) even if the studio is closed."""
    line = f"STUDIO_{kind} {msg}"
    if _PROGRESS is not None:
        _PROGRESS.write(line + "\n")
        _PROGRESS.flush()
    try:
        print(line, flush=True)
    except (BrokenPipeError, OSError):
        pass


# ------------------------------------------------------------------ helpers

QC = Quaternion((math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0))  # +90 deg about X


def cv(p):
    """Bevy point -> Blender point."""
    return Vector((p[0], -p[2], p[1]))


def cq(q):
    """Bevy rotation [x,y,z,w] of an object whose own axes are converted too."""
    return Quaternion((q[3], q[0], -q[2], q[1]))


def cs(s):
    return Vector((s[0], s[2], s[1]))


def cam_q(q):
    """Bevy camera rotation -> Blender camera (both look down local -Z, +Y up)."""
    return QC @ Quaternion((q[3], q[0], q[1], q[2]))


def _smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def hand_weight(p, hub, axis, rim):
    """Same rules as the studio (crates/studio/src/hands.rs)."""
    d = p - hub
    along = d.dot(axis)
    radial = (d - axis * along).length
    if along > 0.10 or along < -0.55:
        return 0.0
    back = max(0.0, -along - 0.06)
    w_along = 1.0 - _smooth(0.12, 0.40, back)
    lim = rim + 0.07 + 0.45 * back
    w_rad = 1.0 - _smooth(lim - 0.05, lim + 0.06, radial)
    return max(0.0, min(1.0, w_along * w_rad))


def _lateral(axis):
    # Bevy's Y-up is Blender's Z-up; cv() is a proper rotation so the
    # studio's maths carries over unchanged
    l = Vector((0, 0, 1)).cross(axis)
    return Vector((1, 0, 0)) if l.length_squared < 1e-6 else l.normalized()


def _norm_or(v, alt):
    return v.normalized() if v.length_squared > 1e-12 else alt


def arm_weights(p, hub, axis, rim):
    """Same as hands.rs arm_weights: (hand share, forearm share, side)."""
    total = hand_weight(p, hub, axis, rim)
    d = p - hub
    lat = _lateral(axis)
    x = d.dot(lat)
    side = 1.0 if x >= 0.0 else -1.0
    if total <= 0.001:
        return (0.0, 0.0, side)
    back = max(0.0, -d.dot(axis))
    hand = 1.0 - _smooth(0.06, 0.12, back)
    total *= _smooth(0.03, 0.09, abs(x))
    return (total * hand, total * (1.0 - hand), side)


def _wrist_elbow(hub, axis, rim, side):
    lat = _lateral(axis) * side
    up = _norm_or(axis.cross(_lateral(axis)), Vector((0, 0, 1)))
    wrist = hub + lat * rim - axis * 0.05
    return wrist, wrist - axis * 0.30 + lat * 0.10 - up * 0.10


def arm_deform(p, w, hub, axis, rim, angle):
    """Same as hands.rs arm_deform: where a rest point goes at wheel `angle`."""
    wh, wf, side = w
    turn = Quaternion(axis, max(-1.75, min(1.75, angle)))
    hand_p = hub + turn @ (p - hub)
    w0, e = _wrist_elbow(hub, axis, rim, side)
    w1 = hub + turn @ (w0 - hub)
    lat = _lateral(axis)
    up = _norm_or(axis.cross(lat), Vector((0, 0, 1)))
    disp = w1 - w0
    rise = max(disp.dot(up), 0.0)
    e1 = e + disp * 0.72 + lat * side * rise * 0.25 - axis * rise * 0.15
    d0 = _norm_or(w0 - e, axis)
    aim = d0.rotation_difference(_norm_or(w1 - e1, axis))
    l0 = max((w0 - e).length, 1e-3)
    stretch = (w1 - e1).length / l0
    rel = p - e
    t = max(0.0, min(1.0, rel.dot(d0) / l0))
    k = max(0.85, min(1.2, 1.0 + (stretch - 1.0) * t))
    fore_p = e1 + (aim @ rel) * k
    wf = wf * _smooth(0.08, 0.45, t)
    total = wh + wf
    near_elbow = 1.0 - _smooth(0.06, 0.24, (p - e).length)
    outboard = _smooth(rim * 0.55, rim * 0.85, (p - hub).dot(lat) * side)
    shift = (e1 - e) * (near_elbow * outboard * (1.0 - min(total, 1.0)))
    if total <= 0.001:
        return p + shift
    mixed = fore_p.lerp(hand_p, wh / total)
    return p.lerp(mixed, min(total, 1.0)) + shift


def _smooth_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def arm_bake(rest, hub, axis, rim, angles):
    """arm_weights() and arm_deform() for all of a driver's points at once -> (which points move, how many follow the wheel,
    their places at each wheel angle)."""
    P, H, A = np.array(rest, np.float64), np.array(hub, np.float64), np.array(axis, np.float64)
    lat_v = _lateral(axis)
    lat, up = np.array(lat_v), np.array(_norm_or(axis.cross(lat_v), Vector((0, 0, 1))))
    d = P - H
    along = d @ A
    radial = np.linalg.norm(d - along[:, None] * A, axis=1)
    back = np.maximum(0.0, -along - 0.06)
    lim = rim + 0.07 + 0.45 * back
    t = np.clip((radial - (lim - 0.05)) / 0.11, 0.0, 1.0)
    total = np.clip((1.0 - _smooth_np(0.12, 0.40, back)) * (1.0 - t * t * (3 - 2 * t)), 0.0, 1.0)
    total[(along > 0.10) | (along < -0.55)] = 0.0
    x = d @ lat
    side = np.where(x >= 0.0, 1.0, -1.0)
    hand = 1.0 - _smooth_np(0.06, 0.12, np.maximum(0.0, -along))
    k = np.where(total <= 0.001, 0.0, total * _smooth_np(0.03, 0.09, np.abs(x)))
    wh, wf0 = k * hand, k * (1.0 - hand)
    elbows = [np.array(_wrist_elbow(hub, axis, rim, sd)[1]) for sd in (1.0, -1.0)]
    idx = np.flatnonzero((wh + wf0 > 0.001) | (np.min([np.linalg.norm(P - e, axis=1) for e in elbows], axis=0) < 0.25))
    out = []
    for a in angles:
        turn = Quaternion(axis, max(-1.75, min(1.75, a)))
        R = np.array(turn.to_matrix())
        res = np.empty((len(idx), 3))
        for sd in (1.0, -1.0):
            m = np.flatnonzero(side[idx] == sd)
            if not len(m):
                continue
            q, h_, f_ = P[idx[m]], wh[idx[m]], wf0[idx[m]]
            hand_p = H + (q - H) @ R.T
            w0, e = _wrist_elbow(hub, axis, rim, sd)
            w1 = hub + turn @ (w0 - hub)
            disp = w1 - w0
            rise = max(disp.dot(Vector(up)), 0.0)
            e1 = e + disp * 0.72 + lat_v * sd * rise * 0.25 - axis * rise * 0.15
            d0 = _norm_or(w0 - e, axis)
            aim = np.array(d0.rotation_difference(_norm_or(w1 - e1, axis)).to_matrix())
            l0 = max((w0 - e).length, 1e-3)
            stretch = (w1 - e1).length / l0
            rel = q - np.array(e)
            t = np.clip(rel @ np.array(d0) / l0, 0.0, 1.0)
            ks = np.clip(1.0 + (stretch - 1.0) * t, 0.85, 1.2)
            fore_p = np.array(e1) + (rel @ aim.T) * ks[:, None]
            wf = f_ * _smooth_np(0.08, 0.45, t)
            tot = h_ + wf
            near_elbow = 1.0 - _smooth_np(0.06, 0.24, np.linalg.norm(rel, axis=1))
            outboard = _smooth_np(rim * 0.55, rim * 0.85, (q - H) @ lat * sd)
            shift = np.array(e1 - e) * (near_elbow * outboard * (1.0 - np.minimum(tot, 1.0)))[:, None]
            share = np.divide(h_, tot, out=np.zeros_like(tot), where=tot > 0.001)[:, None]
            mixed = fore_p + (hand_p - fore_p) * share
            res[m] = q + (mixed - q) * np.where(tot > 0.001, np.minimum(tot, 1.0), 0.0)[:, None] + shift
        out.append(res)
    return idx, int((wh + wf0 > 0.01).sum()), out


def world_of(o, stop=None):
    """Where an object stands by its parents' own settings (up to `stop`, in whose space the answer is then). matrix_world is
    only right after Blender has gone through the whole scene again: a quarter of a second each time on a full grid."""
    m = o.matrix_basis.copy()
    while o.parent is not None and o != stop:
        m = o.matrix_parent_inverse @ m
        o = o.parent
        if o == stop:
            return m
        m = o.matrix_basis @ m
    return m


def rig_head(root, mapping, head, frames):
    """Parent the helmet to an empty at the neck and keyframe the empty with
    the studio's head pose (offset + rotation, car space)."""
    helmets = [o for o in mapping.values() if hasattr(o, "name") and "HELMET" in o.name.upper()]
    tops = [o for o in helmets if o.parent not in helmets]
    if not tops:
        return
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for o in helmets:
        if o.type != "MESH":
            continue
        m = world_of(o, root)
        for c in o.bound_box:
            p = m @ Vector(c)
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    if lo.x > hi.x:
        return
    c = (lo + hi) * 0.5
    # Bevy (x, y up, z fwd) -> Blender (x, -z, y): "behind" is +Y in Blender
    pivot = Vector((c.x, c.y + 0.03, max(hi.z - 0.28, lo.z)))
    neck = bpy.data.objects.new("lmu_neck", None)
    for coll in root.users_collection:
        coll.objects.link(neck)
    neck.parent = root
    neck.matrix_parent_inverse.identity()
    neck.location = pivot
    neck.rotation_mode = "QUATERNION"
    for o in tops:
        at = world_of(o, root)
        o.parent = neck
        o.matrix_parent_inverse = Matrix.Translation(pivot).inverted()
        o.matrix_basis = at
    locs = [[], [], []]
    rots = [[], [], [], []]
    for h in head:
        off = cv(h[0:3])
        q = Quaternion((h[6], h[3], -h[5], h[4]))
        for i in range(3):
            locs[i].append(pivot[i] + off[i])
        for i in range(4):
            rots[i].append(q[i])
    animate(neck, "location", locs, frames)
    animate(neck, "rotation_quaternion", rots, frames)
    print(f"head: {len(tops)} helmet object(s) move with the driver's head", flush=True)


HAND_ANGLES = [-1.75, -1.3, -0.9, -0.55, -0.25, 0.25, 0.55, 0.9, 1.3, 1.75]


def rig_hands(scene, root, mapping, hands, frames):
    """The driver's arms follow the steering wheel with the studio's arm model
    (hands turn with the rim, elbows follow, the bend is at the wrist). The
    deformation isn't a rigid bone, so it is baked into shape keys at a set of
    wheel angles and the keys are blended per frame (piecewise linear)."""
    drivers = [mapping.get(n) for n in hands.get("driver", [])]
    drivers = [o for o in drivers if o is not None and o.type == "MESH"]
    if not drivers:
        return
    hub = cv(hands["hub"])
    axis = cv(hands["axis"]).normalized()
    rim = float(hands.get("rim", 0.16))
    steer = [float(a) for a in (hands.get("steer") or [])]
    if not steer:
        return
    lo, hi = min(steer), max(steer)
    # only bake the angles this shot actually reaches (plus neighbours)
    angles = [a for i, a in enumerate(HAND_ANGLES)
              if (i + 1 < len(HAND_ANGLES) and HAND_ANGLES[i + 1] > lo) and (i == 0 or HAND_ANGLES[i - 1] < hi)]
    moved = 0
    for o in drivers:
        rel = world_of(o, root)
        inv = rel.inverted()
        me = o.data
        if me.users > 1:
            o.data = me = me.copy()
        rest = np.empty(3 * len(me.vertices), dtype=np.float32)
        me.vertices.foreach_get("co", rest)
        M, I = np.array(rel), np.array(inv)
        idx, follow, places = arm_bake(rest.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], hub, axis, rim, angles)
        moved += follow
        if o.data.shape_keys is None:
            o.shape_key_add(name="Basis", from_mix=False)
        for a, place in zip(angles, places):
            sk = o.shape_key_add(name=f"steer_{a:+.2f}", from_mix=False)
            # all points at once: setting them one by one made Blender flag the
            # whole scene as changed for each vertex (4 s a car)
            co = np.empty(len(rest), dtype=np.float32)
            sk.data.foreach_get("co", co)
            co.reshape(-1, 3)[idx] = place @ I[:3, :3].T + I[:3, 3]
            sk.data.foreach_set("co", co)
            sk.slider_min = 0.0
            sk.slider_max = 1.0
        # per frame: tent weights between the two neighbouring baked angles
        keys = o.data.shape_keys
        grid = [0.0] + angles
        grid = sorted(grid)
        chans = {a: [] for a in angles}
        for s in steer:
            s = max(grid[0], min(grid[-1], s))
            for a in angles:
                chans[a].append(0.0)
            for j in range(len(grid) - 1):
                a0, a1 = grid[j], grid[j + 1]
                if a0 <= s <= a1:
                    f = (s - a0) / (a1 - a0) if a1 > a0 else 0.0
                    if a0 != 0.0:
                        chans[a0][-1] = 1.0 - f
                    if a1 != 0.0:
                        chans[a1][-1] = f
                    break
        for a in angles:
            kb = keys.key_blocks[f"steer_{a:+.2f}"]
            animate(keys, f'key_blocks["{kb.name}"].value', [chans[a]], frames)
    print(f"hands: {moved} driver vertices follow the wheel ({len(angles)} baked angles)", flush=True)


def base_name(name):
    return re.sub(r"\.\d{3}$", "", name)


INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}


def animate(id_data, data_path, channels, frames, interp="LINEAR"):
    """Fast keyframing: one fcurve per channel, filled with foreach_set."""
    ad = id_data.animation_data or id_data.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{id_data.name}_act")
    act = ad.action
    if hasattr(act, "fcurves"):
        curves = act.fcurves  # Blender < 4.4
    else:
        # Blender 4.4+/5.x layered actions: curves live in a slot's channelbag
        if ad.action_slot is None:
            slot = act.slots.new(id_type=id_data.id_type, name=id_data.name)
            ad.action_slot = slot
        if not act.layers:
            act.layers.new("Layer").strips.new(type="KEYFRAME")
        strip = act.layers[0].strips[0]
        curves = (strip.channelbag(ad.action_slot) or strip.channelbags.new(ad.action_slot)).fcurves
    n = len(frames)
    for idx, vals in enumerate(channels):
        old = curves.find(data_path, index=idx)
        if old is not None:
            curves.remove(old)
        fc = curves.new(data_path, index=idx)
        fc.keyframe_points.add(n)
        co = np.empty(2 * n, dtype=np.float32)
        co[0::2] = frames
        co[1::2] = vals
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [INTERP[interp]] * n)
        fc.update()


def continuous_quats(quats):
    """Flip signs so consecutive quaternions don't take the long way round."""
    out = []
    prev = None
    for q in quats:
        if prev is not None and prev.dot(q) < 0:
            q = -q
        out.append(q)
        prev = q
    return out


def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return new


def descends(obj, root):
    p = obj.parent
    while p is not None:
        if p == root:
            return True
        p = p.parent
    return False


def child_map():
    """parent name -> children. (obj.children goes through every object of the file each time it's asked.)"""
    kids = {}
    for o in bpy.data.objects:
        p = o.parent
        if p is not None:
            kids.setdefault(p.name, []).append(o)
    return kids


def descendants(obj, kids=None):
    kids = child_map() if kids is None else kids
    out = [obj]
    for c in kids.get(obj.name, ()):
        out.extend(descendants(c, kids))
    return out


SEE_THROUGH = ["glass", "window", "screen", "light", "lamp", "lens", "visor", "windshield", "transp"]
ROAD = ["asph", "apsh", "road", "pit", "conc", "curb", "kerb", "track", "tarmac", "sand", "gravel", "grass", "grs", "ground", "terrain"]
OVERLAY = ["marble", "groove", "decal", "skid", "rubber", "dirt", "shadow", "starts", "logo", "spons", "paint"]


# ------------------------------------------------------------------ compat
# Works on Blender 4.0 (legacy EEVEE) and 4.2+/5.x (EEVEE Next): material
# blend modes and the colour-mix node changed between them.

def set_blend(mat, mode):
    """mode: OPAQUE | CLIP | BLEND"""
    try:
        mat.blend_method = mode
    except (AttributeError, TypeError):
        pass
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED" if mode == "BLEND" else "DITHERED"
    try:
        mat.shadow_method = {"BLEND": "NONE", "CLIP": "CLIP"}.get(mode, "OPAQUE")
    except (AttributeError, TypeError):
        pass
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = mode != "OPAQUE"


def blend_mode(mat):
    bm = getattr(mat, "blend_method", None)
    if bm in ("BLEND", "HASHED"):
        return "BLEND"
    if bm == "CLIP":
        return "CLIP"
    if getattr(mat, "surface_render_method", "") == "BLENDED":
        return "BLEND"
    return "OPAQUE"


def mix_rgb(nt, blend, fac):
    """Colour mix node; returns (node, input A, input B, output)."""
    try:
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend
        m.inputs[0].default_value = fac
        a = next(i for i in m.inputs if i.name == "A" and i.type == "RGBA")
        b = next(i for i in m.inputs if i.name == "B" and i.type == "RGBA")
        out = next(o for o in m.outputs if o.name == "Result" and o.type == "RGBA")
        return m, a, b, out
    except Exception:  # noqa: BLE001
        m = nt.nodes.new("ShaderNodeMixRGB")
        m.blend_type = blend
        m.inputs["Fac"].default_value = fac
        return m, m.inputs[1], m.inputs[2], m.outputs["Color"]


def principled(mat):
    if not mat or not mat.use_nodes:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def cutout(mat, bsdf, threshold=0.5):
    """Hard alpha (no x-ray / no soft edges) in both EEVEE and Cycles."""
    nt = mat.node_tree
    link = next((l for l in nt.links if l.to_socket == bsdf.inputs["Alpha"]), None)
    if link is None or link.from_node.type == "MATH":
        return
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = "GREATER_THAN"
    m.inputs[1].default_value = threshold
    nt.links.new(link.from_socket, m.inputs[0])
    nt.links.new(m.outputs[0], bsdf.inputs["Alpha"])
    set_blend(mat, "CLIP")


def fix_car_materials(objs):
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            bsdf = principled(mat)
            if bsdf is None:
                continue
            if blend_mode(mat) == "BLEND" and not any(k in mat.name.lower() for k in SEE_THROUGH):
                cutout(mat, bsdf)
            # converted models often default to fully metallic: grey mirrors
            lname = mat.name.lower()
            mt = bsdf.inputs["Metallic"]
            if (not mt.is_linked and mt.default_value > 0.5
                    and not any(k in lname for k in ("chrome", "metal", "rim", "disc", "exhaust", "echap", "alu"))):
                mt.default_value = 0.0


def car_paint(objs):
    """Give opaque body materials a clear-coat paint finish so dark liveries
    still pick up sky reflections instead of reading as flat black."""
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            b = principled(mat)
            if b is None or blend_mode(mat) != "OPAQUE":
                continue
            name = mat.name.lower()
            if any(k in name for k in ("tire", "tyre", "rubber", "glass", "light", "carbon", "interior", "seat")):
                continue
            if b.inputs["Roughness"].is_linked or b.inputs["Metallic"].is_linked:
                continue
            b.inputs["Roughness"].default_value = 0.28
            for key in ("Coat Weight", "Clearcoat"):
                if key in b.inputs:
                    b.inputs[key].default_value = 1.0
            for key in ("Coat Roughness", "Clearcoat Roughness"):
                if key in b.inputs:
                    b.inputs[key].default_value = 0.04


def brighten_world(scene):
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Strength"].default_value = 0.9


ALBR = re.compile(r"_albr(?:_|\.|$)", re.I)       # LMU: albedo + ROUGHNESS in alpha
ALBA = re.compile(r"_alba?(?:_|\.|$)", re.I)      # LMU: albedo (+ transparency in alpha for _Alba)


def fix_albr_alpha(objs):
    """LMU textures named *_Albr carry roughness in their alpha, not
    transparency (*_Alba is the one with real alpha). The track conversion
    wired every albedo's alpha into transparency, so sign boards, tyre-wall
    covers, pit signs and painted logos rendered see-through. Here: an _Albr
    alpha drives roughness instead, and the surface is opaque. A material
    whose colour comes from an _Albr layer while a plain albedo (the first
    stage, e.g. the advert sheet on ground sign boards) sits unused gets that
    albedo for its colour."""
    seen, fixed, swapped = set(), 0, 0
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            nt = m.node_tree
            bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs is None:
                continue
            def img_of(sock):
                if not sock.links:
                    return None
                n = sock.links[0].from_node
                return n if n.type == "TEX_IMAGE" and n.image else None
            bc = img_of(bs.inputs["Base Color"])
            if bc is not None and ALBR.search(bc.image.name):
                plain = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n is not bc
                         and ALBA.search(n.image.name) and not ALBR.search(n.image.name)
                         and not n.outputs["Color"].links]
                if plain:
                    nt.links.new(plain[0].outputs["Color"], bs.inputs["Base Color"])
                    swapped += 1
            # an _Albr colour with nothing on roughness (Spa's rock wall: a flat
            # 0.5 that glinted in the sun as the camera panned): its alpha is the roughness
            if bc is not None and ALBR.search(bc.image.name) and not bs.inputs["Roughness"].links \
                    and not bs.inputs["Alpha"].links:
                nt.links.new(bc.outputs["Alpha"], bs.inputs["Roughness"])
                rough_linked = globals().setdefault("_ALBR_ROUGH", [0])
                rough_linked[0] += 1
            al = img_of(bs.inputs["Alpha"])
            if al is not None and ALBR.search(al.image.name):
                nt.links.remove(bs.inputs["Alpha"].links[0])
                bs.inputs["Alpha"].default_value = 1.0
                if not bs.inputs["Roughness"].links:
                    nt.links.new(al.outputs["Alpha"], bs.inputs["Roughness"])
                try:
                    m.blend_method = "OPAQUE"
                except Exception:  # noqa: BLE001
                    pass
                fixed += 1
    print(f"_Albr alpha: {fixed} materials made opaque (alpha -> roughness), {swapped} given their plain albedo, "
          f"{globals().get('_ALBR_ROUGH', [0])[0]} given their roughness", flush=True)


def _places():
    """tools/places.py: where the extracted game files are on this PC."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import places
    sys.path.pop(0)
    return places


_TEX_INDEX = [None]


def _texture_index():
    """models/lmu/texture_index.json (tools/texture_index.py): every LMU
    texture extracted on this PC by family name -> {kind: path}."""
    if _TEX_INDEX[0] is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "texture_index.json")
        try:
            _TEX_INDEX[0] = _places().load(p)
        except Exception:  # noqa: BLE001
            _TEX_INDEX[0] = {}
    return _TEX_INDEX[0]


PROP_ALIASES = {
    "cmwladvertled": ("advertisementsled", "advertisements_led"),    # LED screens on the overhead gantries
    "cmwladvertpanel": ("advertisementswec",),
    "fences_typea_chroma": ("fences_a2",),                            # Watkins Glen's catch fences: chain link and cables on one sheet
    "fences_typeb_chroma": ("fences_a2",),
}
LED_MATERIALS = ("cmwladvertled",)
SEE_THROUGH = re.compile(r"^FENCES?_(?!POLES)", re.I)


def _prop_family(name, idx):
    """The texture family for a material name: exact, or a close variant
    (TSO_OVERHEADS -> tso_overheads_spa, JUMBOSCREENS -> jumboscreen), and
    only one that has a colour map."""
    m = base_name(name).lower()
    # glTF splits a model's materials as <Model>_material_<n> (Bld_House_001_material_1)
    m = re.sub(r"_material_?\d*$", "", m)
    has_alb = lambda f: any(k in idx[f] for k in ("alb", "alba", "albr"))
    # materials whose texture is named differently in the game's packs
    for f in PROP_ALIASES.get(m, ()):
        if f in idx and has_alb(f):
            return f
    if m in idx and has_alb(m):
        return m
    if m.startswith("gstand"):                                      # every track has its own grandstands: another one's come with its banners
        return None
    c = [f for f in idx if (f.startswith(m + "_") or f == m.rstrip("s") or f + "s" == m
                            or (m.startswith(f) and len(f) >= 6 and len(m) - len(f) <= 6)) and has_alb(f)]
    if not c and len(m) >= 12:
        # names cut at 24 characters (GSTAND_RALLYCROSS_PLASTI -> ..._plastic)
        c = [f for f in idx if f.startswith(m) and has_alb(f)]
    return min(c, key=len) if c else None


def _img_file_size(path):
    """(w, h) from a PNG or DDS header without loading it."""
    import struct
    try:
        with open(path, "rb") as f:
            b = f.read(32)
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack_from(">II", b, 16)
        if b[:4] == b"DDS ":
            h, w = struct.unpack_from("<II", b, 12)
            return w, h
    except OSError:
        pass
    return None


TEX_NAME_RE = re.compile(r"^(.*?)_(albr|alba|alb)(?:__[0-9a-f]{6,})?(?:\.\d{3})?(?:\.(?:png|dds|jpg|tga))?$", re.I)


def upgrade_track_textures(objs):
    """The '.lite' track builds carry their textures shrunk (the road at
    1024x256). Swap each colour map for the full-size one of the same name
    from the LMU textures extracted on this PC (texture_index.json; BC7 DDS
    through the PNG cache of tools/dds_cache.py). Only same aspect ratio, so
    the UV layout is the same; only bigger; capped at LMU_TEX_UPGRADE_MAX
    (4096). fit_to_vram still shrinks far textures for the GPU afterwards.
    LMU_TEX_UPGRADE=0 turns it off."""
    if os.environ.get("LMU_TEX_UPGRADE") == "0":
        return
    idx = _texture_index()
    if not idx:
        return
    cap = int(os.environ.get("LMU_TEX_UPGRADE_MAX", "4096"))
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "tex_cache")
    imgs = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if m and m.use_nodes:
                for n in m.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        imgs.add(n.image)
    done, mp = 0, 0.0
    for img in imgs:
        nm = os.path.basename(img.filepath or img.name) or img.name
        mt = TEX_NAME_RE.match(nm)
        if not mt or not img.size[0]:
            continue
        fam, kind = mt.group(1).lower(), mt.group(2).lower()
        path = (idx.get(fam) or {}).get(kind)
        if not path:
            continue
        if path.lower().endswith(".dds"):
            png = os.path.join(cache, os.path.splitext(os.path.basename(path))[0] + ".png")
            if not os.path.exists(png):
                continue
            path = png
        wh = _img_file_size(path)
        if not wh:
            continue
        w, h = wh
        cw, ch = img.size
        if w <= cw or max(w, h) > cap or abs(w / h - cw / ch) > 0.01:
            continue
        try:
            new = bpy.data.images.load(path, check_existing=True)
        except Exception:  # noqa: BLE001
            continue
        if not new.size[0]:
            continue
        new.colorspace_settings.name = img.colorspace_settings.name
        new.alpha_mode = img.alpha_mode
        img.user_remap(new)
        done += 1
        mp += (w * h - cw * ch) / 1e6
    print(f"track textures: {done} swapped for full-size versions (+{mp:.0f} Mpx)", flush=True)


_MEANS = {}


def _img_mean(img):
    """Mean RGB of an image (sampled), for normalising detail layers. (Reading a picture's pixels takes long: once is enough.)"""
    key = (img.name, img.filepath, tuple(img.size))
    if key not in _MEANS:
        _MEANS[key] = _img_mean_(img)
    return _MEANS[key]


def _img_mean_(img):
    try:
        n = img.size[0] * img.size[1]
        if not n:
            return None
        px = np.empty(n * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(-1, img.channels)[::97, :3]
        return px.mean(0)
    except Exception:  # noqa: BLE001
        return None


def relayer_ground(objs):
    """LMU's road and terrain shaders stack several texture layers; the
    export wires only the first, so the track, run-off and grass come out as
    one flat colour. Rebuild the stack from the game's own layers:
      roads / run-off: base strip x aggregate grain (ova / ov, world-tiled,
        normalised so the colour stays), darkened by the rubber/wear masks
        (bwm, Gr), roughness from the base map's alpha;
      grass: the four grass layers blended by the variation mask (Mx) plus a
        slow world-space variation so big areas aren't one tone;
      gravel: the stone overlay over the base strip.
    LMU_GROUND_LAYERS=0 turns it off."""
    if os.environ.get("LMU_GROUND_LAYERS") == "0":
        return
    seen, n_road, n_grass, n_grvl = set(), 0, 0, 0
    tile = float(os.environ.get("LMU_GROUND_TILE_M", "3.0"))
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            nt = m.node_tree
            bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs is None or not bs.inputs["Base Color"].is_linked:
                continue
            base = bs.inputs["Base Color"].links[0].from_node
            if base.type != "TEX_IMAGE" or not base.image:
                continue
            tex = {n.image.name.lower(): n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n.image.size[0]}

            def find(*keys):
                for k, n in tex.items():
                    if any(x in k for x in keys):
                        return n
                return None
            N, L = nt.nodes.new, nt.links.new
            bname = base.image.name.lower()

            def world_uv(scale):
                g = N("ShaderNodeNewGeometry")
                vm = N("ShaderNodeVectorMath")
                vm.operation = "SCALE"
                L(g.outputs["Position"], vm.inputs[0])
                vm.inputs["Scale"].default_value = 1.0 / scale
                return vm.outputs[0]

            def mult(col_socket, fac_socket_or_val, strength=1.0):
                mx = N("ShaderNodeMix")
                mx.data_type = "RGBA"
                mx.blend_type = "MULTIPLY"
                mx.inputs["Factor"].default_value = strength
                L(col_socket, mx.inputs[6])
                if isinstance(fac_socket_or_val, (int, float)):
                    mx.inputs[7].default_value = (fac_socket_or_val,) * 3 + (1,)
                else:
                    L(fac_socket_or_val, mx.inputs[7])
                return mx.outputs[2]

            def mask_darken(col, img_node, channel, amount):
                sep = N("ShaderNodeSeparateColor")
                L(img_node.outputs["Color"], sep.inputs["Color"])
                mr = N("ShaderNodeMapRange")
                L(sep.outputs[channel], mr.inputs["Value"])
                mr.inputs["To Min"].default_value = 1.0
                mr.inputs["To Max"].default_value = 1.0 - amount
                return mult(col, mr.outputs["Result"])

            col = base.outputs["Color"]
            # GrassA is bare dirt, B-D the grass (Road Atlanta's verges name them GrassAinn ..)
            grass = [find(f"grass{c}_", f"grass{c}inn_", f"grass{c}infield_") for c in "abcd"]
            if "grass" in bname and all(grass):
                # four grass layers by the variation mask, then slow variation
                mxn = find("_mx_", "main_mx")
                a_, b_, c_, d_ = grass
                cur = a_.outputs["Color"]
                if mxn is not None:
                    sep = N("ShaderNodeSeparateColor")
                    L(mxn.outputs["Color"], sep.inputs["Color"])
                    for layer, ch, k in ((b_, "Green", 1.0), (c_, "Red", 0.7)):
                        mx = N("ShaderNodeMix")
                        mx.data_type = "RGBA"
                        mr = N("ShaderNodeMath")
                        mr.operation = "MULTIPLY"
                        L(sep.outputs[ch], mr.inputs[0])
                        mr.inputs[1].default_value = k
                        L(mr.outputs[0], mx.inputs["Factor"])
                        L(cur, mx.inputs[6])
                        L(layer.outputs["Color"], mx.inputs[7])
                        cur = mx.outputs[2]
                noise = N("ShaderNodeTexNoise")
                noise.inputs["Scale"].default_value = 1.0
                noise.inputs["Detail"].default_value = 3.0
                L(world_uv(40.0), noise.inputs["Vector"])
                mr = N("ShaderNodeMapRange")
                L(noise.outputs["Fac"], mr.inputs["Value"])
                mr.inputs["From Min"].default_value = 0.42
                mr.inputs["From Max"].default_value = 0.58
                mx = N("ShaderNodeMix")
                mx.data_type = "RGBA"
                L(mr.outputs["Result"], mx.inputs["Factor"])
                L(cur, mx.inputs[6])
                L(d_.outputs["Color"], mx.inputs[7])
                cur = mx.outputs[2]
                bright = N("ShaderNodeMapRange")
                L(noise.outputs["Fac"], bright.inputs["Value"])
                bright.inputs["To Min"].default_value = 0.72
                bright.inputs["To Max"].default_value = 1.22
                comb = N("ShaderNodeCombineColor")
                for k in ("Red", "Green", "Blue"):
                    L(bright.outputs["Result"], comb.inputs[k])
                col = mult(cur, comb.outputs["Color"])
                col = _mow_stripes(nt, col)
                n_grass += 1
            elif "grass" in bname and _is_real_grass(base_name(m.name)) and "grass" in base_name(m.name).lower():
                noise = N("ShaderNodeTexNoise")
                noise.inputs["Scale"].default_value = 1.0
                noise.inputs["Detail"].default_value = 3.0
                L(world_uv(40.0), noise.inputs["Vector"])
                bright = N("ShaderNodeMapRange")
                L(noise.outputs["Fac"], bright.inputs["Value"])
                bright.inputs["To Min"].default_value = 0.8
                bright.inputs["To Max"].default_value = 1.15
                comb = N("ShaderNodeCombineColor")
                for k in ("Red", "Green", "Blue"):
                    L(bright.outputs["Result"], comb.inputs[k])
                col = _mow_stripes(nt, mult(col, comb.outputs["Color"]))
                n_grass += 1
            elif "rock" in bname:
                col = apply_pbr_detail(nt, bs, col, "marble_rock_01", 4.0, 0.9, 1.0)
                n_grvl += 1
            elif ("gravel" in bname or "grvl" in bname) and _pbr_maps("clean_pebbles"):
                col = apply_pbr_detail(nt, bs, col, "clean_pebbles", 1.6, 0.9, 0.8)
                n_grvl += 1
            elif "gravel" in bname or "grvl" in bname:
                ov = find("gravel_ova", "_ova")
                if ov is None:
                    continue
                L(world_uv(tile * 0.7), ov.inputs["Vector"])
                mean = _img_mean(ov.image)
                k = 1.0 / max(0.05, float(mean.mean())) if mean is not None else 1.6
                col = mult(col, mult(ov.outputs["Color"], k), 0.85)
                n_grvl += 1
            elif any(x in bname for x in ("road", "runoff", "asphalt", "track_rd")):
                ov = find("asphalt_ova", "_ova", "decal_a_ov", "_ov_")
                if ov is not None:
                    L(world_uv(tile), ov.inputs["Vector"])
                    mean = _img_mean(ov.image)
                    k = 1.0 / max(0.05, float(mean.mean())) if mean is not None else 1.6
                    col = mult(col, mult(ov.outputs["Color"], k), 0.8)
                bwm = find("_bwm")
                if bwm is not None:
                    col = mask_darken(col, bwm, "Green", 0.35)
                gr = find("main_gr_")
                if gr is not None:
                    col = mask_darken(col, gr, "Green", 0.25)
                if not bs.inputs["Roughness"].is_linked and "albr" in bname:
                    mr = N("ShaderNodeMapRange")
                    L(base.outputs["Alpha"], mr.inputs["Value"])
                    mr.inputs["To Min"].default_value = 0.45
                    mr.inputs["To Max"].default_value = 0.95
                    L(mr.outputs["Result"], bs.inputs["Roughness"])
                n_road += 1
            else:
                continue
            L(col, bs.inputs["Base Color"])
    print(f"ground layers rebuilt: {n_road} road/run-off, {n_grass} grass, {n_grvl} gravel materials", flush=True)


AD_RE = re.compile(r"^advertisement(s)?[a-z0-9_]*_alb", re.I)
AD_DETAIL_RE = re.compile(r"(details_dca|groundads_albr)", re.I)


def fix_ad_layers(objs):
    """Ad boards (foam ground boards, wall and fence banners): LMU layers the
    ad sheet with a mostly transparent wear/dirt overlay on top. The export
    often wires only the overlay (blank or see-through boards: the foam
    boards use the overlay as colour AND transparency). Rebuild: ads as the
    base, overlay mixed in by its own alpha, board opaque."""
    seen, n = set(), 0
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            nt = m.node_tree
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if bs is None:
                continue
            imgs = [x for x in nt.nodes if x.type == "TEX_IMAGE" and x.image]
            ad = next((x for x in imgs if AD_RE.match(x.image.name) and "detail" not in x.image.name.lower()), None)
            det = next((x for x in imgs if AD_DETAIL_RE.search(x.image.name)), None)
            if ad is None:
                continue
            bc = bs.inputs["Base Color"]
            cur = bc.links[0].from_node if bc.is_linked else None
            if cur is ad and det is None:
                continue
            col = ad.outputs["Color"]
            if det is not None:
                mx = nt.nodes.new("ShaderNodeMix")
                mx.data_type = "RGBA"
                nt.links.new(det.outputs["Alpha"], mx.inputs["Factor"])
                nt.links.new(col, mx.inputs[6])
                nt.links.new(det.outputs["Color"], mx.inputs[7])
                col = mx.outputs[2]
            nt.links.new(col, bc)
            # the overlay's alpha is not the board's transparency
            a = bs.inputs["Alpha"]
            if a.is_linked:
                nt.links.remove(a.links[0])
            a.default_value = 1.0
            n += 1
    if n:
        print(f"ad boards: {n} materials rebuilt (ad sheet + wear overlay)", flush=True)


def mask_adverts(shot, objs):
    """Street circuit walls (Long Beach): concrete whose picture has white boxes, and in each box one advert from the ad
    sheet, laid out by the wall's second texture layout. The export lost that layout; tools/track_uv_b.py saves it from the
    game's own meshes. Colour = concrete x advert, only where the concrete picture's alpha says so."""
    track = shot.get("track_name") or ""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "tracks", f"{track}.uvb.npz")
    if not os.path.exists(path):
        return
    z = np.load(path)
    Z = {k: z[k] for k in z.files}
    books, n, lost = {}, 0, 0

    def keys(p, uv, off):
        q = np.floor(np.c_[p * 200.0, uv * 400.0] + off).astype(np.int64)
        h = np.zeros(len(q), np.uint64)
        for c in range(5):
            h = h * np.uint64(1099511628211) ^ (q[:, c] & 0xFFFFFFFF).astype(np.uint64)
        return h
    for o in objs:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        me = o.data
        todo = [(i, base_name(m.name).upper()) for i, m in enumerate(me.materials) if m and base_name(m.name).upper() in z.files]
        if not todo:
            continue
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        fm = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", fm)
        tot = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_total", tot)
        lm = np.repeat(fm, tot)
        out = uv.copy()
        for i, k in todo:
            sel = np.flatnonzero(lm == i)
            # (the same corner in the game's mesh: same place, same first layout; looked up in two grids so one that
            # sits on a cell's edge in the first is found in the second)
            for off in (0.5, 0.13, 0.81):
                if not len(sel):
                    break
                if (k, off) not in books:
                    a = Z[k]
                    h = keys(a[:, [0, 2, 1]], a[:, 3:5] * [1, -1], off)
                    o_ = np.argsort(h, kind="stable")
                    books[k, off] = h[o_], o_
                h, o_ = books[k, off]
                want = keys(co[vi[sel]], uv[sel], off)
                at = np.minimum(np.searchsorted(h, want), len(h) - 1)
                ok = h[at] == want
                a = Z[k][o_[at[ok]]]
                out[sel[ok]] = a[:, 5:7] * [1, -1]
                sel = sel[~ok]
            lost += len(sel)
        lay = me.uv_layers.get("lmu_uvb") or me.uv_layers.new(name="lmu_uvb", do_init=False)
        lay.data.foreach_set("uv", out.ravel())
        for i, k in todo:
            m = me.materials[i]
            if m.get("lmu_masked_ads"):
                continue
            nt = m.node_tree
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            imgs = [x for x in nt.nodes if x.type == "TEX_IMAGE" and x.image]
            ad = next((x for x in imgs if AD_RE.match(x.image.name)), None)
            wall = next((x for x in imgs if x is not ad and TEX_NAME_RE.match(x.image.name)), None)
            if bs is None or ad is None or wall is None:
                continue
            # (its alpha is a mask, not see-through: read as such, or the concrete turns to speckle where it's 0)
            wall.image.alpha_mode = "CHANNEL_PACKED"
            un = nt.nodes.new("ShaderNodeUVMap")
            un.uv_map = "lmu_uvb"
            nt.links.new(un.outputs["UV"], ad.inputs["Vector"])
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
            nt.links.new(wall.outputs["Alpha"], mx.inputs["Factor"])
            nt.links.new(wall.outputs["Color"], mx.inputs[6])
            nt.links.new(ad.outputs["Color"], mx.inputs[7])
            nt.links.new(mx.outputs[2], bs.inputs["Base Color"])
            if bs.inputs["Alpha"].is_linked:
                nt.links.remove(bs.inputs["Alpha"].links[0])
            bs.inputs["Alpha"].default_value = 1.0
            m["lmu_masked_ads"] = 1
            n += 1
    if n:
        print(f"walls with adverts: {n} materials put back together (concrete + one advert per panel), {lost} corners not found", flush=True)


def fix_collapsed_ad_uvs(objs):
    """Ad panels whose UVs all collapse to one point (the game picks their ad
    in the shader, the export lost it) show one flat colour of the ad sheet.
    Lay new UVs flat across each such panel and give it one band of the LED
    ad sheet (8 clean bands), repeated along its length so logos keep their
    shape; the band is picked from the object's name so it stays put."""
    idx = _texture_index()
    path = (idx.get("advertisementsled") or {}).get("alb") or (idx.get("advertisements_led") or {}).get("alb")
    if not path or not os.path.exists(path):
        return
    img = bpy.data.images.load(path, check_existing=True)
    mat = bpy.data.materials.get("lmu_ad_panel")
    if mat is None:
        mat = bpy.data.materials.new("lmu_ad_panel")
        mat.use_nodes = True
        bs = mat.node_tree.nodes["Principled BSDF"]
        tx = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tx.image = img
        mat.node_tree.links.new(tx.outputs["Color"], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = 0.45
    n_obj = 0
    for o in objs:
        if o.type != "MESH" or not o.data.uv_layers or not o.data.polygons:
            continue
        slots = [k for k, sl in enumerate(o.material_slots) if sl.material and "ADVERT" in base_name(sl.material.name).upper()]
        if not slots:
            continue
        me = o.data
        uvl = me.uv_layers[0].data
        bad = []
        for p in me.polygons:
            if p.material_index not in slots:
                continue
            us = [uvl[li].uv for li in p.loop_indices]
            du = max(u.x for u in us) - min(u.x for u in us)
            dv = max(u.y for u in us) - min(u.y for u in us)
            if du < 0.02 and dv < 0.02:
                bad.append(p)
        if not bad:
            continue
        mw = o.matrix_world
        P = np.array([tuple(mw @ me.vertices[v].co) for p in bad for v in p.vertices])
        c = P.mean(0)
        hz = P[:, :2] - c[:2]
        ev, evec = np.linalg.eigh(hz.T @ hz)
        ax = np.array([evec[0, -1], evec[1, -1], 0.0])
        proj = (P - c) @ ax
        length = max(0.1, float(proj.max() - proj.min()))
        zlo, zhi = float(P[:, 2].min()), float(P[:, 2].max())
        height = max(0.05, zhi - zlo)
        lo = float(proj.min())
        reps = max(1, round(length / height / 4.0))        # one logo band is 4:1
        band = (sum(map(ord, base_name(o.name))) % 8)
        if mat.name not in [sl.material.name for sl in o.material_slots if sl.material]:
            o.data.materials.append(mat)
        mi = [k for k, sl in enumerate(o.material_slots) if sl.material is mat][0]
        for p in bad:
            p.material_index = mi
            # read left to right from the side this face shows: the viewer's
            # right is up x normal
            nw = (mw.to_3x3() @ p.normal)
            right = np.cross([0.0, 0.0, 1.0], [nw.x, nw.y, nw.z])
            flip = float(np.dot(right, ax)) < 0
            for li, v in zip(p.loop_indices, p.vertices):
                w = mw @ me.vertices[v].co
                u = (float((np.array(w) - c) @ ax) - lo) / length * reps
                if flip:
                    u = reps - u
                vv = (w.z - zlo) / height
                uvl[li].uv = (u, (band + vv) / 8.0)
        n_obj += 1
    if n_obj:
        print(f"ad panels with collapsed UVs: {n_obj} given an ad band", flush=True)


TINTABLE = ("VEH_", "HELICOPTER", "FOODTRUCK")     # tents stay white, like the real paddock
TEAM_COLOURS = [(0.03, 0.10, 0.45), (0.60, 0.02, 0.02), (0.02, 0.02, 0.02), (0.12, 0.12, 0.13),
                (0.55, 0.56, 0.58), (0.85, 0.30, 0.02), (0.03, 0.28, 0.08), (0.85, 0.65, 0.03),
                (0.90, 0.90, 0.90), (0.02, 0.25, 0.60), (0.40, 0.02, 0.12)]

# what's parked at a race: mostly white, black, grey and silver, some blue and red
STREET_COLOURS = [(0.80, 0.80, 0.79), (0.012, 0.012, 0.014), (0.16, 0.17, 0.18), (0.45, 0.46, 0.47), (0.74, 0.75, 0.75),
                  (0.035, 0.037, 0.042), (0.03, 0.07, 0.20), (0.30, 0.31, 0.32), (0.32, 0.015, 0.015), (0.80, 0.80, 0.79),
                  (0.02, 0.02, 0.022), (0.08, 0.17, 0.33), (0.10, 0.105, 0.11), (0.36, 0.33, 0.27), (0.45, 0.46, 0.47),
                  (0.03, 0.09, 0.06)]

MOTORHOME_COLOURS = [(0.80, 0.80, 0.79), (0.72, 0.69, 0.62), (0.80, 0.80, 0.79), (0.46, 0.47, 0.48), (0.62, 0.57, 0.47),
                     (0.80, 0.80, 0.79), (0.20, 0.21, 0.22), (0.74, 0.74, 0.73), (0.05, 0.07, 0.13), (0.68, 0.66, 0.60)]


def vehicle_numbers(objs):
    """A track's parked cars come as big meshes with a whole car park in each: number every vehicle (a value 0..1 on
    its faces, "lmu_vehicle") so each one gets a colour of its own. Pieces that all but touch are one vehicle; small
    loose pieces (wheels, mirrors) belong to the nearest one."""
    n_cars, sizes = 0, []
    for o in objs:
        if o.type != "MESH" or "lmu_vehicle" in o.data.attributes:
            continue
        slots = [i for i, s in enumerate(o.material_slots) if s.material and base_name(s.material.name).upper().startswith(TINTABLE)]
        me = o.data
        if not slots or not len(me.polygons):
            continue
        nf, nl = len(me.polygons), len(me.loops)
        mi = np.zeros(nf, np.int32); me.polygons.foreach_get("material_index", mi)
        ls = np.zeros(nf, np.int64); me.polygons.foreach_get("loop_start", ls)
        lt = np.zeros(nf, np.int64); me.polygons.foreach_get("loop_total", lt)
        lv = np.zeros(nl, np.int64); me.loops.foreach_get("vertex_index", lv)
        co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        m = np.array(o.matrix_world)
        co = co @ m[:3, :3].T + m[:3, 3]
        fsel = np.flatnonzero(np.isin(mi, slots))
        lf = np.repeat(np.arange(nf), lt)                                                  # the face of every corner
        keep = np.isin(lf, fsel)
        lf, lv = lf[keep], lv[keep]
        # cells of 12 cm; neighbours are joined, and so are the corners of a face
        cell = np.floor(co[lv] / 0.12).astype(np.int64)
        cell -= cell.min(0) - 1
        dim = cell.max(0) + 2
        key = (cell[:, 0] * dim[1] + cell[:, 1]) * dim[2] + cell[:, 2]
        uk, node = np.unique(key, return_inverse=True)
        a, b = [], []
        first = np.full(nf, -1, np.int64)
        first[lf[::-1]] = node[::-1]
        a.append(first[lf]); b.append(node)
        for dx, dy, dz in [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]:
            q = uk + (dx * dim[1] + dy) * dim[2] + dz
            p = np.searchsorted(uk, q)
            p[p == len(uk)] = 0
            hit = uk[p] == q
            a.append(np.flatnonzero(hit)); b.append(p[hit])
        a, b = np.concatenate(a), np.concatenate(b)
        lab = np.arange(len(uk))
        while True:                                                                         # lowest number wins, halving the way each time
            low = np.minimum(lab[a], lab[b])
            new = lab.copy()
            np.minimum.at(new, lab[a], low); np.minimum.at(new, lab[b], low)
            new = new[new]
            while not np.array_equal(new, new[new]):
                new = new[new]
            if np.array_equal(new, lab):
                break
            lab = new
        _, piece = np.unique(lab[node], return_inverse=True)
        k = piece.max() + 1
        lo, hi = np.full((k, 3), 1e9), np.full((k, 3), -1e9)
        np.minimum.at(lo, piece, co[lv]); np.maximum.at(hi, piece, co[lv])
        size = np.linalg.norm((hi - lo)[:, :2], axis=1)
        big = np.flatnonzero(size > 2.4)
        owner = np.arange(k)
        if len(big):
            mid = (lo + hi) / 2
            for i in np.flatnonzero(size <= 2.4):
                owner[i] = big[np.argmin(((mid[big, :2] - mid[i, :2]) ** 2).sum(1))]
        c = (lo + hi) / 2
        val = np.modf(np.abs(np.sin(c[:, 0] * 12.9898 + c[:, 1] * 78.233) * 43758.5453))[0]    # stays the same from run to run
        out = np.zeros(nf, np.float32)
        out[lf] = val[owner[piece]]
        at = me.attributes.new("lmu_vehicle", "FLOAT", "FACE")
        at.data.foreach_set("value", out)
        n_cars += max(1, len(big)); sizes += list(size[big])
    if n_cars:
        print(f"parked vehicles: {n_cars}, each with a colour of its own (length {np.percentile(sizes, 10):.1f} / {np.median(sizes):.1f} / {np.percentile(sizes, 90):.1f} m)"
              if sizes else f"parked vehicles: {n_cars}", flush=True)


def _tint_by_mask(nt, bs, tex, name):
    """LMU's vehicle / tent sheets ('Alba') carry a paint mask in alpha: the
    game tints those panels per vehicle (team colours); untinted they're
    plain white. Tint them, a different colour per vehicle (mesh island)."""
    if not base_name(name).upper().startswith(TINTABLE):
        return False
    N, L = nt.nodes.new, nt.links.new
    geo = N("ShaderNodeAttribute")       # one colour per vehicle: a mesh is a whole car park (vehicle_numbers)
    geo.attribute_name = "lmu_vehicle"
    ramp = N("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    b = base_name(name).upper()
    colours = MOTORHOME_COLOURS if b.startswith(("VEH_RVS", "VEH_USA_RVS")) else STREET_COLOURS if b.startswith("VEH_CARS") else TEAM_COLOURS
    k = len(colours)
    while len(els) < k:
        els.new(0.0)
    for i, c in enumerate(colours):
        els[i].position = i / k
        els[i].color = (*c, 1.0)
    L(geo.outputs["Fac"], ramp.inputs["Fac"])
    mul = N("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    L(tex.outputs["Color"], mul.inputs[6])
    L(ramp.outputs["Color"], mul.inputs[7])
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    L(tex.outputs["Alpha"], mx.inputs["Factor"])
    L(tex.outputs["Color"], mx.inputs[6])
    L(mul.outputs[2], mx.inputs[7])
    L(mx.outputs[2], bs.inputs["Base Color"])
    tex.image.alpha_mode = "CHANNEL_PACKED"
    return True


def _paint_not_holes(m, nt, bs):
    """Motorhomes and coaches ("Veh_..._Alba" with a colour palette beside it): the track build took the paint mask in
    alpha for holes, so their stripes, windows and wheels were cut out. Close them and paint each one."""
    if not base_name(m.name).upper().startswith("VEH_") or not bs.inputs["Alpha"].is_linked:
        return False
    if not any(n.type == "TEX_IMAGE" and n.image and "palette" in n.image.name.lower() for n in nt.nodes):
        return False
    al, col = bs.inputs["Alpha"].links[0], bs.inputs["Base Color"]
    tex = col.links[0].from_node if col.is_linked else None
    if tex is None or tex.type != "TEX_IMAGE" or al.from_node != tex or not re.search(r"_alba", tex.image.name, re.I):
        return False
    nt.links.remove(al)
    bs.inputs["Alpha"].default_value = 1.0
    return _tint_by_mask(nt, bs, tex, m.name)


def fill_untextured_props(objs):
    """Shared trackside props (parked cars, trucks, trailers, motorhomes, tents,
    the TV cameraman, gantries...) live in LMU's common packs, so a track build
    can bring their meshes with a plain white material. Give each one its
    texture from any LMU texture extracted on this PC (texture_index.json):
    the colour map (alpha left alone: on these it's a mask, not
    transparency) and, from converted builds, the normal map."""
    idx = _texture_index()
    if not idx:
        return
    try:
        vehicle_numbers(objs)
    except Exception as e:  # noqa: BLE001
        print(f"parked vehicles not numbered: {e}", flush=True)
    seen, done, skipped, tinted, fences = set(), [], [], [], []
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            nt = m.node_tree
            bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs is not None and _paint_not_holes(m, nt, bs):
                tinted.append(base_name(m.name))
                continue
            if bs is None or bs.inputs["Base Color"].is_linked:
                continue
            # an image node that feeds nothing (a palette map the export left
            # unconnected, as on the paddock trucks) doesn't count as textured
            if any(n.type == "TEX_IMAGE" and n.image and any(o.links for o in n.outputs) for n in nt.nodes):
                continue
            fam = _prop_family(m.name, idx)
            if not fam:
                continue
            maps = idx[fam]
            alb = maps.get("alb") or maps.get("alba") or maps.get("albr")
            if alb and alb.lower().endswith(".dds"):
                # BC7 DDS: Blender opens it as an empty image; use the PNG
                # copy from tools/dds_cache.py
                png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "tex_cache",
                                   os.path.splitext(os.path.basename(alb))[0] + ".png")
                if os.path.exists(png):
                    alb = png
            try:
                img = bpy.data.images.load(alb, check_existing=True)
            except Exception:  # noqa: BLE001
                continue
            if not img.size[0]:
                skipped.append(base_name(m.name))
                continue
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.location = (bs.location.x - 400, bs.location.y)
            nt.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
            if SEE_THROUGH.search(m.name) and not bs.inputs["Alpha"].is_linked:      # a fence is mostly holes
                nt.links.new(tex.outputs["Alpha"], bs.inputs["Alpha"])
                bs.inputs["Roughness"].default_value, bs.inputs["Metallic"].default_value = .45, .7
                try:
                    m.surface_render_method = "DITHERED"
                except Exception:  # noqa: BLE001
                    pass
                fences.append(base_name(m.name))
                done.append(f"{base_name(m.name)}<-{os.path.basename(alb)}")
                continue
            if "alba" in maps and alb == maps.get("alba") or os.path.basename(alb).lower().find("_alba") >= 0:
                if _tint_by_mask(nt, bs, tex, m.name):
                    tinted.append(base_name(m.name))
            nm = maps.get("nm")
            if nm and nm.lower().endswith("_nmgl.png"):
                try:
                    ni = bpy.data.images.load(nm, check_existing=True)
                    ni.colorspace_settings.name = "Non-Color"
                    nn = nt.nodes.new("ShaderNodeTexImage")
                    nn.image = ni
                    nmap = nt.nodes.new("ShaderNodeNormalMap")
                    nt.links.new(nn.outputs["Color"], nmap.inputs["Color"])
                    nt.links.new(nmap.outputs["Normal"], bs.inputs["Normal"])
                except Exception:  # noqa: BLE001
                    pass
            if base_name(m.name).lower() in LED_MATERIALS:
                # LED screen: a gentle glow (bright saturated emission turns
                # white through AgX in daylight)
                if bs.inputs.get("Emission Color") is not None:
                    nt.links.new(tex.outputs["Color"], bs.inputs["Emission Color"])
                    bs.inputs["Emission Strength"].default_value = float(os.environ.get("LMU_LED_STRENGTH", "0.2"))
                # in the game the board scrolls through the sheet; its UVs
                # cover half a logo band, so zoom out to show one whole logo
                uv = nt.nodes.new("ShaderNodeUVMap")
                mp = nt.nodes.new("ShaderNodeMapping")
                band = 1.0 / 8.0
                v0 = math.floor(0.78 / band) * band
                mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
                mp.inputs["Location"].default_value = (0.0, v0 - 0.752 * 2.0 + 0.0, 0.0)
                nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
                nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            done.append(f"{base_name(m.name)}<-{os.path.basename(alb)}")
    if done:
        print(f"prop textures from other LMU builds: {len(done)} ({', '.join(done[:12])}{' ...' if len(done) > 12 else ''})", flush=True)
    if fences:
        print(f"fences you can see through: {', '.join(fences)}", flush=True)
    if skipped:
        print(f"prop textures that wouldn't load (python3 tools/dds_cache.py): {', '.join(skipped[:12])}", flush=True)
    if tinted:
        print(f"team colours on the paintable areas: {', '.join(tinted)}", flush=True)


def flat_verges(objs):
    """The strip between road and grass is a sheet 1-2 cm above both: in the game it lies on them, here its shadow drew a black line along
    the whole road, seen from low down. It throws none."""
    n = 0
    for o in objs:
        if o.type == "MESH" and o.data.materials and all(m and re.match(r"(ROAD|GRVL)?VERGES?", m.name, re.I) for m in o.data.materials):
            o.visible_shadow = o.visible_diffuse = False
            n += 1
    if n:
        print(f"verges without a shadow: {n}", flush=True)


def _shot_views(shot, n=80):
    """Sampled camera frames: positions, forward vectors, horizontal half
    angle and zoom (vs a 50 deg lens)."""
    frames = shot.get("camera") or []
    fr = frames[:: max(1, len(frames) // n)] if frames else []
    cam = np.array([cv(c[0:3]) for c in fr], dtype=np.float64).reshape(-1, 3)
    fwd = np.array([tuple(cam_q(c[3:7]) @ Vector((0, 0, -1))) for c in fr], dtype=np.float64).reshape(-1, 3)
    vfov = np.radians(np.array([c[7] for c in fr], dtype=np.float64))
    aspect = (shot.get("width") or 16) / max(1, shot.get("height") or 9)
    half_h = np.arctan(np.tan(vfov / 2) * aspect)
    zoom = np.tan(np.radians(25.0)) / np.tan(vfov / 2)
    return cam, fwd, half_h, zoom


def _lens_distance(shot, P, margin=1.25):
    """For each point: its distance as the lens sees it (distance / zoom) in
    the frame where it looks biggest; points never in view get their plain
    distance (they still show in reflections and shadows)."""
    cam, fwd, half_h, zoom = _shot_views(shot)
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if not len(cam):
        return np.zeros(len(P))
    d = np.full(len(P), 1e12)
    plain = np.full(len(P), 1e12)
    for i in range(len(cam)):
        v = P - cam[i]
        dist = np.linalg.norm(v, axis=1)
        plain = np.minimum(plain, dist)
        inview = (v @ fwd[i]) / np.maximum(dist, 1e-6) > np.cos(half_h[i] * margin)
        d = np.minimum(d, np.where(inview, dist / zoom[i], 1e12))
    return np.where(d < 1e11, d, plain)


def _terrain_bvhs(track_objs):
    """BVH trees of the ground the forest stands on: the game's terrain
    meshes and the real-terrain backdrop."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in list(track_objs) + [bpy.data.objects.get("lmu_backdrop")]:
        if o is None or o.type != "MESH" or not o.data.polygons:
            continue
        names = " ".join(base_name(m.name).upper() for m in o.data.materials if m)
        if not ("TERRAIN" in names or "GRASS" in names or o.name == "lmu_backdrop" or "lmu_backdrop" in names.lower()):
            continue
        try:
            out.append((o, BVHTree.FromObject(o, dg), o.matrix_world.copy(), o.matrix_world.inverted()))
        except Exception:  # noqa: BLE001
            pass
    return out


def _ground_z(bvhs, xy, top=3000.0):
    """Highest terrain surface under each XY (NaN where none)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import native
    L = native.lib("ground")
    if L is not None and len(xy) > 200:
        import ctypes
        tris = []
        for o, _bvh, _mw, _mi in bvhs:
            me = o.data
            me.calc_loop_triangles()
            co, tv = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loop_triangles), np.int32)
            me.vertices.foreach_get("co", co)
            me.loop_triangles.foreach_get("vertices", tv)
            M = np.array(o.matrix_world)
            tris.append((co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])[tv].astype(np.float32))
        tris, pts, z = np.concatenate(tris).reshape(-1, 9), np.ascontiguousarray(xy, np.float64), np.empty(len(xy))
        if not L.top_z(ctypes.c_void_p(tris.ctypes.data), ctypes.c_long(len(tris)), ctypes.c_void_p(pts.ctypes.data), ctypes.c_long(len(pts)),
                       ctypes.c_void_p(z.ctypes.data), native.THREADS):
            z[(z < -1e29) | (z > top)] = np.nan
            return z
    z = np.full(len(xy), np.nan)
    down = Vector((0, 0, -1))
    for o, bvh, mw, mi in bvhs:
        dl = (mi.to_3x3() @ down).normalized()
        for k, (x, y) in enumerate(xy):
            org = mi @ Vector((x, y, top))
            hit = bvh.ray_cast(org, dl, 1e5)
            if hit[0] is not None:
                wz = (mw @ hit[0]).z
                if np.isnan(z[k]) or wz > z[k]:
                    z[k] = wz
    return z


def _road_distance_sampler():
    """Function (x, y) -> metres to the nearest road for the current track
    (tools/road_distance.py), or None."""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", CUR_TRACK[0] + "_roaddist")
    if not CUR_TRACK[0] or not os.path.exists(base + ".png"):
        return None
    info = json.load(open(base + ".json"))
    im = bpy.data.images.load(base + ".png", check_existing=True)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    px = np.empty(w * h * im.channels, dtype=np.float32)
    im.pixels.foreach_get(px)
    R = px.reshape(h, w, im.channels)[:, :, 0] * (65535.0 / info["scale"])   # row 0 = image bottom

    def f(x, y):
        c = ((np.asarray(x) - info["x0"]) / info["cell"]).astype(int)
        r = (h - 1 - (np.asarray(y) - info["y0"]) / info["cell"]).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < w) & (r < h)
        out = np.full(len(c), 1e4, dtype=np.float32)
        out[ok] = R[r[ok], c[ok]]
        return out
    return f


def _forest_mask(shot):
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain",
                     f"{shot.get('track_name') or ''}_forest.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    return d["mask"], d["origin"]


def _forest_fill_points(shot, track_objs, vinfo, con, leafy):
    """Trees through the mapped woods the camera can see, past the track
    model's own tree line out to LMU_FOREST_FAR_M (4 km)."""
    if os.environ.get("LMU_FOREST_FILL") == "0":
        return [], [], [], []
    fm = _forest_mask(shot)
    if fm is None:
        return [], [], [], []
    mask, (x0, y0, cell) = fm
    far = float(os.environ.get("LMU_FOREST_FAR_M", "4000"))
    per_ha = float(os.environ.get("LMU_FOREST_TREES_HA", "380"))
    cap = int(float(os.environ.get("LMU_FOREST_MAX") or (250000 if len(shot.get("camera") or ()) < 900 else 100000)))
    iy, ix = np.nonzero(mask)
    X = x0 + (ix + 0.5) * cell
    Y = y0 + (iy + 0.5) * cell
    kind = mask[iy, ix]
    cam, fwd, half_h, zoom = _shot_views(shot)
    if not len(cam):
        return [], [], [], []
    # cells some frame looks at, within range (and not right on top of the camera)
    vis = np.zeros(len(X), dtype=bool)
    deff = np.full(len(X), 1e12)
    C = np.c_[X, Y, np.zeros(len(X))]
    for i in range(len(cam)):
        v = C - cam[i]
        v[:, 2] = 0
        dist = np.linalg.norm(v, axis=1)
        f2 = fwd[i].copy()
        f2[2] = 0
        f2 /= max(1e-6, np.linalg.norm(f2))
        inview = ((v @ f2) / np.maximum(dist, 1e-6) > np.cos(half_h[i] * 1.4)) & (dist > 60) & (dist < far)
        vis |= inview
        deff = np.minimum(deff, np.where(inview, dist / zoom[i], 1e12))
    X, Y, kind, deff = X[vis], Y[vis], kind[vis], deff[vis]
    if not len(X):
        return [], [], [], []
    rng = np.random.default_rng(11)
    # trees per cell; far away fewer but the canopy still closes (bigger crowns)
    lam = per_ha * (cell * cell / 1e4) * np.clip(1.6 - deff / 600.0, 0.35, 1.0)
    lam = np.where(kind == 4, 1.0, lam)          # mapped single trees / tree rows: one each
    n = rng.poisson(lam)
    ti = np.repeat(np.arange(len(X)), n)
    if len(ti) > cap:
        ti = rng.choice(ti, cap, replace=False)
    px = X[ti] + rng.uniform(-cell / 2, cell / 2, len(ti))
    py = Y[ti] + rng.uniform(-cell / 2, cell / 2, len(ti))
    k = kind[ti]
    z = _ground_z(_terrain_bvhs(track_objs), np.c_[px, py])
    ok = ~np.isnan(z)
    px, py, z, k, de = px[ok], py[ok], z[ok], k[ok], deff[ti][ok]
    pts, vs, ss, rs = [], [], [], []
    for x, y, zz, kk, dd in zip(px, py, z, k, de):
        if kk == 1:
            pool = con
        elif kk in (2, 4):
            pool = leafy
        else:
            pool = con if rng.random() < 0.55 else leafy
        v = pool[rng.integers(len(pool))]
        hgt = rng.uniform(18, 30) if v in con else rng.uniform(15, 24)
        # past ~600 m (as the lens sees it) crowns a bit bigger, so the canopy closes
        hgt *= 1.0 + min(0.35, dd / 2000.0)
        pts.append((x, y, zz - 0.3))
        vs.append(v)
        ss.append(hgt / vinfo[v][2])
        rs.append(float(rng.uniform(0, 2 * math.pi)))
    return np.array(pts), vs, ss, rs


def add_ferns(shot, track_objs):
    """Ferns (Poly Haven fern_02) on the forest floor only, never on the
    trackside grass: inside the mapped woods (which keep 30 m clear of every
    road), where the lens is close enough to show them. LMU_FERNS=0 off."""
    if os.environ.get("LMU_FERNS") == "0":
        return None
    blend = os.path.join(USER_PBR, "fern_02", "fern_02_4k.blend")
    fm = _forest_mask(shot)
    if fm is None or not os.path.exists(blend):
        return None
    mask, (x0, y0, cell) = fm
    reach_eff = float(os.environ.get("LMU_FERN_RADIUS", "40"))
    cam, fwd, half_h, zoom = _shot_views(shot)
    if not len(cam):
        return None
    iy, ix = np.nonzero(mask)
    X = x0 + (ix + 0.5) * cell
    Y = y0 + (iy + 0.5) * cell
    deff = _lens_distance(shot, np.c_[X, Y, np.full(len(X), cam[:, 2].mean() - 30)], margin=1.4)
    sel = deff < reach_eff
    X, Y, deff = X[sel], Y[sel], deff[sel]
    if not len(X):
        return None
    rng = np.random.default_rng(5)
    lam = float(os.environ.get("LMU_FERN_DENSITY", "0.5")) * cell * cell * np.clip(1.2 - deff / reach_eff, 0.2, 1.0)
    n = rng.poisson(lam)
    ti = np.repeat(np.arange(len(X)), n)[:400000]
    px = X[ti] + rng.uniform(-cell / 2, cell / 2, len(ti))
    py = Y[ti] + rng.uniform(-cell / 2, cell / 2, len(ti))
    z = _ground_z(_terrain_bvhs(track_objs), np.c_[px, py])
    ok = ~np.isnan(z)
    if not ok.any():
        return None
    P = np.c_[px[ok], py[ok], z[ok]]
    rd = _road_distance_sampler()
    if rd is not None:                     # ferns / bushes only out past the mown verges
        P = P[rd(P[:, 0], P[:, 1]) > float(os.environ.get("LMU_MOW_M", "35")) + 5.0]
        if not len(P):
            return None
    P = P[~_covered_points(P, [o for o in track_objs if o.type == "MESH"])]
    if not len(P):
        return None
    with bpy.data.libraries.load(blend) as (src, dst):
        dst.objects = [nm for nm in src.objects if nm.startswith("fern_02_")]
    lib = [o for o in dst.objects if o is not None and o.type == "MESH"]
    sb = os.path.join(USER_PBR, "searsia_lucida", "searsia_lucida_4k.blend")
    if os.path.exists(sb):
        with bpy.data.libraries.load(sb) as (src, dst3):
            dst3.objects = [nm for nm in src.objects if nm.startswith("searsia_lucida_") and nm.endswith("_LOD1")]
        lib += [o for o in dst3.objects if o is not None and o.type == "MESH"]
    lib = sorted(lib, key=lambda o: o.name)
    col = bpy.data.collections.new("lmu_fern_lib")
    bpy.context.scene.collection.children.link(col)
    for o in lib:
        o.location = (0, 0, 0)
        col.objects.link(o)
    col.hide_render = True
    col.hide_viewport = True
    cnt = len(P)
    me = bpy.data.meshes.new("lmu_ferns")
    me.vertices.add(cnt)
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    ferns_i = [k for k, o in enumerate(lib) if o.name.startswith("fern")]
    shrub_i = [k for k, o in enumerate(lib) if o.name.startswith("searsia")] or ferns_i
    pick = np.where(rng.random(cnt) < 0.18, rng.choice(shrub_i, cnt), rng.choice(ferns_i, cnt)).astype(np.int32)
    for nm, vals, typ in (("f_idx", pick, "INT"),
                          ("f_scale", rng.uniform(0.9, 1.8, cnt).astype(np.float32), "FLOAT"),
                          ("f_yaw", rng.uniform(0, 2 * math.pi, cnt).astype(np.float32), "FLOAT")):
        at = me.attributes.new(nm, typ, "POINT")
        at.data.foreach_set("value", vals)
    ob = bpy.data.objects.new("lmu_ferns", me)
    bpy.context.scene.collection.objects.link(ob)
    light_foliage(ob, keep_glossy=False)
    ng = bpy.data.node_groups.new("lmu_fern_scatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    m2p = N("GeometryNodeMeshToPoints")
    L(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    ci = N("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N("GeometryNodeInstanceOnPoints")
    L(m2p.outputs["Points"], iop.inputs["Points"])
    L(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True

    def attr(name, typ):
        a_ = N("GeometryNodeInputNamedAttribute")
        a_.data_type = typ
        a_.inputs["Name"].default_value = name
        return [x for x in a_.outputs if x.enabled and x.name == "Attribute"][0]
    L(attr("f_idx", "INT"), iop.inputs["Instance Index"])
    L(attr("f_scale", "FLOAT"), iop.inputs["Scale"])
    cmb = N("ShaderNodeCombineXYZ")
    L(attr("f_yaw", "FLOAT"), cmb.inputs["Z"])
    L(cmb.outputs[0], iop.inputs["Rotation"])
    L(iop.outputs["Instances"], go.inputs["Geometry"])
    ob.modifiers.new("ferns", "NODES").node_group = ng
    print(f"ferns: {cnt} on the forest floor (none on trackside grass)", flush=True)
    return ob


CUR_TRACK = [""]


def _mow_stripes(nt, col):
    """Mowing stripes on trackside grass: bands parallel to the track (from
    the distance-to-road map, tools/road_distance.py), slightly darker every
    other pass, fading out ~40 m from the track. Returns the colour socket."""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", CUR_TRACK[0] + "_roaddist")
    if not CUR_TRACK[0] or not os.path.exists(base + ".png") or os.environ.get("LMU_MOW_STRIPES") == "0":
        return col
    info = json.load(open(base + ".json"))
    W, H = info["nx"] * info["cell"], info["ny"] * info["cell"]
    N, L = nt.nodes.new, nt.links.new
    g = N("ShaderNodeNewGeometry")
    sub = N("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    L(g.outputs["Position"], sub.inputs[0])
    sub.inputs[1].default_value = (info["x0"], info["y0"] + H, 0.0)
    mul = N("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    L(sub.outputs[0], mul.inputs[0])
    mul.inputs[1].default_value = (1.0 / W, -1.0 / H, 0.0)
    t = N("ShaderNodeTexImage")
    t.image = bpy.data.images.load(base + ".png", check_existing=True)
    t.image.colorspace_settings.name = "Non-Color"
    t.interpolation = "Linear"
    t.extension = "EXTEND"
    L(mul.outputs[0], t.inputs["Vector"])
    dm = N("ShaderNodeMath")
    dm.operation = "MULTIPLY"
    L(t.outputs["Color"], dm.inputs[0])
    dm.inputs[1].default_value = 65535.0 / info["scale"]          # metres from the road
    width = float(os.environ.get("LMU_MOW_WIDTH_M", "4.5"))
    sn = N("ShaderNodeMath")
    sn.operation = "SINE"
    sc = N("ShaderNodeMath")
    sc.operation = "MULTIPLY"
    L(dm.outputs[0], sc.inputs[0])
    sc.inputs[1].default_value = math.pi / width
    L(sc.outputs[0], sn.inputs[0])
    band = N("ShaderNodeMapRange")
    L(sn.outputs[0], band.inputs["Value"])
    band.inputs["From Min"].default_value = -0.25
    band.inputs["From Max"].default_value = 0.25
    fade = N("ShaderNodeMapRange")
    L(dm.outputs[0], fade.inputs["Value"])
    fade.inputs["From Min"].default_value = 30.0
    fade.inputs["From Max"].default_value = 45.0
    fade.inputs["To Min"].default_value = 1.0
    fade.inputs["To Max"].default_value = 0.0
    m1 = N("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    L(band.outputs["Result"], m1.inputs[0])
    L(fade.outputs["Result"], m1.inputs[1])
    dark = N("ShaderNodeMapRange")
    L(m1.outputs[0], dark.inputs["Value"])
    dark.inputs["To Min"].default_value = 1.0
    dark.inputs["To Max"].default_value = 1.0 - float(os.environ.get("LMU_MOW_DARK", "0.17"))
    comb = N("ShaderNodeCombineColor")
    for k in ("Red", "Green", "Blue"):
        L(dark.outputs["Result"], comb.inputs[k])
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.blend_type = "MULTIPLY"
    mx.inputs["Factor"].default_value = 1.0
    L(col, mx.inputs[6])
    L(comb.outputs["Color"], mx.inputs[7])
    return mx.outputs[2]


USER_PBR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pbr", "user")


def cheap_cutouts(mat):
    """Leaf / blade cut-outs are see-through only to the camera: bounce and
    shadow rays treat them as solid, so a ray stops at the first leaf instead
    of threading through dozens of alpha layers (the big cost of foliage in
    Cycles). The camera still sees every leaf edge."""
    if not mat or not mat.use_nodes or mat.get("lmu_cheap_alpha"):
        return
    nt = mat.node_tree
    for bs in [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]:
        a = bs.inputs["Alpha"]
        if not a.is_linked:
            continue
        src = a.links[0].from_socket
        lp = nt.nodes.new("ShaderNodeLightPath")
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(lp.outputs["Is Camera Ray"], inv.inputs[1])
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MAXIMUM"
        nt.links.new(src, mx.inputs[0])
        nt.links.new(inv.outputs[0], mx.inputs[1])
        nt.links.new(mx.outputs[0], a)
    mat["lmu_cheap_alpha"] = True


def light_foliage(ob, keep_glossy=True):
    """Ray types foliage doesn't need: smoke (volume) and glass
    (transmission) rays skip it; reflections stay unless keep_glossy=False."""
    for attr, val in (("visible_volume_scatter", False), ("visible_transmission", False),
                      ("visible_glossy", keep_glossy)):
        if hasattr(ob, attr):
            setattr(ob, attr, val)


_FAKE_GRASS = re.compile(r"ASTRO|SYN|GRVL|GRAVEL|BLD_|DIRT|DECAL|SAND|GSTAND|STAND", re.I)


def _is_real_grass(name):
    """Natural grass surfaces on any track (GRASSA, GRASS_MAIN, TERRAIN_GRASS, GRASSTRACKSIDE...),
    not astroturf, synthetic pitch, gravel mixes or building trims."""
    u = name.upper()
    return "GRASS" in u and not _FAKE_GRASS.search(u)


def _covered_points(P, track_objs, up=4.0):
    """True where something solid of the track model (rocks, walls, kerbs, buildings)
    is right above a point, i.e. the point sits under / inside it."""
    from mathutils.bvhtree import BVHTree
    P = np.asarray(P, dtype=np.float64)
    out = np.zeros(len(P), dtype=bool)
    if not len(P):
        return out
    lo, hi = P.min(0) - 1.0, P.max(0) + up + 1.0
    dg = bpy.context.evaluated_depsgraph_get()
    upv = Vector((0, 0, 1))
    for o in track_objs:
        if o.type != "MESH" or not o.data.polygons or o.name.startswith("lmu_"):
            continue
        names = " ".join(base_name(m.name).upper() for m in o.data.materials if m)
        if re.search(r"FOLIAGE|TREE|BUSH|HEDGE|SKY|CLOUD|DECAL|SHADOW", names):
            continue
        bb = np.array([tuple(o.matrix_world @ Vector(c)) for c in o.bound_box])
        blo, bhi = bb.min(0), bb.max(0)
        if (bhi < lo).any() or (blo > hi).any() or (bhi - blo)[:2].max() > 3000:
            continue
        sel = np.nonzero(~out & (P[:, 0] >= blo[0]) & (P[:, 0] <= bhi[0]) & (P[:, 1] >= blo[1])
                         & (P[:, 1] <= bhi[1]) & (P[:, 2] <= bhi[2]) & (P[:, 2] + up >= blo[2]))[0]
        if not len(sel):
            continue
        try:
            bvh = BVHTree.FromObject(o, dg)
        except Exception:  # noqa: BLE001
            continue
        mi = o.matrix_world.inverted()
        d_loc = (mi.to_3x3() @ upv)
        scale = d_loc.length
        d_loc.normalize()
        for k in sel:
            org = mi @ Vector((P[k, 0], P[k, 1], P[k, 2] + 0.03))
            hit = bvh.ray_cast(org, d_loc, up * scale)
            if hit[0] is not None:
                out[k] = True
    return out


def add_grass_clumps(shot, track_objs):
    """Real 3D grass (Poly Haven grass_medium_01 clumps) over the track's grass
    near the camera's path: densest close to the camera, thinning out to
    LMU_GRASS_RADIUS (45 m), with the detail level by distance, random
    size / turn, and ~20% dry clumps. One geometry-nodes instancer, so every
    clump model is in memory once. LMU_GRASS=0 turns it off."""
    if os.environ.get("LMU_GRASS") == "0":
        return None
    blend = os.path.join(USER_PBR, "grass_medium_01", "grass_medium_01_4k.blend")
    if not os.path.exists(blend):
        return None
    R = float(os.environ.get("LMU_GRASS_RADIUS", "45"))
    dens0 = float(os.environ.get("LMU_GRASS_DENSITY", "90"))      # clumps / m2 at the camera
    frames = shot.get("camera") or []
    # (every clump is an entry in the card's scene list: 1.5 M of them along a whole lap didn't fit next to the rest)
    cap = int(float(os.environ.get("LMU_GRASS_MAX") or max(350000, 1500000 * min(1.0, 600 / max(1, len(frames))))))
    if not frames:
        return None
    fr = frames[:: max(1, len(frames) // 80)]
    cam = np.array([cv(c[0:3]) for c in fr], dtype=np.float64)
    fwd = np.array([tuple(cam_q(c[3:7]) @ Vector((0, 0, -1))) for c in fr], dtype=np.float64)
    vfov = np.radians(np.array([c[7] for c in fr], dtype=np.float64))
    aspect = (shot.get("width") or 16) / max(1, shot.get("height") or 9)
    half_h = np.arctan(np.tan(vfov / 2) * aspect)
    # how much closer the lens makes things look than a normal (50 deg) lens
    zoom = np.tan(np.radians(25.0)) / np.tan(vfov / 2)
    reach = R * float(zoom.max())
    with bpy.data.libraries.load(blend) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("grass_medium_01_") and "_LOD" in n]
    lib = [o for o in dst.objects if o is not None and o.type == "MESH"]
    if not lib:
        return None
    col = bpy.data.collections.new("lmu_grass_lib")
    bpy.context.scene.collection.children.link(col)
    for o in lib:
        o.location = (0, 0, 0)
        col.objects.link(o)
    # dry variant of the material for a share of the clumps
    mat = lib[0].active_material
    dry = None
    dry_png = os.path.join(USER_PBR, "grass_medium_01", "textures", "grass_medium_01_dry_diff_4k.png")
    if mat and mat.use_nodes and os.path.exists(dry_png):
        dry = mat.copy()
        dry.name = "grass_medium_01_dry"
        for n in dry.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and "diff" in n.image.name.lower():
                n.image = bpy.data.images.load(dry_png, check_existing=True)
    names = sorted(o.name for o in lib)
    if dry is not None:
        for o in list(lib):
            c = o.copy()
            c.data = o.data.copy()
            c.data.materials.clear()
            c.data.materials.append(dry)
            c.name = "zdry_" + o.name
            col.objects.link(c)
        names = sorted(o.name for o in col.objects)
    # wildflowers (Poly Haven flower_*): patches in the unmown rough grass
    flower_names = []
    for fl in ("flower_empodium", "flower_heliophila", "flower_stinkkruid"):
        fb = os.path.join(USER_PBR, fl, f"{fl}_4k.blend")
        if not os.path.exists(fb):
            continue
        with bpy.data.libraries.load(fb) as (src, dst2):
            want = [n for n in src.objects if n.startswith(fl) and n.endswith(("_LOD1",))]
            dst2.objects = want
        for o in dst2.objects:
            if o is not None and o.type == "MESH":
                o.location = (0, 0, 0)
                col.objects.link(o)
                flower_names.append(o.name)
    names = sorted(o.name for o in col.objects)
    col.hide_render = True
    col.hide_viewport = True
    idx = {n: k for k, n in enumerate(names)}
    flower_idx = np.array([idx[n] for n in flower_names], dtype=np.int32)
    rd = _road_distance_sampler()
    kinds = sorted({n.split("_LOD")[0].replace("zdry_", "") for n in names if n.startswith(("grass_", "zdry_"))})
    weight = {k: (3.0 if "_large_" in k else 2.5 if "_mid_" in k else 1.5 if "_small_" in k else 1.0 if "_tall_" in k else 0.6) for k in kinds}
    wk = np.array([weight[k] for k in kinds])
    wk /= wk.sum()
    P_all, I_all, S_all, Y_all, H_all = [], [], [], [], []
    rng = np.random.default_rng(7)
    total = 0
    for o in track_objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mi = [i for i, m in enumerate(o.data.materials) if m and _is_real_grass(base_name(m.name))]
        if not mi:
            continue
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if not nt:
            continue
        tv = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        tm = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", tm)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world)
        W = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        T = W[tv.reshape(-1, 3)]
        keep = np.isin(tm, mi)
        T = T[keep]
        if not len(T):
            continue
        C = T.mean(1)
        near = np.sqrt(((C[:, None, :2] - cam[None, :, :2]) ** 2).sum(2)).min(1) < reach
        T, C = T[near], C[near]
        if not len(C):
            continue
        # distance as the lens sees it: in view of some frame, divided by its
        # zoom (a 5 deg telephoto at 300 m shows grass like a normal lens at
        # 30 m); out of every frame's view only the camera's own surroundings
        d = np.full(len(C), 1e9)
        for i in range(len(cam)):
            v = C - cam[i]
            dist = np.linalg.norm(v, axis=1)
            cosang = (v @ fwd[i]) / np.maximum(dist, 1e-6)
            inview = cosang > np.cos(half_h[i] * 1.2)
            de = np.where(inview, dist / zoom[i], np.where(dist < 15, dist, 1e9))
            d = np.minimum(d, de)
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        up = np.abs(nrm[:, 2]) / np.maximum(1e-9, 2 * area)
        sel = (d < R) & (up > 0.6) & (area > 1e-4)
        if not sel.any():
            continue
        T, d, area = T[sel], d[sel], area[sel]
        dens = dens0 * np.clip(1.0 - d / R, 0.05, 1.0) ** 1.5
        n = rng.poisson(area * dens)
        tot = int(n.sum())
        if not tot:
            continue
        ti = np.repeat(np.arange(len(T)), n)
        a, b = rng.random(tot), rng.random(tot)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        p = T[ti, 0] + (T[ti, 1] - T[ti, 0]) * a[:, None] + (T[ti, 2] - T[ti, 0]) * b[:, None]
        dist = d[ti]
        P_all.append(p)
        lod = np.where(dist < 12, 0, np.where(dist < 28, 1, 2))
        kind = rng.choice(len(kinds), tot, p=wk)
        # mown verges next to the track: short turf, no dry clumps / flowers; long grass
        # (and the flowers, ferns, bushes) only further out, past LMU_MOW_M (35 m, soft edge)
        if rd is not None:
            rdist = rd(p[:, 0], p[:, 1])
            mown = rdist < float(os.environ.get("LMU_MOW_M", "35")) + rng.uniform(-5, 5, tot)
        else:
            mown = np.zeros(tot, dtype=bool)
        if mown.any():
            short = [k for k, nm in enumerate(kinds) if "_tall_" not in nm]
            if short:
                kind[mown] = rng.choice(short, int(mown.sum()))
        dryc = (rng.random(tot) < (0.08 if dry is not None else 0.0)) & ~mown
        ii = np.array([idx.get(("zdry_" if dr else "") + f"{kinds[k]}_LOD{l}", idx.get(f"{kinds[k]}_LOD{l}", 0))
                       for k, l, dr in zip(kind, lod, dryc)], dtype=np.int32)
        if len(flower_idx) and rd is not None:
            # flowers only in the rough, away from the mown verges, in patches
            far_road = rd(p[:, 0], p[:, 1]) > float(os.environ.get("LMU_FLOWER_ROAD_M", "25"))
            patch = (np.sin(p[:, 0] * 0.13 + 1.7) * np.sin(p[:, 1] * 0.11 + 0.3)
                     + np.sin(p[:, 0] * 0.051 - p[:, 1] * 0.067)) > 0.9
            fl = far_road & patch & ~mown & (rng.random(tot) < float(os.environ.get("LMU_FLOWER_SHARE", "0.18")))
            ii[fl] = flower_idx[rng.integers(0, len(flower_idx), int(fl.sum()))]
        I_all.append(ii)
        # further away: fewer but bigger clumps so the cover stays even
        S_all.append((rng.uniform(1.0, 1.6, tot) * (1.0 + dist / R * 0.8)).astype(np.float32))
        H_all.append(np.where(mown, rng.uniform(0.12, 0.2, tot), 1.0).astype(np.float32))
        Y_all.append(rng.uniform(0, 2 * math.pi, tot).astype(np.float32))
        total += tot
        if total > cap:
            break
    if not P_all:
        bpy.data.collections.remove(col)
        return None
    P = np.concatenate(P_all)[:cap]
    I = np.concatenate(I_all)[:cap]
    S = np.concatenate(S_all)[:cap]
    Y = np.concatenate(Y_all)[:cap]
    H = np.concatenate(H_all)[:cap]
    # no grass growing up through rocks, walls or kerbs that sit on the grass mesh
    if os.environ.get("LMU_GRASS_CLIP_CHECK", "1") != "0":
        cov = _covered_points(P, [o for o in track_objs if o.type == "MESH"])
        if cov.any():
            keep = ~cov
            P, I, S, Y, H = P[keep], I[keep], S[keep], Y[keep], H[keep]
        print(f"grass: {int(cov.sum())} clumps dropped under rocks / walls", flush=True)
    me = bpy.data.meshes.new("lmu_grass")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    for nm, vals, typ in (("g_idx", I, "INT"), ("g_scale", S, "FLOAT"), ("g_yaw", Y, "FLOAT"), ("g_h", H, "FLOAT")):
        at = me.attributes.new(nm, typ, "POINT")
        at.data.foreach_set("value", vals)
    ob = bpy.data.objects.new("lmu_grass", me)
    bpy.context.scene.collection.objects.link(ob)
    light_foliage(ob, keep_glossy=False)
    if os.environ.get("LMU_CHEAP_FOLIAGE", "1") != "0":
        # grass far from the camera: solid for bounce / shadow rays
        for o in col.objects:
            if not o.name.endswith("_LOD0"):
                for m in o.data.materials:
                    cheap_cutouts(m)
    ng = bpy.data.node_groups.new("lmu_grass_scatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    m2p = N("GeometryNodeMeshToPoints")
    L(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    ci = N("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N("GeometryNodeInstanceOnPoints")
    L(m2p.outputs["Points"], iop.inputs["Points"])
    L(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True

    def attr(name, typ):
        a_ = N("GeometryNodeInputNamedAttribute")
        a_.data_type = typ
        a_.inputs["Name"].default_value = name
        return [x for x in a_.outputs if x.enabled and x.name == "Attribute"][0]
    L(attr("g_idx", "INT"), iop.inputs["Instance Index"])
    # scale (s, s, s * g_h): mown turf is the same clump cut short
    sc = attr("g_scale", "FLOAT")
    hm = N("ShaderNodeMath")
    hm.operation = "MULTIPLY"
    L(sc, hm.inputs[0])
    L(attr("g_h", "FLOAT"), hm.inputs[1])
    sxyz = N("ShaderNodeCombineXYZ")
    L(sc, sxyz.inputs["X"])
    L(sc, sxyz.inputs["Y"])
    L(hm.outputs[0], sxyz.inputs["Z"])
    L(sxyz.outputs[0], iop.inputs["Scale"])
    cmb = N("ShaderNodeCombineXYZ")
    L(attr("g_yaw", "FLOAT"), cmb.inputs["Z"])
    L(cmb.outputs[0], iop.inputs["Rotation"])
    L(iop.outputs["Instances"], go.inputs["Geometry"])
    ob.modifiers.new("grass", "NODES").node_group = ng
    print(f"grass: {len(P)} 3D clumps within {R:.0f} m of the camera ({len(names)} clump models), "
          f"{int((H < 1).sum())} of them mown short by the track", flush=True)
    return ob


def _pbr_maps(folder):
    """diff / nor_gl / rough files of a Poly Haven texture folder."""
    d = os.path.join(USER_PBR, folder, "textures")
    if not os.path.isdir(d):
        return None
    out = {}
    for f in os.listdir(d):
        fl = f.lower()
        for k in ("diff", "nor_gl", "rough"):
            if f"_{k}_" in fl and "dry" not in fl:
                out[k] = os.path.join(d, f)
    return out if "diff" in out else None


def apply_pbr_detail(nt, bs, base_col, folder, tile_m, strength=0.85, normal=1.0):
    """Box-projected (world space) PBR detail over a game material: colour
    as a normalised multiply on the game's own colour (keeps its tint),
    normal and roughness from the PBR set. Returns the new colour socket."""
    maps = _pbr_maps(folder)
    if not maps:
        return base_col
    N, L = nt.nodes.new, nt.links.new
    g = N("ShaderNodeNewGeometry")
    vm = N("ShaderNodeVectorMath")
    vm.operation = "SCALE"
    L(g.outputs["Position"], vm.inputs[0])
    vm.inputs["Scale"].default_value = 1.0 / tile_m

    def img(path, noncolor):
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(path, check_existing=True)
        if noncolor:
            t.image.colorspace_settings.name = "Non-Color"
        t.projection = "BOX"
        t.projection_blend = 0.3
        L(vm.outputs[0], t.inputs["Vector"])
        return t
    dt = img(maps["diff"], False)
    mean = _img_mean(dt.image)
    k = 1.0 / max(0.05, float(mean.mean())) if mean is not None else 2.0
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.blend_type = "MULTIPLY"
    mx.inputs["Factor"].default_value = 1.0
    L(dt.outputs["Color"], mx.inputs[6])
    mx.inputs[7].default_value = (k, k, k, 1)
    mx2 = N("ShaderNodeMix")
    mx2.data_type = "RGBA"
    mx2.blend_type = "MULTIPLY"
    mx2.inputs["Factor"].default_value = strength
    L(base_col, mx2.inputs[6])
    L(mx.outputs[2], mx2.inputs[7])
    if "nor_gl" in maps:
        nm = img(maps["nor_gl"], True)
        nn = N("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = normal
        L(nm.outputs["Color"], nn.inputs["Color"])
        L(nn.outputs["Normal"], bs.inputs["Normal"])
    if "rough" in maps:
        rt = img(maps["rough"], True)
        L(rt.outputs["Color"], bs.inputs["Roughness"])
    return mx2.outputs[2]


def _backdrop_material():
    """Distant real terrain: forest (dark, clumpy canopy) or fields (lighter,
    patchy) by the mesh's 'forest' attribute, broken up with noise; a canopy
    bump; and aerial perspective - camera rays see through it toward the sky
    behind more the further away it is (so the haze always matches the sky),
    shadows don't."""
    m = bpy.data.materials.get("lmu_backdrop")
    if m:
        return m
    m = bpy.data.materials.new("lmu_backdrop")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    bs = N("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.92
    if bs.inputs.get("Specular IOR Level") is not None:
        bs.inputs["Specular IOR Level"].default_value = 0.15
    at = N("ShaderNodeAttribute")
    at.attribute_type = "GEOMETRY"
    at.attribute_name = "forest"
    pos = N("ShaderNodeNewGeometry")
    # big clumps and fine crowns
    n1 = N("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.004
    n1.inputs["Detail"].default_value = 6.0
    n2 = N("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.08
    n2.inputs["Detail"].default_value = 3.0
    L(pos.outputs["Position"], n1.inputs["Vector"])
    L(pos.outputs["Position"], n2.inputs["Vector"])
    # forest amount, edges broken by the big noise
    fa = N("ShaderNodeMath")
    fa.operation = "ADD"
    L(at.outputs["Fac"], fa.inputs[0])
    nb = N("ShaderNodeMath")
    nb.operation = "MULTIPLY_ADD"
    L(n1.outputs["Fac"], nb.inputs[0])
    nb.inputs[1].default_value = 0.6
    nb.inputs[2].default_value = -0.3
    L(nb.outputs[0], fa.inputs[1])
    fm = N("ShaderNodeMapRange")
    fm.interpolation_type = "SMOOTHSTEP"
    fm.inputs["From Min"].default_value = 0.35
    fm.inputs["From Max"].default_value = 0.6
    L(fa.outputs[0], fm.inputs["Value"])
    forest_c = N("ShaderNodeValToRGB")
    forest_c.color_ramp.elements[0].color = (0.018, 0.032, 0.016, 1)
    forest_c.color_ramp.elements[1].color = (0.045, 0.070, 0.030, 1)
    L(n2.outputs["Fac"], forest_c.inputs["Fac"])
    field_c = N("ShaderNodeValToRGB")
    field_c.color_ramp.elements[0].color = (0.075, 0.110, 0.035, 1)
    field_c.color_ramp.elements[1].color = (0.150, 0.150, 0.070, 1)
    L(n1.outputs["Fac"], field_c.inputs["Fac"])
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    L(fm.outputs["Result"], mix.inputs["Factor"])
    L(field_c.outputs["Color"], mix.inputs[6])
    L(forest_c.outputs["Color"], mix.inputs[7])
    L(mix.outputs[2], bs.inputs["Base Color"])
    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    L(n2.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bs.inputs["Normal"])
    # aerial perspective (camera rays only)
    cam = N("ShaderNodeCameraData")
    hz = N("ShaderNodeMath")
    hz.operation = "MULTIPLY"
    L(cam.outputs["View Distance"], hz.inputs[0])
    hz.inputs[1].default_value = -1.0 / float(os.environ.get("LMU_BACKDROP_HAZE_M", "22000"))
    ex = N("ShaderNodeMath")
    ex.operation = "EXPONENT"
    L(hz.outputs[0], ex.inputs[0])
    inv = N("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 0.9            # never fully gone
    L(ex.outputs[0], inv.inputs[1])
    clampf = N("ShaderNodeClamp")
    L(inv.outputs[0], clampf.inputs["Value"])
    lp = N("ShaderNodeLightPath")
    camf = N("ShaderNodeMath")
    camf.operation = "MULTIPLY"
    L(clampf.outputs[0], camf.inputs[0])
    L(lp.outputs["Is Camera Ray"], camf.inputs[1])
    tr = N("ShaderNodeBsdfTransparent")
    ms = N("ShaderNodeMixShader")
    L(camf.outputs[0], ms.inputs["Fac"])
    L(bs.outputs[0], ms.inputs[1])
    L(tr.outputs[0], ms.inputs[2])
    L(ms.outputs[0], out.inputs["Surface"])
    return m


TREE_MAT_RE = re.compile(r"^(FOLIAGE_TREES?[A-Z0-9_]*|TREE[A-Z0-9]?|FOLIAGE_?0?\d+)$", re.I)
TREE_SKIP_RE = re.compile(r"PALM|HEDGE|BUSH|SHRUB|LINE|GRASS", re.I)


def _tree_library():
    """The LOD'd scanned trees (tools/build_tree_lods.py), each LOD of each
    variant one object in a hidden collection, base at the origin.
    Returns (collection, [(variant, lod, height, width, kind)]) in collection order."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pbr", "trees")
    jf = os.path.join(d, "trees.json")
    if not os.path.exists(jf):
        return None, []
    idx = json.load(open(jf))
    import hashlib
    lods = os.environ.get("LMU_TREE_LODS", "0,1,2")
    key = hashlib.md5(json.dumps([lods, os.environ.get("LMU_CHEAP_FOLIAGE", "1"), bpy.app.version_string, 2, sorted(
        (f, os.path.getsize(os.path.join(d, f)), int(os.path.getmtime(os.path.join(d, f)))) for f in os.listdir(d) if f.endswith((".glb", ".json")) and ".fast." not in f)]).encode()).hexdigest()[:12]
    kept = os.path.join(os.path.expanduser("~/.cache/lmu-replay-studio"), f"tree_library_{key}.blend")
    if os.path.exists(kept):
        try:
            with bpy.data.libraries.load(kept, link=False) as (src, dst):
                dst.collections = ["lmu_tree_lib"]
            col = dst.collections[0]
            bpy.context.scene.collection.children.link(col)
            col.hide_render = col.hide_viewport = True
            info = [(var, lod, idx[var]["height"], idx[var]["width"], idx[var].get("kind", "conifer")) for var in sorted(idx)
                    for lod in [int(x) for x in lods.split(",") if x.strip()] if col.objects.get(f"tree_{var}_lod{lod}")]
            if len(info) == len(col.objects):
                return col, info
            bpy.data.collections.remove(col)
        except Exception as e:  # noqa: BLE001
            print(f"kept tree library not usable ({e}): made again", flush=True)
    col = bpy.data.collections.new("lmu_tree_lib")
    bpy.context.scene.collection.children.link(col)
    lay = bpy.context.view_layer.layer_collection.children[col.name]
    lay.exclude = False
    info = []
    for var in sorted(idx):
        e = idx[var]
        # LMU_TREE_LODS=1,2 skips the heavy LOD0 (CPU previews short on RAM)
        for lod in [int(x) for x in os.environ.get("LMU_TREE_LODS", "0,1,2").split(",") if x.strip()]:
            f = os.path.join(d, e.get(f"lod{lod}", ""))
            if not e.get(f"lod{lod}") or not os.path.exists(f):
                continue
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=f)
            new = [o for o in bpy.data.objects if o not in before]
            meshes = [o for o in new if o.type == "MESH"]
            if not meshes:
                continue
            o = meshes[0]
            for x in new:
                for c in list(x.users_collection):
                    c.objects.unlink(x)
                if x is not o:
                    bpy.data.objects.remove(x)
            o.parent = None
            o.matrix_world = Matrix.Identity(4)
            o.name = f"tree_{var}_lod{lod}"
            col.objects.link(o)
            if lod >= 1:
                # thin dead branches fall apart when decimated: floating
                # specks above the canopy. Drop them from the light versions.
                dead = [k for k, m in enumerate(o.data.materials) if m and "dead" in m.name.lower()]
                if dead:
                    import bmesh
                    bm = bmesh.new()
                    bm.from_mesh(o.data)
                    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in dead], context="FACES")
                    bm.to_mesh(o.data)
                    bm.free()
                # and thin branches melted together into sheets of bark up to a metre wide: big dark triangles hanging in the
                # crown, flashing as the light went over them. A branch is never 8 cm wide this far from the trunk
                me, bark = o.data, [k for k, m in enumerate(o.data.materials) if m and re.search("bark|branch|trunk", m.name, re.I)]
                me.calc_loop_triangles()
                co, lv = np.empty(3 * len(me.vertices), np.float32), np.empty(len(me.loops), np.int32)
                me.vertices.foreach_get("co", co)
                me.loops.foreach_get("vertex_index", lv)
                mi, ls = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32)
                me.polygons.foreach_get("material_index", mi)
                me.polygons.foreach_get("loop_start", ls)
                t = co.reshape(-1, 3)[lv[ls[:, None] + np.arange(3)]]
                side = np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1)
                wide = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / np.maximum(side, 1e-6)
                sheet = np.isin(mi, bark) & (wide > 0.08) & (np.linalg.norm(t.mean(1)[:, :2], axis=1) > 0.5)
                if sheet.any():
                    import bmesh
                    bm = bmesh.new()
                    bm.from_mesh(me)
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.delete(bm, geom=[bm.faces[int(k)] for k in np.flatnonzero(sheet)], context="FACES")
                    bm.to_mesh(me)
                    bm.free()
            for m in o.data.materials:
                if m and m.use_nodes:
                    try:
                        m.blend_method = "HASHED"
                    except Exception:  # noqa: BLE001
                        pass
            if lod >= 1 and os.environ.get("LMU_CHEAP_FOLIAGE", "1") != "0":
                for m in o.data.materials:
                    cheap_cutouts(m)
            info.append((var, lod, e["height"], e["width"], e.get("kind", "conifer")))
    try:
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        bpy.data.libraries.write(kept + ".tmp", {col}, path_remap="ABSOLUTE", fake_user=True, compress=False)
        os.replace(kept + ".tmp", kept)
    except Exception as e:  # noqa: BLE001
        print(f"tree library not kept: {e}", flush=True)
    col.hide_render = True
    col.hide_viewport = True
    return col, info


def flat_trees(lib, P, idx, scale, yaw, cams=None):
    """The far trees (two crossed cards each) as one plain mesh per kind. As copies of an object, a few hundred thousand of
    them were gone through again for every frame of a video (several seconds); a mesh that stands still is sent once."""
    out = []
    for k in np.unique(idx):
        b, sel = lib[k].data, np.flatnonzero(idx == k)
        n, nv, nl, nf = len(sel), len(b.vertices), len(b.loops), len(b.polygons)
        bv, nr, uv = np.empty(nv * 3, np.float32), np.empty(nl * 3, np.float32), np.empty(nl * 2, np.float32)
        ls, lv = np.empty(nf, np.int32), np.empty(nl, np.int32)
        b.vertices.foreach_get("co", bv)
        b.corner_normals.foreach_get("vector", nr)
        b.uv_layers[0].data.foreach_get("uv", uv)
        b.polygons.foreach_get("loop_start", ls)
        b.loops.foreach_get("vertex_index", lv)
        c, d = np.cos(yaw[sel]), np.sin(yaw[sel])
        R = np.zeros((n, 3, 3), np.float32)
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -d, d, c, 1
        V = np.einsum("nij,vj->nvi", R, bv.reshape(-1, 3)) * scale[sel][:, None, None] + P[sel][:, None]
        each = np.arange(n, dtype=np.int32)[:, None]
        me = bpy.data.meshes.new(f"lmu_flat_{lib[k].name}")
        me.vertices.add(n * nv)
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(n * nl)
        me.loops.foreach_set("vertex_index", (lv[None] + each * nv).ravel())
        me.polygons.add(n * nf)
        me.polygons.foreach_set("loop_start", (ls[None] + each * nl).ravel())
        me.uv_layers.new(name=b.uv_layers[0].name).data.foreach_set("uv", np.tile(uv, n))
        me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", np.einsum("nij,vj->nvi", R, nr.reshape(-1, 3)).astype(np.float32).ravel())
        me.update(calc_edges=True)
        for m in b.materials:
            me.materials.append(m)
        ob = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(ob)
        light_foliage(ob)
        if cams is not None and len(cams):
            # how near the nearest one ever gets: its picture is made no sharper than that shows (texture_fit.py). A tree 20
            # pixels high drawn from a 512 pixel picture is a lottery, drawn anew each frame: the woods flickered
            Q = P[sel]
            ob["lmu_near_m"] = float(min(np.linalg.norm(Q - c_, axis=1).min() for c_ in cams[::max(1, len(cams) // 60)]))
        out.append(ob)
    return out


def replace_trees(shot, track_objs):
    """Swap the track's flat billboard trees for scanned 3D trees, on every
    track. Each billboard card (a vertical quad with a tree material) becomes
    1-4 trees standing where it stood, scaled to its height; narrow cards get
    conifers, wide ones the leafy tree. Palms, hedges, bushes and tree-line
    walls are left alone. Trees near the camera path use LOD0, further out
    LOD1, beyond LMU_TREE_CARD_M the baked cards. All one geometry-nodes
    instancer, so every variant is in memory once.
    LMU_TREES=0 keeps the original cards; LMU_TREE_MIN_H (3 m) smallest card replaced."""
    if os.environ.get("LMU_TREES") == "0":
        return None
    col, info = _tree_library()
    if not info:
        return None
    min_h = float(os.environ.get("LMU_TREE_MIN_H", "1.0"))
    near_m = float(os.environ.get("LMU_TREE_LOD0_M", "250"))
    card_m = float(os.environ.get("LMU_TREE_CARD_M", "1200"))
    variants = sorted({v for v, *_ in info})
    vinfo = {v: next(i for i in info if i[0] == v) for v in variants}
    con = [v for v in variants if vinfo[v][4] == "conifer" and vinfo[v][2] > 4.0]
    leafy = [v for v in variants if vinfo[v][4] != "conifer"] or con
    slot = {(v, l): k for k, (v, l, *_ ) in enumerate(info)}
    cam = np.array([cv(c[0:3]) for c in shot.get("camera") or []], dtype=np.float64)
    if len(cam) > 400:
        cam = cam[:: max(1, len(cam) // 400)]
    # only near the camera: further out the game's own dense forest cards read
    # as solid woodland (as the real hills do); scanned pines there look thin
    rep_m = float(os.environ.get("LMU_TREE_REPLACE_M", "0"))   # 0 = every card, at any distance

    def cam_dist(xy):
        if not len(cam):
            return 0.0
        return float(np.sqrt(((cam[:, :2] - xy[None, :2]) ** 2).sum(1)).min())
    P_all, V_all, S_all, R_all = [], [], [], []
    cards = 0
    for o in track_objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mi = [i for i, m in enumerate(o.data.materials) if m and TREE_MAT_RE.match(base_name(m.name)) and not TREE_SKIP_RE.search(m.name)]
        if not mi:
            continue
        me = o.data
        nv, npl = len(me.vertices), len(me.polygons)
        co = np.empty(nv * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(o.matrix_world)
        W = co @ M[:3, :3].T + M[:3, 3]
        pm = np.empty(npl, dtype=np.int32)
        me.polygons.foreach_get("material_index", pm)
        ls = np.empty(npl, dtype=np.int32)
        lt = np.empty(npl, dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        lv = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        sel = np.isin(pm, mi)
        if not sel.any():
            continue
        # vertex islands among the tree faces (label propagation)
        lab = np.arange(nv)
        fl = [lv[ls[i]:ls[i] + lt[i]] for i in np.nonzero(sel)[0]]
        flat = np.concatenate(fl)
        owner = np.repeat(np.arange(len(fl)), [len(x) for x in fl])
        for _ in range(12):
            fm = np.full(len(fl), nv, dtype=np.int64)
            np.minimum.at(fm, owner, lab[flat])
            new = lab.copy()
            np.minimum.at(new, flat, fm[owner])
            if np.array_equal(new, lab):
                break
            lab = new
        used = np.unique(flat)
        roots = lab[used]
        order = np.argsort(roots, kind="stable")
        r_s, u_s = roots[order], used[order]
        cuts = np.nonzero(np.diff(r_s))[0] + 1
        collapse = np.zeros(nv, dtype=bool)
        for grp in np.split(u_s, cuts):
            Q = W[grp]
            h = Q[:, 2].max() - Q[:, 2].min()
            xy = Q[:, :2] - Q[:, :2].mean(0)
            if len(Q) < 3 or h < min_h:
                continue
            # horizontal axis of the card and its width
            ev, evec = np.linalg.eigh(xy.T @ xy)
            ax = evec[:, -1]
            proj = xy @ ax
            w = proj.max() - proj.min()
            if w > h * 3:            # lying flat / ground card
                continue
            if rep_m > 0 and cam_dist(Q[:, :2].mean(0)) > rep_m:
                continue
            cards += 1
            # past ~80 m the game's card stays behind the scanned trees: it
            # fills the gaps between them, so the forest reads dense
            if cam_dist(Q[:, :2].mean(0)) < float(os.environ.get("LMU_TREE_CARD_KEEP_M", "1e9")):
                collapse[grp] = True
            n = int(np.clip(round(w / (0.55 * h)), 1, 4))
            ctr = Q[:, :2].mean(0)
            seed = int(abs(ctr[0] * 7.13 + ctr[1] * 3.71) * 100) & 0x7FFFFFFF
            rng = np.random.default_rng(seed)
            for k in range(n):
                off = ((k + 0.5) / n - 0.5) * w * 0.8 if n > 1 else 0.0
                p = np.array([ctr[0] + ax[0] * off + rng.normal(0, 0.4), ctr[1] + ax[1] * off + rng.normal(0, 0.4), Q[:, 2].min()])
                pool = leafy if w / n > 0.85 * h else con
                v = pool[rng.integers(len(pool))]
                P_all.append(p)
                V_all.append(v)
                S_all.append(h / vinfo[v][2] * rng.uniform(0.9, 1.08))
                R_all.append(rng.uniform(0, 2 * math.pi))
        if collapse.any():
            # flatten the replaced cards to nothing (cheaper than deleting faces)
            c2 = co.copy()
            ids = np.nonzero(collapse)[0]
            c2[ids] = co[ids[0]]
            me.vertices.foreach_set("co", c2.ravel())
            me.update()
    # the studio's placements (tools/tree_placements.py), so the render shows
    # the same trees as the viewport
    pf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pbr", "trees",
                      "placements", f"{shot.get('track_name') or ''}.json")
    if os.path.exists(pf):
        pl = json.load(open(pf))
        vn = pl["variants"]
        keep = [t for t in pl["trees"] if vn[t[3]] in vinfo
                and (rep_m <= 0 or cam_dist(np.array(cv(t[0:3]))) <= rep_m)]
        P_all = [cv(t[0:3]) for t in keep]
        V_all = [vn[t[3]] for t in keep]
        S_all = [t[4] for t in keep]
        R_all = [t[5] for t in keep]
    # forests on the hills: OpenStreetMap's woods (tools/forest_mask.py)
    # filled with trees standing on the terrain, so the slopes read as wooded
    # instead of a wall of tree cards with bare hills behind
    n_fill = 0
    try:
        fp, fv, fs, fr = _forest_fill_points(shot, track_objs, vinfo, con, leafy)
        if len(fp):
            P_all = list(P_all) + [tuple(x) for x in fp]
            V_all = list(V_all) + fv
            S_all = list(S_all) + fs
            R_all = list(R_all) + fr
            n_fill = len(fp)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"forest fill failed: {e}", flush=True)
    # each tree twice: a twin in the same spot, turned at random and a little
    # smaller, so crowns overlap and every tree looks fuller and different
    if P_all and os.environ.get("LMU_TREE_DOUBLE", "1") != "0":
        rng2 = np.random.default_rng(23)
        n0 = len(P_all)
        P_all = list(P_all) + list(P_all)
        V_all = list(V_all) + list(V_all)
        S_all = list(S_all) + [float(x) * rng2.uniform(0.82, 0.97) for x in S_all[:n0]]
        R_all = list(R_all) + [float(r) + rng2.uniform(0.6, 2 * math.pi - 0.6) for r in R_all[:n0]]
    if not P_all:
        bpy.data.collections.remove(col)
        return None
    P = np.array(P_all, dtype=np.float64)
    # level of detail by how big the tree looks through the lens (zoom-aware)
    d = _lens_distance(shot, P)
    # 3D (light version) out to LMU_TREE_3D_M as the lens sees it; flat cards only past that
    lod = np.where(d < near_m * 0.25, 0, np.where(d < float(os.environ.get("LMU_TREE_3D_M", "1200")), 1, 2))
    idx = np.array([slot.get((v, int(l)), slot.get((v, 1), slot.get((v, 0)))) for v, l in zip(V_all, lod)], dtype=np.int32)
    counts, S_all, R_all = [int((lod == k).sum()) for k in range(3)], np.array(S_all, np.float32), np.array(R_all, np.float32)
    if os.environ.get("LMU_FLAT_TREES", "1") != "0":
        far = np.isin(idx, [k for k, (_v, l, *_) in enumerate(info) if l == 2])
        flat_trees(sorted(col.objects, key=lambda o: o.name), P[far], idx[far], S_all[far], R_all[far],
                   np.array([tuple(cv(c_[0:3])) for c_ in shot.get("camera") or []]))
        P, idx, S_all, R_all = P[~far], idx[~far], S_all[~far], R_all[~far]
    me = bpy.data.meshes.new("lmu_trees")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    for name, vals, typ in (("tree_idx", idx, "INT"), ("tree_scale", np.array(S_all, np.float32), "FLOAT"), ("tree_yaw", np.array(R_all, np.float32), "FLOAT")):
        a = me.attributes.new(name, typ, "POINT")
        a.data.foreach_set("value", vals)
    ob = bpy.data.objects.new("lmu_trees", me)
    bpy.context.scene.collection.objects.link(ob)
    light_foliage(ob)
    ng = bpy.data.node_groups.new("lmu_tree_scatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    m2p = N("GeometryNodeMeshToPoints")
    L(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    ci = N("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    ci.transform_space = "ORIGINAL"
    iop = N("GeometryNodeInstanceOnPoints")
    L(m2p.outputs["Points"], iop.inputs["Points"])
    L(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True

    def attr(name, typ):
        a = N("GeometryNodeInputNamedAttribute")
        a.data_type = typ
        a.inputs["Name"].default_value = name
        return [o for o in a.outputs if o.enabled and o.name == "Attribute"][0]
    L(attr("tree_idx", "INT"), iop.inputs["Instance Index"])
    L(attr("tree_scale", "FLOAT"), iop.inputs["Scale"])
    cmb = N("ShaderNodeCombineXYZ")
    L(attr("tree_yaw", "FLOAT"), cmb.inputs["Z"])
    L(cmb.outputs[0], iop.inputs["Rotation"])
    L(iop.outputs["Instances"], go.inputs["Geometry"])
    mod = ob.modifiers.new("trees", "NODES")
    mod.node_group = ng
    # the library objects must sort in 'info' order inside the collection
    names = [f"tree_{v}_lod{l}" for v, l, *_ in info]
    if sorted(names) != names:
        print("tree library order differs from name order; instance picks may be off", flush=True)
    print(f"trees: {cards} billboard cards -> {sum(counts)} scanned trees "
          f"(LOD0 {counts[0]}, LOD1 {counts[1]}, cards {counts[2]}); "
          f"{n_fill} of them filling the woods on the hills", flush=True)
    return ob


def _track_footprint(track_objs, cell=50.0):
    """Grid mask (cell metres) of everywhere the game's own track model has
    geometry: real triangles for the far terrain, bounding boxes for the rest.
    Returns (mask, x0, y0, cell) or None."""
    far, rects = [], []
    for o in track_objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        nm = base_name(o.name).lower()
        if nm.startswith("terrainfar"):
            far.append(o)
            continue
        if "sky" in nm:
            continue
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        xs, ys = [p.x for p in bb], [p.y for p in bb]
        if max(xs) - min(xs) > 4000 or max(ys) - min(ys) > 4000:
            continue
        rects.append((min(xs), min(ys), max(xs), max(ys)))
    pts = []
    for o in far:
        me = o.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(o.matrix_world)
        W = co @ M[:3, :3].T + M[:3, 3]
        n = len(me.polygons)
        ls = np.empty(n, dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        lv = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        pts.append(W[lv, :2])                  # every corner of every face
        # plus face centres so big faces fill their cells
        lt = np.empty(n, dtype=np.int32)
        me.polygons.foreach_get("loop_total", lt)
        if (lt == 3).all():
            pts.append(W[lv].reshape(-1, 3, 3)[:, :, :2].mean(1))
    if not pts and not rects:
        return None
    allx = [r[0] for r in rects] + [r[2] for r in rects]
    ally = [r[1] for r in rects] + [r[3] for r in rects]
    if pts:
        P = np.concatenate(pts)
        allx += [P[:, 0].min(), P[:, 0].max()]
        ally += [P[:, 1].min(), P[:, 1].max()]
    x0, y0 = min(allx) - cell * 2, min(ally) - cell * 2
    nx = int((max(allx) - x0) / cell) + 3
    ny = int((max(ally) - y0) / cell) + 3
    mask = np.zeros((ny, nx), dtype=bool)
    if pts:
        ix = ((P[:, 0] - x0) / cell).astype(int)
        iy = ((P[:, 1] - y0) / cell).astype(int)
        mask[iy, ix] = True
        # far-terrain faces can be several cells wide: close the gaps between corners
        for _ in range(3):
            m2 = mask.copy()
            m2[1:-1, 1:-1] |= (mask[:-2, 1:-1] & mask[2:, 1:-1]) | (mask[1:-1, :-2] & mask[1:-1, 2:])
            mask = m2
    for a, b, c, d in rects:
        mask[int((b - y0) / cell):int((d - y0) / cell) + 1, int((a - x0) / cell):int((c - x0) / cell) + 1] = True
    # fill enclosed holes (the track's own interior)
    from collections import deque
    outside = np.zeros_like(mask)
    q = deque([(0, 0)])
    outside[0, 0] = True
    while q:
        y, x = q.popleft()
        for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= yy < ny and 0 <= xx < nx and not outside[yy, xx] and not mask[yy, xx]:
                outside[yy, xx] = True
                q.append((yy, xx))
    return ~outside, x0, y0, cell


def add_backdrop(shot, track_objs):
    """Real-terrain hills and forest beyond the track model, out to ~24 km
    (models/terrain/<track>_backdrop.npz, tools/build_backdrop.py).
    The game's own terrain keeps its shape everywhere: the backdrop is cut
    away wherever the track model has geometry and only fills in past it
    (dipping just under the game's edge so the seam doesn't show). The game's
    far terrain gets the forest/field colouring (LMU_FAR_TERRAIN_LOOK=game
    keeps its own texture). LMU_BACKDROP=0 turns it all off."""
    if os.environ.get("LMU_BACKDROP") == "0":
        return None
    name = shot.get("track_name") or ""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", f"{name}_backdrop.npz")
    if not name or not os.path.exists(f):
        return None
    d = np.load(f)
    V, T, F = d["verts"].copy(), d["tris"], d["forest"].astype(np.float32)
    fp = _track_footprint(track_objs)
    cut = 0
    if fp is not None:
        mask, x0, y0, cell = fp
        ny, nx = mask.shape
        # distance (cells) from the game's footprint, for the dip at the seam
        dist = np.where(mask, 0, 9999).astype(np.int32)
        for k in range(1, 9):
            grown = np.zeros_like(mask)
            core = dist < k
            grown[1:, :] |= core[:-1, :]; grown[:-1, :] |= core[1:, :]
            grown[:, 1:] |= core[:, :-1]; grown[:, :-1] |= core[:, 1:]
            dist[(dist == 9999) & grown] = k

        def look(x, y, grid, fill):
            ix = ((x - x0) / cell).astype(int)
            iy = ((y - y0) / cell).astype(int)
            ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
            out = np.full(len(x), fill, dtype=grid.dtype)
            out[ok] = grid[iy[ok], ix[ok]]
            return out
        C = V[T].mean(1)
        keep = ~look(C[:, 0], C[:, 1], mask, False)
        cut = int((~keep).sum())
        T = T[keep]
        # vertices next to the footprint sink up to 30 m: the game's edge hides the seam
        dv = look(V[:, 0], V[:, 1], dist, 9999).astype(np.float32)
        sink = np.clip(1.0 - dv / 8.0, 0.0, 1.0) * 30.0
        V[:, 2] -= sink
    me = bpy.data.meshes.new("lmu_backdrop")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(T.size)
    me.loops.foreach_set("vertex_index", T.ravel())
    me.polygons.add(len(T))
    me.polygons.foreach_set("loop_start", np.arange(0, T.size, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(T), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    at = me.attributes.new("forest", "FLOAT", "POINT")
    at.data.foreach_set("value", F)
    me.polygons.foreach_set("use_smooth", np.ones(len(T), dtype=bool))
    mat = _backdrop_material()
    me.materials.append(mat)
    ob = bpy.data.objects.new("lmu_backdrop", me)
    bpy.context.scene.collection.objects.link(ob)
    # the game's far terrain: same shape, forest/field colouring
    painted = 0
    if os.environ.get("LMU_FAR_TERRAIN_LOOK", "backdrop") != "game" and "fgrid" in d:
        g = d["fgrid"].astype(np.float32)
        gx0, gy0, gs = d["fgrid_origin"]
        for o in track_objs:
            if o.type != "MESH" or not base_name(o.name).lower().startswith("terrainfar"):
                continue
            om = o.data
            co = np.empty(len(om.vertices) * 3)
            om.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            M = np.array(o.matrix_world)
            W = co @ M[:3, :3].T + M[:3, 3]
            ix = np.clip(((W[:, 0] - gx0) / gs).astype(int), 0, g.shape[1] - 1)
            iy = np.clip(((W[:, 1] - gy0) / gs).astype(int), 0, g.shape[0] - 1)
            a = om.attributes.get("forest") or om.attributes.new("forest", "FLOAT", "POINT")
            a.data.foreach_set("value", g[iy, ix])
            om.materials.clear()
            om.materials.append(mat)
            painted += 1
    print(f"terrain backdrop: {len(V)} verts, {len(T)} tris past the game's terrain "
          f"({cut} cut where the track model is); game terrain shape untouched, {painted} far-terrain pieces recoloured", flush=True)
    return ob

def _building_materials():
    """Walls (plaster / brick / concrete / cladding by a per-building random,
    storey window bands on non-industrial buildings) and roofs (tile, slate,
    grey flat)."""
    def ramp(nt, src, stops):
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.interpolation = "CONSTANT"
        els = cr.color_ramp.elements
        for i, (pos, col) in enumerate(stops):
            e = els[i] if i < len(els) else els.new(pos)
            e.position = pos
            e.color = col + (1.0,)
        nt.links.new(src, cr.inputs["Fac"])
        return cr.outputs["Color"]

    mats = []
    for kind in ("wall", "roof"):
        m = bpy.data.materials.new(f"lmu_osm_{kind}")
        m.use_nodes = True
        nt = m.node_tree
        bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        L = nt.links.new
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "bcol"
        if kind == "wall":
            col = ramp(nt, at.outputs["Fac"], [
                (0.0, (0.72, 0.68, 0.60)), (0.18, (0.80, 0.78, 0.74)), (0.34, (0.48, 0.30, 0.22)),
                (0.48, (0.62, 0.58, 0.52)), (0.62, (0.55, 0.55, 0.56)), (0.74, (0.82, 0.80, 0.76)),
                (0.86, (0.42, 0.38, 0.33)), (0.94, (0.66, 0.60, 0.48))])
            # storey window bands: local height (hz) and position along the wall
            hz = nt.nodes.new("ShaderNodeAttribute")
            hz.attribute_name = "hz"
            win = nt.nodes.new("ShaderNodeAttribute")
            win.attribute_name = "win"
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            L(geo.outputs["Position"], sep.inputs[0])
            along = nt.nodes.new("ShaderNodeMath")
            along.operation = "ADD"
            L(sep.outputs["X"], along.inputs[0])
            L(sep.outputs["Y"], along.inputs[1])

            def band(sock, period, lo, hi):
                d = nt.nodes.new("ShaderNodeMath")
                d.operation = "DIVIDE"
                L(sock, d.inputs[0])
                d.inputs[1].default_value = period
                fr = nt.nodes.new("ShaderNodeMath")
                fr.operation = "FRACT"
                L(d.outputs[0], fr.inputs[0])
                a = nt.nodes.new("ShaderNodeMath")
                a.operation = "GREATER_THAN"
                L(fr.outputs[0], a.inputs[0])
                a.inputs[1].default_value = lo
                b = nt.nodes.new("ShaderNodeMath")
                b.operation = "LESS_THAN"
                L(fr.outputs[0], b.inputs[0])
                b.inputs[1].default_value = hi
                m_ = nt.nodes.new("ShaderNodeMath")
                m_.operation = "MULTIPLY"
                L(a.outputs[0], m_.inputs[0])
                L(b.outputs[0], m_.inputs[1])
                return m_.outputs[0]
            w1 = band(hz.outputs["Fac"], 3.0, 0.32, 0.78)
            w2 = band(along.outputs[0], 2.9, 0.22, 0.72)
            w = nt.nodes.new("ShaderNodeMath")
            w.operation = "MULTIPLY"
            L(w1, w.inputs[0])
            L(w2, w.inputs[1])
            w3 = nt.nodes.new("ShaderNodeMath")
            w3.operation = "MULTIPLY"
            L(w.outputs[0], w3.inputs[0])
            L(win.outputs["Fac"], w3.inputs[1])
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            L(w3.outputs[0], mx.inputs["Factor"])
            L(col, mx.inputs[6])
            mx.inputs[7].default_value = (0.05, 0.06, 0.07, 1.0)
            L(mx.outputs[2], bs.inputs["Base Color"])
            rr = nt.nodes.new("ShaderNodeMapRange")
            L(w3.outputs[0], rr.inputs["Value"])
            rr.inputs["To Min"].default_value = 0.85
            rr.inputs["To Max"].default_value = 0.15
            L(rr.outputs["Result"], bs.inputs["Roughness"])
        else:
            col = ramp(nt, at.outputs["Fac"], [
                (0.0, (0.36, 0.14, 0.09)), (0.3, (0.17, 0.17, 0.19)), (0.55, (0.45, 0.45, 0.44)),
                (0.75, (0.30, 0.12, 0.08)), (0.9, (0.24, 0.24, 0.25))])
            L(col, bs.inputs["Base Color"])
            bs.inputs["Roughness"].default_value = 0.8
        mats.append(m)
    return mats


def add_osm_buildings(shot, track_objs):
    """Buildings beyond the track model, from OpenStreetMap footprints and
    heights (models/terrain/<track>_buildings.npz, tools/osm_buildings.py),
    each set on the ground under it (the game's terrain or the backdrop).
    LMU_OSM_BUILDINGS=0 turns them off; LMU_OSM_BUILDINGS_M (6000) is the range."""
    if os.environ.get("LMU_OSM_BUILDINGS") == "0":
        return None
    name = shot.get("track_name") or ""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "terrain", f"{name}_buildings.npz")
    if not name or not os.path.exists(f):
        return None
    d = np.load(f)
    V, T, bid, part = d["verts"].copy(), d["tris"], d["bid"], d["part"]
    C, kind, lev = d["centre"], d["kind"], d["levels"]
    rng_m = float(os.environ.get("LMU_OSM_BUILDINGS_M", "6000"))
    cam = _shot_views(shot)[0]
    cams = cam[:, :2] if len(cam) else np.zeros((1, 2))
    dmin = np.min(np.hypot(C[:, 0][:, None] - cams[:, 0][None], C[:, 1][:, None] - cams[:, 1][None]), axis=1)
    keepb = dmin < rng_m
    if not keepb.any():
        return None
    bvhs = _terrain_bvhs(track_objs)
    gz = C[:, 2].astype(np.float64).copy()
    idx = np.nonzero(keepb)[0]
    hit = _ground_z(bvhs, C[idx, :2].astype(np.float64))
    ok = ~np.isnan(hit)
    gz[idx[ok]] = hit[ok]
    vkeep = keepb[bid]
    remap = np.full(len(V), -1, np.int64)
    remap[np.nonzero(vkeep)[0]] = np.arange(int(vkeep.sum()))
    tkeep = vkeep[T].all(1)
    T2 = remap[T[tkeep]].astype(np.int32)
    P2 = part[tkeep]
    hz = V[vkeep, 2].copy()
    V2 = V[vkeep]
    b2 = bid[vkeep]
    V2[:, 2] += gz[b2]
    rnd = np.random.default_rng(11).random(len(C)).astype(np.float32)
    me = bpy.data.meshes.new("lmu_osm_buildings")
    me.vertices.add(len(V2))
    me.vertices.foreach_set("co", V2.ravel())
    me.loops.add(T2.size)
    me.loops.foreach_set("vertex_index", T2.ravel())
    me.polygons.add(len(T2))
    me.polygons.foreach_set("loop_start", np.arange(0, T2.size, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(T2), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    for an, vals in (("bcol", rnd[b2]), ("hz", hz.astype(np.float32)),
                     ("win", (kind[b2] != 2).astype(np.float32))):
        a = me.attributes.new(an, "FLOAT", "POINT")
        a.data.foreach_set("value", vals)
    for m in _building_materials():
        me.materials.append(m)
    me.polygons.foreach_set("material_index", P2.astype(np.int32))
    ob = bpy.data.objects.new("lmu_osm_buildings", me)
    bpy.context.scene.collection.objects.link(ob)
    print(f"OSM buildings: {int(keepb.sum())} within {rng_m:.0f} m ({len(T2)} tris), "
          f"{int(ok.sum())} set on the game/backdrop terrain", flush=True)
    return ob


def fix_track_materials(objs):
    seen = set()
    stats = {"grass": 0, "cut": 0, "blend": 0}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            bsdf = principled(mat)
            if bsdf is None:
                continue
            # coloured specular tints in some exports (Spa: red x2.4 = pink road)
            st = bsdf.inputs.get("Specular Tint")
            if st is not None and not st.is_linked:
                if st.type == "RGBA":
                    st.default_value = (1.0, 1.0, 1.0, 1.0)
                else:
                    st.default_value = 0.0
            nt = mat.node_tree
            lname = base_name(mat.name).lower()
            if (lname.startswith("grass") or lname.startswith("green")) and grass_material(mat, bsdf):
                stats["grass"] += 1
                continue
            link = next((l for l in nt.links if l.to_socket == bsdf.inputs["Base Color"]), None)
            if link is None or link.from_node.type != "TEX_IMAGE" or link.from_node.image is None:
                continue
            tex = link.from_node
            img = tex.image
            w, h = img.size
            if w * h == 0 or w * h > 2048 * 2048:
                continue
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            name = mat.name.lower()
            if px.max() == 0.0:
                if grass_material(mat, bsdf):
                    stats["grass"] += 1
                    continue
                nt.links.remove(link)
                bsdf.inputs["Base Color"].default_value = (0.028, 0.07, 0.016, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.95
                stats["grass"] += 1
                continue
            if any(k in name for k in ROAD_SURFACE) and not any(k in name for k in NOT_SURFACE + OVERLAY):
                al = next((l for l in nt.links if l.to_socket == bsdf.inputs["Alpha"]), None)
                if al:
                    nt.links.remove(al)
                bsdf.inputs["Alpha"].default_value = 1.0
                set_blend(mat, "OPAQUE")
                if road_detail(mat, bsdf):
                    stats["road"] = stats.get("road", 0) + 1
                continue
            clear = float((px[3::4] < 0.5).mean())
            if clear > 0.05 and not any(k in name for k in ROAD):
                if not bsdf.inputs["Alpha"].is_linked:
                    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                mat.use_backface_culling = False
                if any(k in name for k in OVERLAY):
                    set_blend(mat, "BLEND")
                    stats["blend"] += 1
                else:
                    cutout(mat, bsdf, 0.4)
                    stats["cut"] += 1
    print(f"track materials: {stats}", flush=True)


def generated_track_materials(objs):
    """Nicer materials for the OBJ track (asphalt grain, grass variation, kerb colours)."""
    for o in objs:
        for slot in o.material_slots:
            mat = slot.material
            if not mat:
                continue
            mat.use_nodes = True
            bsdf = principled(mat)
            nt = mat.node_tree
            name = base_name(mat.name).lower()
            if name == "kerb":
                attr = nt.nodes.new("ShaderNodeVertexColor")
                nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
                bsdf.inputs["Roughness"].default_value = 0.5
            elif name in ("grass", "terrain", "asphalt"):
                noise = nt.nodes.new("ShaderNodeTexNoise")
                noise.inputs["Scale"].default_value = 0.08 if name != "asphalt" else 40.0
                ramp = nt.nodes.new("ShaderNodeValToRGB")
                nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
                if name == "asphalt":
                    ramp.color_ramp.elements[0].color = (0.035, 0.035, 0.038, 1)
                    ramp.color_ramp.elements[1].color = (0.075, 0.075, 0.08, 1)
                    bsdf.inputs["Roughness"].default_value = 0.85
                else:
                    ramp.color_ramp.elements[0].color = (0.035, 0.11, 0.02, 1)
                    ramp.color_ramp.elements[1].color = (0.08, 0.19, 0.035, 1)
                    bsdf.inputs["Roughness"].default_value = 0.95
                nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
            elif name == "barrier":
                bsdf.inputs["Metallic"].default_value = 0.6
                bsdf.inputs["Roughness"].default_value = 0.35


# ------------------------------------------------------------------ assets

ASSETS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
ROAD_SURFACE = ["asph", "apsh", "road", "tarmac", "track", "pit"]
NOT_SURFACE = ["grass", "grs", "sand", "gravel", "kerb", "curb", "conc", "line", "paint", "logo", "decal",
               "skid", "marble", "dirt", "shadow", "white", "yellow", "red", "blue", "spons"]
_asphalt = {}


def asphalt_images():
    """Poly Haven 'Asphalt Track' (CC0) detail maps, loaded once."""
    if _asphalt:
        return _asphalt
    d = os.path.join(ASSETS, "textures", "asphalt")
    for key, pat in (("diff", "_diff_"), ("rough", "_rough_"), ("nor", "_nor_gl_")):
        f = next((os.path.join(d, x) for x in sorted(os.listdir(d)) if pat in x), None) if os.path.isdir(d) else None
        if not f:
            return {}
        img = bpy.data.images.load(f, check_existing=True)
        if key != "diff":
            img.colorspace_settings.name = "Non-Color"
        _asphalt[key] = img
    img = _asphalt["diff"]
    px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    _asphalt["mean"] = float(px.reshape(-1, 4)[::97, :3].mean())
    return _asphalt


def road_detail(mat, bsdf):
    """World-space asphalt grain on a road material: kills colour casts in the
    original texture (Spa's pink tarmac) and adds real roughness/bump."""
    a = asphalt_images()
    if not a:
        return False
    nt = mat.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.22, 0.22, 0.22)
    nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])

    def tex(img):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        t.projection = "FLAT"
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    diff = tex(a["diff"])
    _, na, nb, nout = mix_rgb(nt, "MULTIPLY", 1.0)
    nt.links.new(diff.outputs["Color"], na)
    k = min(4.0, 0.5 / max(a["mean"], 1e-3))
    nb.default_value = (k, k, k, 1)

    link = next((l for l in nt.links if l.to_socket == bsdf.inputs["Base Color"]), None)
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = 0.3
    if link:
        nt.links.new(link.from_socket, hs.inputs["Color"])
    else:
        hs.inputs["Color"].default_value = bsdf.inputs["Base Color"].default_value
    _, ma, mb, mout = mix_rgb(nt, "MULTIPLY", 0.75)
    nt.links.new(hs.outputs["Color"], ma)
    nt.links.new(nout, mb)
    nt.links.new(mout, bsdf.inputs["Base Color"])

    if not bsdf.inputs["Roughness"].is_linked:
        r = tex(a["rough"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 0.55
        mr.inputs["To Max"].default_value = 0.95
        nt.links.new(r.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    if not bsdf.inputs["Normal"].is_linked:
        n = tex(a["nor"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.6
        nt.links.new(n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return True


_grass = {}


def grass_image():
    """The installed tiling grass texture (models/textures/grass, any *BaseColor*)."""
    if "img" in _grass:
        return _grass["img"]
    _grass["img"] = None
    root = os.path.join(ASSETS, "textures", "grass")
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            fl = f.lower()
            if any(k in fl for k in ("basecolor", "albedo", "diffuse", "color")) and fl.endswith((".jpg", ".jpeg", ".png")):
                _grass["img"] = bpy.data.images.load(os.path.join(dp, f), check_existing=True)
                return _grass["img"]
    return None


def grass_material(mat, bsdf):
    """Replace a track's grass with the tiling grass, mapped in world space
    (~4 m per tile) so it never stretches."""
    img = grass_image()
    if img is None:
        return False
    nt = mat.node_tree
    for l in list(nt.links):
        if l.to_node == bsdf and l.to_socket.name in ("Base Color", "Alpha", "Normal", "Roughness", "Metallic"):
            nt.links.remove(l)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.25, 0.25, 0.25)
    nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    t.projection = "FLAT"
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    # large-scale colour variation so it doesn't read as one repeated tile
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.02
    nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.75, 0.8, 0.65, 1)
    ramp.color_ramp.elements[1].color = (1.1, 1.05, 0.9, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    _, ga, gb, gout = mix_rgb(nt, "MULTIPLY", 1.0)
    nt.links.new(t.outputs["Color"], ga)
    nt.links.new(ramp.outputs["Color"], gb)
    nt.links.new(gout, bsdf.inputs["Base Color"])
    nimg = _grass.get("nor")
    if nimg is None and img is not None:
        d = os.path.dirname(bpy.path.abspath(img.filepath))
        f = next((x for x in sorted(os.listdir(d)) if "normal" in x.lower() and x.lower().endswith((".png", ".jpg"))), None)
        if f:
            nimg = bpy.data.images.load(os.path.join(d, f), check_existing=True)
            nimg.colorspace_settings.name = "Non-Color"
        _grass["nor"] = nimg
    if nimg is not None:
        nt_ = nt.nodes.new("ShaderNodeTexImage")
        nt_.image = nimg
        nt_.projection = "FLAT"
        nt.links.new(mp.outputs["Vector"], nt_.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.8
        nt.links.new(nt_.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Alpha"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.95
    bsdf.inputs["Metallic"].default_value = 0.0
    for key in ("Specular IOR Level", "Specular"):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = 0.15
    set_blend(mat, "OPAQUE")
    return True



CLOUD_DIR = os.path.join(ASSETS, "clouds")


def add_game_clouds(scene, sun, center, coverage=0.7, seed=7):
    """The game's cloud sprites (tools/prep_clouds.py) as camera-facing
    billboards on a ring around the camera, shaded like the game's
    L2CLOUDSV2 shader (Shared/coreshaders/ps30_cloudsV2.psh):
      cloudMap  R = density (albedo gradient, ambient occlusion), G = opacity
      tlrMap    R = lit from the right, G = from the left, B = from the top
      bbfMap    R = lit from the bottom, G = from the back, B = from the front
    light = sum of squared light-direction components x the matching map,
    plus a 'silver lining' when the sun is behind the cloud. Emission +
    transparency: costs almost nothing and casts no shadows.
    sun: unit vector towards the sun."""
    if not os.path.isdir(CLOUD_DIR):
        return 0
    rng = np.random.default_rng(seed)
    kinds = {
        "low": ["CloudThickLower01", "CloudThickLower02", "CloudThinLower01", "CloudThinLower02", "CloudThinLower03"],
        "high": ["CirrusThin01", "CirrusThin02", "CirrusThin03", "CirrusThick01", "CirrusThick02", "CirrusThick03"],
    }
    # material constants from the game's cloud .json files (CloudThickLower01)
    grad_min = (0.792, 0.839, 0.910)
    grad_max = (1.0, 1.0, 1.0)
    default_scalar, narrow_s, narrow_p, wide_s, wide_p = 0.1, 4.0, 2048.0, 1.0, 8.0
    diffuse_clear, ambient_scalar, dir_y_scalar = 1.5, 2.0, 0.5
    bright = float(os.environ.get("LMU_CLOUD_BRIGHT", "2.5"))
    sun_col = (1.0, 0.95, 0.87)
    sky_amb = (0.42, 0.55, 0.78)
    up = mathutils.Vector((0, 0, 1))

    def math_node(nt, op, a, b=None):
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                nt.links.new(v, m.inputs[i])
        return m.outputs[0]

    def material(name, weights, back, day):
        m = bpy.data.materials.new(f"cloud_{name}")
        m.use_nodes = True
        set_blend(m, "BLEND")
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        uv = nt.nodes.new("ShaderNodeTexCoord")

        def chans(kind):
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(os.path.join(CLOUD_DIR, f"{name}_{kind}.png"), check_existing=True)
            t.image.colorspace_settings.name = "Non-Color"
            t.extension = "CLIP"
            nt.links.new(uv.outputs["UV"], t.inputs["Vector"])
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(t.outputs["Color"], sep.inputs["Color"])
            return sep.outputs

        ov, tlr, bbf = chans("cloud_ov"), chans("tlr_ov"), chans("bbf_ov")
        # weights: (right, left, top, bottom, back, front) -> tlr.R, tlr.G, tlr.B, bbf.R, bbf.G, bbf.B
        comb = None
        for sock, w in zip((tlr[0], tlr[1], tlr[2], bbf[0], bbf[1], bbf[2]), weights):
            if w < 1e-4:
                continue
            term = math_node(nt, "MULTIPLY", sock, w)
            comb = term if comb is None else math_node(nt, "ADD", comb, term)
        if comb is None:
            comb = math_node(nt, "ADD", 0.0, 0.0)
        # light = default + (1 - default) * combined + backlight * sqrt(combined)
        light = math_node(nt, "MULTIPLY_ADD", comb, 1.0 - default_scalar)
        light.node.inputs[2].default_value = default_scalar
        if back > 1e-4:
            light = math_node(nt, "ADD", light, math_node(nt, "MULTIPLY", math_node(nt, "SQRT", comb), back))
        # albedo = lerp(min, max, density * combined) ^ 2
        dens = math_node(nt, "MULTIPLY", ov[0], comb)
        alb = nt.nodes.new("ShaderNodeMix")
        alb.data_type = "RGBA"
        alb.inputs["A"].default_value = (*grad_min, 1)
        alb.inputs["B"].default_value = (*grad_max, 1)
        nt.links.new(dens, alb.inputs["Factor"])
        alb2 = nt.nodes.new("ShaderNodeMix")
        alb2.data_type = "RGBA"
        alb2.blend_type = "MULTIPLY"
        alb2.inputs["Factor"].default_value = 1.0
        nt.links.new(alb.outputs["Result"], alb2.inputs["A"])
        nt.links.new(alb.outputs["Result"], alb2.inputs["B"])
        # colour = (sun * diffuse * light / pi + sky ambient * occlusion) * albedo
        sl = math_node(nt, "MULTIPLY", light, diffuse_clear / math.pi * day)
        sun_scaled = nt.nodes.new("ShaderNodeVectorMath")
        sun_scaled.operation = "SCALE"
        sun_scaled.inputs[0].default_value = sun_col
        nt.links.new(sl, sun_scaled.inputs["Scale"])
        occl = math_node(nt, "MULTIPLY", ov[0], ambient_scalar * 0.25 * day)
        amb = nt.nodes.new("ShaderNodeVectorMath")
        amb.operation = "SCALE"
        amb.inputs[0].default_value = sky_amb
        nt.links.new(occl, amb.inputs["Scale"])
        tot = nt.nodes.new("ShaderNodeVectorMath")
        tot.operation = "ADD"
        nt.links.new(sun_scaled.outputs[0], tot.inputs[0])
        nt.links.new(amb.outputs[0], tot.inputs[1])
        col = nt.nodes.new("ShaderNodeVectorMath")
        col.operation = "MULTIPLY"
        nt.links.new(tot.outputs[0], col.inputs[0])
        nt.links.new(alb2.outputs["Result"], col.inputs[1])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = bright
        nt.links.new(col.outputs[0], em.inputs["Color"])
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(ov[1], mix.inputs["Fac"])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        return m

    coverage = float(os.environ.get("LMU_CLOUDS", coverage))
    count = 0
    n_low = int(40 * coverage)
    n_high = int(10 * coverage) + 2
    day = max(0.15, min(1.0, sun.z * 3 + 0.3))
    for layer, n, dist_rng, elev_rng, size_rng in (
            ("high", n_high, (9000, 14000), (14, 35), (7000, 11000)),
            ("low", n_low, (5000, 11000), (3, 14), (2600, 5200))):
        for _ in range(n):
            name = kinds[layer][rng.integers(len(kinds[layer]))]
            az = rng.uniform(0, 2 * math.pi)
            el = math.radians(rng.uniform(*elev_rng))
            dist = rng.uniform(*dist_rng)
            size = rng.uniform(*size_rng)
            dirv = mathutils.Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
            pos = center + dirv * dist
            front = -dirv                       # sprite normal, towards the camera
            right = up.cross(front).normalized()
            top = front.cross(right).normalized()
            # the shader's light vector: x = right, y = front (scaled down), z = top
            lv = mathutils.Vector((sun.dot(right), sun.dot(front) * dir_y_scalar, sun.dot(top))).normalized()
            weights = (lv.x ** 2 if lv.x > 0 else 0.0, lv.x ** 2 if lv.x < 0 else 0.0,
                       lv.z ** 2 if lv.z > 0 else 0.0, lv.z ** 2 if lv.z < 0 else 0.0,
                       lv.y ** 2 if lv.y < 0 else 0.0, lv.y ** 2 if lv.y > 0 else 0.0)
            bf = max(0.0, sun.dot(dirv))        # sun behind the cloud -> silver lining
            back = narrow_s * bf ** narrow_p + wide_s * bf ** wide_p
            m = material(name, weights, back, day)
            me = bpy.data.meshes.new(f"cloud_{name}_{count}")
            me.from_pydata([(-.5, -.5, 0), (.5, -.5, 0), (-.5, .5, 0), (.5, .5, 0)], [], [(0, 1, 3, 2)])
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
            o = bpy.data.objects.new(f"cloud_{name}_{count}", me)
            scene.collection.objects.link(o)
            o.location = pos
            o.scale = (size, size * 0.6, 1)
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = mathutils.Matrix((right, top, front)).transposed().to_quaternion()
            o.data.materials.append(m)
            for attr in ("visible_shadow", "visible_diffuse", "visible_glossy"):
                if hasattr(o, attr):
                    setattr(o, attr, False)
            count += 1
    print(f"game clouds: {count} sprites", flush=True)
    return count


def setup_world(scene, d):
    """Sky: Poly Haven HDRI (CC0) turned so its sun sits where the replay's
    sun is; falls back to the procedural Nishita sky."""
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    wn = world.node_tree
    bg = next(n for n in wn.nodes if n.type == "BACKGROUND")
    game_sky = os.environ.get("LMU_SKY", "game") == "game"
    hd = os.path.join(ASSETS, "hdri")
    files = [] if game_sky else sorted(f for f in os.listdir(hd) if f.endswith((".hdr", ".exr"))) if os.path.isdir(hd) else []
    files.sort(key=lambda f: "puresky" not in f)
    pick = os.environ.get("LMU_HDRI")
    if pick:
        files.sort(key=lambda f: pick not in f)
    if files:
        img = bpy.data.images.load(os.path.join(hd, files[0]), check_existing=True)
        small = img.copy()
        small.scale(256, 128)
        px = np.empty(256 * 128 * 4, dtype=np.float32)
        small.pixels.foreach_get(px)
        lum = px.reshape(128, 256, 4)[:, :, :3].sum(axis=2)
        row, col = np.unravel_index(np.argmax(lum), lum.shape)
        bpy.data.images.remove(small)
        u = (col + 0.5) / 256.0
        a = (u - 0.5) * 2.0 * math.pi            # = atan2(y, -x) of the image sun
        phi_img = math.pi - a                     # = atan2(y, x)
        s = -d
        phi_target = math.atan2(s.y, s.x)
        env = wn.nodes.new("ShaderNodeTexEnvironment")
        env.image = img
        tc = wn.nodes.new("ShaderNodeTexCoord")
        mp = wn.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0, 0, phi_img - phi_target)
        wn.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        wn.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        # full brightness where the camera sees the sky, dimmer as light
        # (the sun lamp already does the direct light)
        lp = wn.nodes.new("ShaderNodeLightPath")
        mix = wn.nodes.new("ShaderNodeMath")
        mix.operation = "MULTIPLY_ADD"
        mix.inputs[1].default_value = 0.6     # camera: 0.4 + 0.6 = 1.0
        mix.inputs[2].default_value = 0.4
        wn.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
        wn.links.new(env.outputs["Color"], bg.inputs["Color"])
        wn.links.new(mix.outputs["Value"], bg.inputs["Strength"])
        print(f"sky: {files[0]} (sun at row {row}, rotated {math.degrees(phi_img - phi_target):.0f} deg)", flush=True)
        return
    sky = wn.nodes.new("ShaderNodeTexSky")
    types = {e.identifier for e in sky.bl_rna.properties["sky_type"].enum_items}
    sky.sky_type = next(t for t in ("MULTIPLE_SCATTERING", "NISHITA", "HOSEK_WILKIE") if t in types)
    sky.sun_disc = False
    el = math.asin(max(-1.0, min(1.0, -d.z)))
    sky.sun_elevation = max(el, math.radians(-8))
    sky.sun_rotation = math.atan2(-d.x, -d.y)
    sky.altitude = 200.0
    wn.links.new(sky.outputs["Color"], bg.inputs["Color"])
    base = float(os.environ.get("LMU_SKY_STRENGTH", "0.15"))
    day = max(0.0, min(1.0, (math.degrees(el) + 4.0) / 12.0))
    clouds = float(scene.get("lmu_clouds", 0.0) or 0.0)
    if day < 1.0:
        # night: the sky model goes black below the horizon; mix in a dim blue
        # night sky (moonlight / light pollution) instead
        night = wn.nodes.new("ShaderNodeRGB")
        night.outputs[0].default_value = (0.012, 0.016, 0.03, 1.0)
        mix = wn.nodes.new("ShaderNodeMixRGB")
        mix.inputs["Fac"].default_value = day
        wn.links.new(night.outputs[0], mix.inputs["Color1"])
        wn.links.new(sky.outputs["Color"], mix.inputs["Color2"])
        wn.links.new(mix.outputs["Color"], bg.inputs["Color"])
    if clouds > 0.5:
        grey = wn.nodes.new("ShaderNodeHueSaturation")
        grey.inputs["Saturation"].default_value = 1.0 - 0.85 * clouds
        src = bg.inputs["Color"].links[0].from_socket
        wn.links.new(src, grey.inputs["Color"])
        wn.links.new(grey.outputs["Color"], bg.inputs["Color"])
    rain = float(scene.get("lmu_rain", 0.0) or 0.0)
    if rain > 0.02:
        # rain: an even, heavy overcast (no blue, no bright sun patch); the
        # zenith a little darker than the horizon
        src = bg.inputs["Color"].links[0].from_socket
        flat = wn.nodes.new("ShaderNodeMixRGB")
        flat.inputs["Fac"].default_value = min(0.92, 0.5 + rain)
        g = 0.55 * (0.15 + 0.85 * day)
        flat.inputs["Color2"].default_value = (g, g * 1.02, g * 1.05, 1.0)
        wn.links.new(src, flat.inputs["Color1"])
        wn.links.new(flat.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = base * (0.15 + 0.85 * day) * (1.0 - 0.45 * clouds) + 0.02 * (1 - day)


# ------------------------------------------------------------------ scene

def is_game_asset(path):
    """Extracted LMU assets: correct materials already, don't 'fix' them."""
    return path.endswith(".blend") or "_full_textured" in path or "/batch_output/Vehicles/" in path


_PRELOADED = {}


def preload_cars(shot):
    """The game cars' files, read while the scene is still empty: with a track in memory (a thousand objects, 2 GB of
    pictures) each one takes five times as long. Their parts get a number behind the name, so the track keeps its plain ones."""
    t0 = time.time()
    for path in dict.fromkeys(c.get("model") for c in shot.get("cars") or []):
        if path and path.endswith(".blend") and os.path.exists(path):
            with bpy.data.libraries.load(path, link=False) as (src, dst):
                dst.objects = list(src.objects)
            _PRELOADED[path] = [o for o in dst.objects if o is not None]
    # (not the pictures: a livery finds the ones it replaces by their file names)
    for kind in ("materials", "meshes", "node_groups", "objects", "lights", "textures"):
        for x in list(getattr(bpy.data, kind)):
            x.name = re.sub(r"\.\d{3}$", "", x.name) + ".001"
    print(f"cars: {len(_PRELOADED)} models read in {time.time() - t0:.1f} s", flush=True)


def load_model(path):
    """Import a .glb, or append every object of a .blend (keeps its lights,
    custom properties and drivers)."""
    if not path.endswith(".blend"):
        return import_gltf(path)
    objs = _PRELOADED.pop(path, None)
    if objs is None:
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        objs = [o for o in dst.objects if o is not None]
    coll = bpy.context.scene.collection
    for o in objs:
        coll.objects.link(o)
    return objs


DRV_VAR = re.compile(r'\["(\w+)"\]')


RAIN_LEVEL = 0.0
WETNESS = 0.0
DAYLIGHT = 1.0


def light_scale(prop, is_lamp, mat=""):
    """The game blends drive their light glass at very high emission (the
    headlight glass at 150x clipped to flat white blobs) and the headlight
    lamps weakly (~28 W). Glass: much lower, a bit more at night (bloom does
    the glow). Lamps: real beams at night."""
    if prop == "headlights":
        return HEADLIGHTS[0] * _light_scale(prop, is_lamp, mat)
    return _light_scale(prop, is_lamp, mat)


HEADLIGHTS = [1.0]   # shot["headlights"] (studio slider), LMU_HEADLIGHTS overrides


def _light_scale(prop, is_lamp, mat=""):
    night = 1.0 - DAYLIGHT
    # wet: tail / rain lights are what you see of a car in spray (onboard
    # footage: sharp red dots with a halo), so they burn brighter
    wetb = 1.0 + 1.5 * min(1.0, 2.0 * max(RAIN_LEVEL, WETNESS))
    if is_lamp:
        return 1.0 + 140.0 * night if prop == "headlights" else (1.0 + 3.0 * night) * wetb
    glow_sprite = "GLO" in mat.upper()
    if glow_sprite:
        # the round "glow" cards in front of the lamps: these made the dots
        return (0.04 + 0.06 * night) if prop == "headlights" else (0.25 + 0.2 * night) * wetb
    # the light units themselves (LED strips, projector clusters): light up whole
    if prop == "headlights":
        return 2.5 + 3.5 * night
    if prop == "rainlight":
        # a bright LED that cuts through spray in daylight
        return (4.0 + 1.0 * night) * wetb
    if prop == "brakelights":
        # light units scale emission by the lens albedo's brightness (made
        # for white LEDs): a dark red tail lens came out at ~1/10th
        return (6.0 + 3.0 * night) * wetb
    return 1.0


def add_glare(scene):
    """Bloom on bright pixels (lights, sun glints), stronger at night."""
    night = 1.0 - DAYLIGHT
    try:
        if hasattr(scene, "compositing_node_group"):
            ng = bpy.data.node_groups.new("lmu_comp", "CompositorNodeTree")
            ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            rl = ng.nodes.new("CompositorNodeRLayers")
            gl = ng.nodes.new("CompositorNodeGlare")
            out = ng.nodes.new("NodeGroupOutput")
            wet = min(1.0, 2.0 * max(RAIN_LEVEL, WETNESS))
            vals = {"Type": "Bloom", "Quality": "High", "Threshold": 1.0 + 1.5 * DAYLIGHT * (1.0 - 0.5 * wet),
                    "Strength": 0.25 + 0.55 * night + 0.3 * wet, "Size": 0.55 + 0.25 * night + 0.1 * wet,
                    # the sun mirrored in clear lacquer is thousands of times brighter than white: by day it laid a coloured
                    # haze over half a car's nose. Lamps at night keep theirs
                    "Clamp": night < 0.9, "Maximum": 12.0 + 400.0 * night ** 2}
            for k, v in vals.items():
                i = gl.inputs.get(k)
                if i is None:
                    continue
                try:
                    i.default_value = v
                except Exception:  # noqa: BLE001
                    pass
            ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
            last = gl.outputs["Image"]
            k = float(os.environ.get("LMU_STARS", "1")) * max(0.0, night - 0.3) / 0.7
            if k > 0.01:
                # headlights burst into stars on a stopped-down lens at night (24h of Spa footage: 6-8 thin
                # rays, longest straight up and down). Only lamps are bright enough, not the lit road.
                for rays, turn, strength in ((4, 90.0, 0.24), (4, 38.0, 0.12)):
                    st = ng.nodes.new("CompositorNodeGlare")
                    st.name = "lmu_star"
                    for key, v in (("Type", "Streaks"), ("Quality", "High"), ("Threshold", 12.0), ("Smoothness", 0.1), ("Clamp", True), ("Maximum", 60.0),
                                   ("Strength", strength * k), ("Saturation", 0.6), ("Streaks", rays), ("Streaks Angle", math.radians(turn)),
                                   ("Iterations", 3), ("Fade", 0.92), ("Color Modulation", 0.12)):
                        i = st.inputs.get(key)
                        if i is not None:
                            try:
                                i.default_value = v
                            except Exception:  # noqa: BLE001
                                pass
                    ng.links.new(last, st.inputs["Image"])
                    last = st.outputs["Image"]
            ng.links.new(last, out.inputs[0])
            scene.compositing_node_group = ng
        else:
            scene.use_nodes = True
            nt = scene.node_tree
            rl = next(n for n in nt.nodes if n.type == "R_LAYERS")
            comp = next(n for n in nt.nodes if n.type == "COMPOSITE")
            gl = nt.nodes.new("CompositorNodeGlare")
            gl.glare_type = "FOG_GLOW"
            gl.threshold = 1.0 + 1.5 * DAYLIGHT
            gl.mix = -0.7 + 0.3 * night
            nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
            nt.links.new(gl.outputs["Image"], comp.inputs["Image"])
        print(f"glare: bloom (night {night:.2f})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"glare failed: {e}", flush=True)

def real_daylight(scene, shot):
    """Sunny scenes came out bright, grey and flat next to real footage. Matched to WEC Spa 2026 (TV) and
    four fan clips: about half a stop darker, a fuller contrast curve, more
    colour. (Motion blur is the studio slider: 0.2 looks right.) The phone and GoPro looks have their own grading.
    LMU_REAL_DAY scales it (0 = off)."""
    k = float(os.environ.get("LMU_REAL_DAY", "1")) * max(0.0, (DAYLIGHT - 0.4) / 0.6) * (1.0 - 0.7 * min(1.0, 2.0 * RAIN_LEVEL))
    if k <= 0.01 or shot.get("look") in ("iphone", "gopro"):
        return
    vs = scene.view_settings
    vs.exposure -= 0.57 * k
    if vs.view_transform == "AgX" and k > 0.5:
        try:
            vs.look = "AgX - Medium High Contrast"
        except TypeError:
            pass
    for nd in scene.compositing_node_group.nodes if getattr(scene, "compositing_node_group", None) else ():
        if nd.type == "HUE_SAT":
            nd.inputs["Saturation"].default_value *= 1.0 + 0.25 * k
    print(f"daylight matched to real footage (x{k:.2f}): exposure {vs.exposure:.2f}, {vs.look}", flush=True)


LOOKS = {
    # exposure: real onboard cameras meter for the cockpit and let outside blow out
    "gopro": {"exposure": 3.6, "distortion": 0.16, "dispersion": 0.012, "saturation": 0.9, "contrast": 5.0,
              "day_exposure": 0.5, "black": 0.004, "noise": 7, "vignette": "PI/4.2", "crf": 21},
    # iPhone held at the track: Smart HDR (AgX keeps highlights, shadows lifted), vivid,
    # over-sharpened, distortion corrected in the phone, light noise reduction grain
    # graded against a real iPhone 17 Pro clip (Dec 14): bright and airy (mean
    # luma ~160/255), shadows lifted, highlights kept, moderate saturation
    "iphone": {"exposure": 2.0, "distortion": 0.0, "dispersion": 0.002, "saturation": 1.1, "contrast": 1.0,
               "agx_look": "Punchy",
               "day_exposure": 0.6, "black": 0.0, "noise": 3, "vignette": None, "crf": 23,
               "tonemap": "AgX", "sharpen": 0.45, "night_tint": 0.3},
    "tv": {"exposure": 4.4, "distortion": 0.0, "dispersion": 0.0, "saturation": 0.85, "contrast": 4.0,
           "day_exposure": 0.2, "black": 0.003, "noise": 4, "vignette": "PI/5", "crf": 27},
}

def _set_in(node, name, value):
    i = node.inputs.get(name)
    if i is not None:
        try:
            i.default_value = value
            return True
        except Exception:  # noqa: BLE001
            pass
    return False


def look_params(look, custom=None):
    """The look's settings: a built-in preset, or the studio's custom profile
    (export.rs CustomLook), translated to the preset table's keys."""
    if look == "custom" and custom:
        c = custom
        deg = float(c.get("vignette_deg", 0.0))
        return {
            "exposure": float(c.get("exposure_night", 3.6)),
            "day_exposure": float(c.get("exposure_day", 0.5)),
            "distortion": float(c.get("distortion", 0.0)),
            "dispersion": float(c.get("dispersion", 0.0)),
            "saturation": float(c.get("saturation", 1.0)),
            "contrast": float(c.get("contrast", 0.0)),
            "black": float(c.get("black", 0.0)),
            "night_tint": float(c.get("night_tint", 1.0)),
            "tonemap": c.get("tonemap", "Standard"),
            "noise": int(c.get("grain", 0)),
            "vignette": f"{deg:.1f}*PI/180" if deg > 0.5 else None,
            "sharpen": float(c.get("sharpen", 0.0)),
            "crf": int(c.get("crf", 18)),
            "bitrate_mbps": float(c.get("bitrate_mbps", 0.0)),
            "preset": c.get("x264_preset", "slow"),
            "pix_fmt": c.get("pix_fmt", "yuv420p"),
        }
    return LOOKS.get(look)


def apply_look(scene, look, custom=None):
    """Real onboard camera: hard-clipping tone curve (low dynamic range),
    cockpit-metered exposure, lens distortion with a little colour fringing,
    crushed blacks, softer saturation and a blue night cast. Grain, vignette
    and compression are added when the video / photo is encoded (finish_look)."""
    L = look_params(look, custom)
    if not L:
        return
    vs = scene.view_settings
    try:
        vs.view_transform = L.get("tonemap", "Standard")
        # AgX on its own is flat and grey; looks can ask for one of its
        # contrast looks (the phone's processed punch)
        want = L.get("agx_look")
        vs.look = "None"
        if want and vs.view_transform == "AgX":
            for nm in (f"AgX - {want}", want):
                try:
                    vs.look = nm
                    break
                except TypeError:
                    continue
    except Exception:  # noqa: BLE001
        pass
    # the big push is for night (cockpit-metered); in daylight the scene is
    # already exposed for the outside and only needs a small lift
    night = 1.0 - DAYLIGHT
    exp = L["exposure"] * night + L.get("day_exposure", 0.5) * DAYLIGHT
    vs.exposure += exp
    try:
        ng = getattr(scene, "compositing_node_group", None)
        if ng is None:
            return
        out = next(n for n in ng.nodes if n.type == "GROUP_OUTPUT")
        src = out.inputs[0].links[0].from_socket if out.inputs[0].is_linked else None
        if src is None:
            return
        chain = []
        ld = ng.nodes.new("CompositorNodeLensdist")
        _set_in(ld, "Distortion", L["distortion"])
        _set_in(ld, "Dispersion", L["dispersion"])
        for attr in ("use_fit", "fit"):
            if hasattr(ld, attr):
                setattr(ld, attr, True)
        if ld.inputs.get("Fit") is not None:
            _set_in(ld, "Fit", True)
        chain.append(ld)
        cv = ng.nodes.new("CompositorNodeCurveRGB")
        _set_in(cv, "Black Level", (L["black"],) * 3 + (1.0,))
        chain.append(cv)
        bc = ng.nodes.new("CompositorNodeBrightContrast")
        _set_in(bc, "Contrast", L["contrast"])
        chain.append(bc)
        hs = ng.nodes.new("CompositorNodeHueSat")
        _set_in(hs, "Saturation", L["saturation"])
        chain.append(hs)
        night = 1.0 - DAYLIGHT
        tint = night * L.get("night_tint", 1.0)
        if night > 0.3 and tint > 0.01:
            # blue night cast (the UV-lit cockpit look): cooler white balance via the RGB curve's white point
            _set_in(cv, "White Level", (1.0 + 0.10 * tint, 1.0 + 0.07 * tint, 1.0 - 0.10 * tint, 1.0))
        prev = src
        for n in chain:
            img_in = n.inputs.get("Image") if n.type != "MIX_RGB" else n.inputs[1]
            ng.links.new(prev, img_in)
            prev = n.outputs.get("Image") or n.outputs[0]
        ng.links.new(prev, out.inputs[0])
        print(f"camera look: {look} ({len(chain)} nodes, exposure +{exp:.2f})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"camera look failed: {e}", flush=True)


def finish_look(look, custom=None):
    """ffmpeg filters for grain + vignette + sharpening, and the encoder
    arguments (quality / bitrate / speed / chroma) of a look."""
    L = look_params(look, custom)
    if not L:
        return None, ["-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"]
    f = []
    if L.get("sharpen", 0.0) > 0.01:
        f.append(f"unsharp=5:5:{L['sharpen']:.2f}:5:5:0")
    if L.get("noise", 0) > 0:
        f.append(f"noise=alls={L['noise']}:allf=t")
    if L.get("vignette"):
        f.append(f"vignette={L['vignette']}")
    enc = ["-preset", L.get("preset", "slow")]
    br = float(L.get("bitrate_mbps", 0.0))
    if br > 0.05:
        # broadcast-style constant bitrate: low values give real compression blocking
        enc += ["-b:v", f"{br:.2f}M", "-maxrate", f"{br:.2f}M", "-bufsize", f"{br * 2:.2f}M"]
    else:
        enc += ["-crf", str(L.get("crf", 18))]
    enc += ["-pix_fmt", L.get("pix_fmt", "yuv420p")]
    return (",".join(f) or None), enc


WET_SKIP = ("grass", "grs", "sand", "gravel", "terrain", "ground", "dirt", "tree", "bush")


def wet_track(objs, rain):
    """Wet asphalt / kerbs / concrete: darker and much glossier (standing water
    shine), grass and gravel left as they are."""
    wet = min(1.0, 0.35 + rain)
    done = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.use_nodes or m.name in done:
                continue
            n = m.name.lower()
            if not any(k in n for k in ROAD) or any(k in n for k in WET_SKIP):
                continue
            done.add(m.name)
            nt = m.node_tree
            for b in [x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"]:
                # roughness x (1 - 0.8 wet)
                r = b.inputs["Roughness"]
                mul = nt.nodes.new("ShaderNodeMath")
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = 1.0 - 0.75 * wet
                if r.is_linked:
                    src = r.links[0].from_socket
                    nt.links.remove(r.links[0])
                    nt.links.new(src, mul.inputs[0])
                else:
                    mul.inputs[0].default_value = r.default_value
                # standing-water patches: world-space noise -> near-mirror spots
                geo = nt.nodes.new("ShaderNodeNewGeometry")
                noi = nt.nodes.new("ShaderNodeTexNoise")
                noi.inputs["Scale"].default_value = 0.35
                noi.inputs["Detail"].default_value = 4.0
                nt.links.new(geo.outputs["Position"], noi.inputs["Vector"])
                ramp = nt.nodes.new("ShaderNodeValToRGB")
                e = ramp.color_ramp.elements
                e[0].position, e[0].color = 0.5 - 0.08 * wet, (1, 1, 1, 1)
                e[1].position, e[1].color = 0.6, (0.12, 0.12, 0.12, 1)
                nt.links.new(noi.outputs["Fac"], ramp.inputs["Fac"])
                pud = nt.nodes.new("ShaderNodeMath")
                pud.operation = "MULTIPLY"
                nt.links.new(mul.outputs[0], pud.inputs[0])
                nt.links.new(ramp.outputs["Color"], pud.inputs[1])
                nt.links.new(pud.outputs[0], r)
                # albedo darker (wet surfaces absorb more)
                c = b.inputs["Base Color"]
                dark = nt.nodes.new("ShaderNodeMixRGB")
                dark.blend_type = "MULTIPLY"
                dark.inputs["Fac"].default_value = 1.0
                v = 1.0 - 0.4 * wet
                dark.inputs["Color2"].default_value = (v, v, v, 1.0)
                if c.is_linked:
                    src = c.links[0].from_socket
                    nt.links.remove(c.links[0])
                    nt.links.new(src, dark.inputs["Color1"])
                else:
                    dark.inputs["Color1"].default_value = c.default_value
                nt.links.new(dark.outputs["Color"], c)
                if b.inputs.get("Specular IOR Level") is not None:
                    b.inputs["Specular IOR Level"].default_value = 0.6
    print(f"wet track: {len(done)} road materials", flush=True)


SPRAY_DENSITY = float(os.environ.get("LMU_SPRAY", "1.1"))


TRACK_LIGHT_W = float(os.environ.get("LMU_TRACK_LIGHT_W", "700"))


CULL_NEAR = float(os.environ.get("LMU_CULL_NEAR", "150"))
CULL_FAR = float(os.environ.get("LMU_CULL_FAR", "2500"))
LIGHT_FAR = float(os.environ.get("LMU_TRACK_LIGHT_FAR", "600"))
CULL_SAMPLES = 240


def view_samples(shot):
    """(frame index, camera pos, inverse rotation, tan half-fov v/h) for up to
    CULL_SAMPLES evenly spaced frames of the shot camera."""
    cf = shot["camera"]
    step = max(1, -(-len(cf) // CULL_SAMPLES))
    asp = float(shot.get("width", 16)) / max(1.0, float(shot.get("height", 9)))
    out = []
    for i in range(0, len(cf), step):
        c = cf[i]
        tv = math.tan(math.radians(c[7]) / 2.0) * 1.1  # sensor_fit VERTICAL
        out.append((i, cv(c[0:3]), cam_q(c[3:7]).inverted(), tv, tv * asp))
    return out, step


def sphere_seen(v, ctr, r, near, far):
    """Sphere (ctr, r) touches the space we keep for this camera sample: all
    of it within `near` (behind the camera too: reflections, mirrors) plus
    the view frustum out to `far`."""
    _, pos, inv, tv, th = v
    d = ctr - pos
    dist = d.length
    if dist - r < near:
        return True
    if dist - r > far:
        return False
    p = inv @ d
    depth = -p.z
    if depth < -r:
        return False
    dp = max(depth, 0.0)
    return abs(p.x) <= dp * th + r * 1.5 and abs(p.y) <= dp * tv + r * 1.5


def keyed_visibility(ob, seen, samples, step, n_frames):
    """Hide `ob` (render) on the frames where no nearby sample sees it; one
    sample of padding either side so nothing pops in at a cut. Returns the
    number of samples it is visible in."""
    m = len(seen)
    vis = [seen[k] or (k > 0 and seen[k - 1]) or (k + 1 < m and seen[k + 1]) for k in range(m)]
    if all(vis):
        return m
    if not any(vis):
        ob.hide_render = True
        ob.hide_viewport = True
        return 0
    prev = None
    for k, v in enumerate(vis):
        if v != prev:
            ob.hide_render = not v
            ob.keyframe_insert("hide_render", frame=samples[k][0] + 1)
            prev = v
    for fc in (ob.animation_data.action.fcurves if hasattr(ob.animation_data.action, "fcurves") else []):
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
    return sum(vis)


def cull_cars(shot):
    """Hide each car (all its objects, lights too) on the frames where it is
    neither within CAR_NEAR m of the camera nor in view within CAR_FAR m, so a
    full grid isn't all on the GPU at once (Cycles only loads what renders)."""
    samples, step = view_samples(shot)
    n = len(shot["camera"])
    near = float(os.environ.get("LMU_CAR_NEAR", "40"))
    # the studio's "Cars within" distance (LMU_CAR_FAR overrides); 350 m for old exports
    far = float(os.environ.get("LMU_CAR_FAR") or shot.get("car_radius") or 350.0)
    total, keyed = 0, 0
    for car in shot["cars"]:
        root = bpy.data.objects.get(f"car_{car['id']}_{car['number']}")
        fr = car.get("frames") or []
        if root is None or not fr:
            continue
        seen = []
        for (i, *_rest) in samples:
            f = fr[i] if i < len(fr) else None
            # a long lens sees cars much further away: the cut-off grows as the
            # lens zooms in (a 2 deg TV lens kept a car 430 m out hidden, Dec 14)
            tv = samples[len(seen)][3]
            far_s = min(5000.0, far * max(1.0, 0.5 / max(tv, 1e-4)))
            seen.append(f is not None and sphere_seen(samples[len(seen)], cv(f[0:3]), 3.0, near, far_s))
        vis = None
        for o in descendants(root):
            if o.hide_render:
                continue  # hidden for good (low-detail copies, ...)
            ad = o.animation_data
            act = ad.action if ad else None
            if act is not None and any(fc.data_path == "hide_render" for fc in getattr(act, "fcurves", [])):
                continue  # already keyed (helmet hidden in its own cockpit shots)
            vis = keyed_visibility(o, seen, samples, step, n)
        total += 1
        if vis is not None and vis < len(seen):
            keyed += 1
    print(f"car cull: {keyed} of {total} cars hidden while out of view", flush=True)


def cull_track(shot, track_objs):
    """EEVEE has no camera culling: hide track objects that are neither near
    the camera (any direction) nor in its view, per frame for videos."""
    samples, step = view_samples(shot)
    n = len(shot["camera"])
    hidden = keyed = 0
    sun = shot.get("sun_dir")
    sun = cv(sun).normalized() if sun and shot.get("sun_elevation", 30.0) > 3.0 else None
    if sun is not None and sun.z > -0.04:
        sun = None
    for o in track_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        cs_ = [o.matrix_world @ Vector(c) for c in o.bound_box]
        ctr = sum(cs_, Vector()) / 8.0
        r = max((c - ctr).length for c in cs_)
        if r > 400.0:  # terrain, big road pieces, backdrops: keep
            continue
        spots = [ctr]
        if sun is not None and r > 1.0:
            # its shadow can fall into the picture from outside: follow it down to the ground
            tall = max(c.z for c in cs_) - min(c.z for c in cs_) + 3.0
            far_ = min(120.0, tall / -sun.z)
            spots += [ctr + sun * (far_ * q) for q in (0.34, 0.67, 1.0)]
        seen = [any(sphere_seen(v, p, r, CULL_NEAR, CULL_FAR) for p in spots) for v in samples]
        k = keyed_visibility(o, seen, samples, step, n)
        if k == 0:
            hidden += 1
        elif k < len(seen):
            keyed += 1
    print(f"view cull: {hidden} track objects hidden, {keyed} shown only part of the time", flush=True)


def add_track_lights(scene, shot, day, overcast):
    """The track's own floodlights / street lights (layout .scn Light= blocks,
    tools/track_lights.py) as point lights, on at dusk, at night and under a
    dark rain sky. View-culled per frame (near the camera in any direction, or
    lighting something in view) so only a handful are live at once."""
    on = max(1.0 - day, 0.45 * overcast * min(1.0, float(scene.get("lmu_rain", 0.0) or 0.0) * 2.0))
    if on < 0.15:
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "track_lights.json")
    try:
        table = json.load(open(path))
    except OSError:
        return
    lights = table.get(shot.get("track_name", ""))
    if not lights:
        return
    samples, step = view_samples(shot)
    n = len(shot["camera"])
    coll = bpy.data.collections.new("track_lights")
    scene.collection.children.link(coll)
    used = shadowed = 0
    peak = [0] * len(samples)
    for i, (x, y, z, rng, inten, r, g, b) in enumerate(lights):
        p = cv((x, y, -z))
        reach = min(120.0, max(30.0, rng * 1.2))
        seen = [sphere_seen(v, p, reach, 60.0, LIGHT_FAR) for v in samples]
        if not any(seen):
            continue
        dmin = min((p - v[1]).length for v in samples)
        ld = bpy.data.lights.new(f"tl_{i}", "POINT")
        ld.color = (r / 255.0, g / 255.0, b / 255.0)
        ld.energy = TRACK_LIGHT_W * inten * on
        ld.shadow_soft_size = 0.4
        ld.use_shadow = dmin < 90.0
        if hasattr(ld, "volume_factor"):
            # floodlights only catch the edge of the spray (it turned into fog)
            ld.volume_factor = 0.2
        shadowed += ld.use_shadow
        if hasattr(ld, "use_custom_distance"):
            ld.use_custom_distance = True
            ld.cutoff_distance = reach
        ob = bpy.data.objects.new(ld.name, ld)
        coll.objects.link(ob)
        ob.location = p
        keyed_visibility(ob, seen, samples, step, n)
        used += 1
        for k, sv in enumerate(seen):
            peak[k] += sv
    print(f"track lights: {used} of {len(lights)} used, at most {max(peak) if peak else 0} at once, "
          f"{shadowed} with shadows, level {on:.2f}", flush=True)


def add_spray(scene, shot, rain, car_paths, frames):
    """Wet-track spray: a misty volume plume behind every car, thick at speed
    and in heavy rain, thin when slow, rolling (animated noise) and fading
    out behind the car and upwards - the 'rooster tail' of real wet races."""
    fps = float(shot["fps"])
    mat0 = bpy.data.materials.new("SPRAY")
    mat0.use_nodes = True
    nt = mat0.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    # fine droplets scatter almost all light: a bright white plume (WEC wet
    # race footage), glowing where the sun or tail lights shine through
    vol.inputs["Color"].default_value = (0.96, 0.97, 0.98, 1.0)
    vol.inputs["Anisotropy"].default_value = 0.25
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    # along the plume (local z: -1 at the car, +1 at the tail) and up (local y)
    along = nt.nodes.new("ShaderNodeMapRange")
    along.inputs["From Min"].default_value = -8.0   # object space: the cone is 16 m long
    along.inputs["From Max"].default_value = 8.0
    along.inputs["To Min"].default_value = 1.0
    along.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], along.inputs["Value"])
    radial = nt.nodes.new("ShaderNodeVectorMath")
    radial.operation = "LENGTH"
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    nt.links.new(comb.outputs[0], radial.inputs[0])
    edge = nt.nodes.new("ShaderNodeMapRange")
    edge.inputs["From Min"].default_value = 0.5
    edge.inputs["From Max"].default_value = 2.6
    edge.inputs["To Min"].default_value = 1.0
    edge.inputs["To Max"].default_value = 0.0
    nt.links.new(radial.outputs["Value"], edge.inputs["Value"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.6
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nmap = nt.nodes.new("ShaderNodeMapRange")
    nmap.inputs["From Min"].default_value = 0.42
    nmap.inputs["From Max"].default_value = 0.72
    nt.links.new(noise.outputs["Fac"], nmap.inputs["Value"])
    # big rolling billows (stretched along the plume) on top of the fine
    # wisps: clumps and gaps instead of an even grey haze
    bmap_v = nt.nodes.new("ShaderNodeMapping")
    bmap_v.inputs["Scale"].default_value = (1.0, 1.0, 0.45)
    nt.links.new(tc.outputs["Object"], bmap_v.inputs["Vector"])
    big = nt.nodes.new("ShaderNodeTexNoise")
    big.name = "billow"
    big.noise_dimensions = "4D"
    big.inputs["Scale"].default_value = 0.55
    big.inputs["Detail"].default_value = 2.0
    big.inputs["Distortion"].default_value = 0.6
    nt.links.new(bmap_v.outputs[0], big.inputs["Vector"])
    bmap = nt.nodes.new("ShaderNodeMapRange")
    bmap.inputs["From Min"].default_value = 0.38
    bmap.inputs["From Max"].default_value = 0.62
    bmap.inputs["To Min"].default_value = 0.0
    bmap.inputs["To Max"].default_value = 1.1
    nt.links.new(big.outputs["Fac"], bmap.inputs["Value"])
    clump = nt.nodes.new("ShaderNodeMath")
    clump.operation = "MULTIPLY"
    nt.links.new(nmap.outputs[0], clump.inputs[0])
    nt.links.new(bmap.outputs[0], clump.inputs[1])
    speed = nt.nodes.new("ShaderNodeValue")
    speed.name = "speed"
    m1 = nt.nodes.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    m2 = nt.nodes.new("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    m3 = nt.nodes.new("ShaderNodeMath")
    m3.operation = "MULTIPLY"
    m4 = nt.nodes.new("ShaderNodeMath")
    m4.operation = "MULTIPLY"
    nt.links.new(along.outputs[0], m1.inputs[0])
    nt.links.new(edge.outputs[0], m1.inputs[1])
    nt.links.new(m1.outputs[0], m2.inputs[0])
    nt.links.new(clump.outputs[0], m2.inputs[1])
    nt.links.new(m2.outputs[0], m3.inputs[0])
    nt.links.new(speed.outputs[0], m3.inputs[1])
    nt.links.new(m3.outputs[0], m4.inputs[0])
    m4.inputs[1].default_value = SPRAY_DENSITY * min(1.0, 0.35 + rain)
    nt.links.new(m4.outputs[0], vol.inputs["Density"])
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    made = 0
    for k, (root, car) in enumerate(CAR_ROOTS):
        if k >= len(car_paths) or len(car_paths[k]) < 2:
            continue
        pth = car_paths[k]
        # speed per frame (m/s), smoothed; spray needs ~60 km/h to build up
        sp = []
        for i in range(len(pth)):
            a, b = pth[max(0, i - 1)], pth[min(len(pth) - 1, i + 1)]
            n = max(1, min(len(pth) - 1, i + 1) - max(0, i - 1))
            sp.append((b - a).length * fps / n)
        sm = []
        acc = sp[0] if sp else 0.0
        for v in sp:
            acc += (v - acc) * 0.15
            sm.append(acc)
        if max(sm) < 12.0:
            continue
        f = [min(1.0, max(0.0, (v - 12.0) / 45.0)) ** 1.3 for v in sm]
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.8, radius2=3.2, depth=16.0)
        cone = bpy.context.object
        cone.name = f"spray_{car['id']}"
        for c in list(cone.users_collection):
            c.objects.unlink(cone)
        scene.collection.objects.link(cone)
        cone.parent = root
        # cone axis (local z) towards the car's rear (+Y), rising ~9 degrees:
        # the plume starts low at the rear tyres and climbs as it spreads
        tilt = math.radians(9.0)
        cone.rotation_euler = (math.radians(-90.0) + tilt, 0.0, 0.0)
        cone.location = Vector((0.0, 2.0 + 8.0 * math.cos(tilt), 0.6 + 8.0 * math.sin(tilt)))
        cone.scale = (1.0, 0.8, 1.0)
        m = mat0.copy()
        cone.data.materials.append(m)
        cone.visible_shadow = False
        animate(m.node_tree, 'nodes["speed"].outputs[0].default_value', [f], frames)
        # rolling mist: move through the noise as the car drives
        w = [i * 0.9 / fps for i in range(len(frames))]
        animate(m.node_tree, f'nodes["{noise.name}"].inputs[1].default_value', [w], frames)
        animate(m.node_tree, 'nodes["billow"].inputs[1].default_value', [[x * 0.35 for x in w]], frames)
        # the spray leaves each rear tyre as a low, wide fan at road level and
        # rolls up into the big plume further back (front view: a wall of mist
        # behind the car at wheel height). Same mesh + material, scaled down.
        for side in (-1.0, 1.0):
            fan = bpy.data.objects.new(f"spray_{car['id']}_fan{'L' if side < 0 else 'R'}", cone.data)
            scene.collection.objects.link(fan)
            fan.parent = root
            ft = math.radians(5.0)
            fan.rotation_euler = (math.radians(-90.0) + ft, 0.0, 0.0)
            fan.scale = (0.85, 0.5, 0.55)
            fan.location = Vector((side * 0.8, 1.2 + 4.4 * math.cos(ft), 0.45 + 4.4 * math.sin(ft)))
            fan.visible_shadow = False
        made += 1
    if made:
        scene["lmu_spray"] = 1
        # finer volume grid so the billows / wisps don't smear into haze
        ee = scene.eevee
        # (volume shadows are per light: far too slow with track lights on 8 GB)
        # Tile 4 / 96 slices at full HD sometimes failed to allocate on the 8 GB
        # card (spray silently missing in about half the renders): coarser grid.
        for k, v in (("volumetric_tile_size", os.environ.get("LMU_VOL_TILE", "8")),
                     ("volumetric_samples", int(os.environ.get("LMU_VOL_SAMPLES", "64")))):
            if hasattr(ee, k):
                try:
                    setattr(ee, k, v)
                except (TypeError, AttributeError):
                    pass
    print(f"spray: {made} car(s)", flush=True)


def add_rain(scene, shot, rain):
    """Falling rain around the camera: thin streaks in a box that follows the
    camera (world-vertical), falling and wrapping seamlessly (two stacked
    tiles + a looping fall), streaked further by motion blur."""
    rng = np.random.default_rng(11)
    W, H = 34.0, 10.0  # box width/depth and tile height (m)
    n = int(2500 + 9000 * rain)
    L, w = 0.32 + 0.3 * rain, 0.0045
    verts, faces = [], []
    for tile in (0, 1):
        xs = rng.uniform(-W / 2, W / 2, n)
        ys = rng.uniform(-W / 2, W / 2, n)
        zs = rng.uniform(0, H, n) + tile * H - H
        for x, y, z in zip(xs, ys, zs):
            if x * x + y * y < 3.0 ** 2:  # clear bubble round the lens
                continue
            a = rng.uniform(0, math.pi)
            dx, dy = math.cos(a) * w, math.sin(a) * w
            i = len(verts)
            verts += [(x - dx, y - dy, z), (x + dx, y + dy, z), (x + dx, y + dy, z + L), (x - dx, y - dy, z + L)]
            faces.append((i, i + 1, i + 2, i + 3))
    me = bpy.data.meshes.new("rain")
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new("rain", me)
    scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("rain")
    mat.use_nodes = True
    nt = mat.node_tree
    for x in list(nt.nodes):
        nt.nodes.remove(x)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    # drops catch the grey sky light: faint pale streaks (glass refracted
    # the dark road and drew black lines in EEVEE)
    gl = nt.nodes.new("ShaderNodeBsdfDiffuse")
    gl.inputs["Color"].default_value = (0.85, 0.87, 0.9, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.12 + 0.12 * rain
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    ob.data.materials.append(mat)
    if hasattr(ob, "visible_shadow"):
        ob.visible_shadow = False
    cam = scene.camera
    c = ob.constraints.new("COPY_LOCATION")
    c.target = cam
    c.use_offset = True
    # fall ~9 m/s, looping every tile height
    fps = shot["fps"]
    period = max(2, int(round(H / 9.0 * fps)))
    ob.location = (0, 0, 0)
    ob.keyframe_insert("location", index=2, frame=1)
    ob.location = (0, 0, -H)
    ob.keyframe_insert("location", index=2, frame=1 + period)
    try:
        ad = ob.animation_data
        curves = ad.action.fcurves if hasattr(ad.action, "fcurves") else \
            ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves
        for fc in curves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
            fc.modifiers.new("CYCLES")
    except Exception as e:  # noqa: BLE001
        print(f"rain loop: {e}", flush=True)
    print(f"rain: {len(faces)} streaks", flush=True)


TAIL_LIGHT = float(os.environ.get("LMU_TAIL", "0.3"))
# stop lamps are ~5x the tail lamps (21 W vs 5 W bulbs; LED clusters the same ratio): at 1.0 vs
# 0.6 braking hardly showed. LMU_BRAKE sets the braking level (tail stays LMU_TAIL)
BRAKE_LIGHT = float(os.environ.get("LMU_BRAKE", "3.0"))


LIGHTS = {}       # shot["lights"] (studio Lights tab)
SHOT_CARS = []    # shot["cars"], for auto flashing


def _car_xyz(car, i):
    fr = car.get("frames") or []
    f = fr[i] if i < len(fr) else None
    return Vector(f[0:3]) if f else None


def flash_starts(car, n, fps, mode, rh):
    """Frames where a headlight flash starts."""
    if mode == "pulse":
        return list(range(int(0.5 * fps), n, int(2.0 * fps)))
    if mode == "replay":
        if not rh or rh[0] != car.get("id"):
            return []
        v = [1 if x > 0.5 else 0 for x in rh[1][:n]]
        out, i = [], 1
        while i < len(v):
            if v[i] != v[i - 1]:
                j = i
                while j < len(v) and v[j] == v[i]:
                    j += 1
                if j < len(v) and (j - i) < 0.9 * fps:  # toggled and back within a second: a flash
                    out.append(i)
                i = j
            else:
                i += 1
        return out
    if mode == "auto":
        # closing up on a car ahead (15-70 m, in front, gaining > 3 m/s)
        out, last = [], -10 ** 9
        step = max(1, int(fps / 6))
        for i in range(step, n - step, step):
            p, p0 = _car_xyz(car, i), _car_xyz(car, i - step)
            if p is None or p0 is None or i - last < 4 * fps:
                continue
            fwd = p - p0
            if fwd.length < 0.05:
                continue
            fwd.normalize()
            for o in SHOT_CARS:
                if o is car:
                    continue
                q, q0 = _car_xyz(o, i), _car_xyz(o, i - step)
                if q is None or q0 is None:
                    continue
                d, d0 = (q - p).length, (q0 - p0).length
                if 15.0 < d < 70.0 and (q - p).normalized().dot(fwd) > 0.95 and (d0 - d) * fps / step > 3.0:
                    out.append(i)
                    last = i
                    break
        return out
    return []


def car_lights(car):
    """This car's lights: the Lights window's own settings for it, else the
    'All cars' ones."""
    L = LIGHTS
    per = (L.get("per_car") or {}).get(str(car.get("id")))
    e = {k: L.get(k, d) for k, d in (("headlights", 1.0), ("tail", 1.0), ("brake", 1.0), ("rain", "auto"),
                                      ("flash", "off"), ("sync", False))}
    e["flashes"] = bool(L.get("flash_all")) or car.get("id") in (L.get("flash_cars") or [])
    if per:
        e.update(per)
        e["flashes"] = True
    return e


def headlight_series(car, n, fps, E=None):
    L = LIGHTS
    E = E or car_lights(car)
    cid = car.get("id")
    k_head = float(E["headlights"])
    rh = L.get("replay_headlights")
    base = [1.0] * n
    if E["sync"] and rh and rh[0] == cid and rh[1]:
        vals = list(rh[1][:n]) + [rh[1][-1]] * max(0, n - len(rh[1]))
        base = [1.0 if v > 0.5 else 0.0 for v in vals]
        print(f"lights: car {cid} headlights synced to the replay ({sum(base) / n:.0%} on)", flush=True)
    mode = E["flash"]
    if mode == "off" or not E["flashes"]:
        return [v * k_head for v in base]
    starts = flash_starts(car, n, fps, mode, rh)
    out = list(base)
    # a double high-beam flash: 0.12 s bright, 0.1 s normal, 0.12 s bright
    on, gap = max(1, int(0.12 * fps)), max(1, int(0.1 * fps))
    for k in starts:
        for a in (k, k + on + gap):
            for i in range(a, min(n, a + on)):
                out[i] = 2.6
    if starts:
        print(f"lights: car {cid} flashes {len(starts)}x ({mode})", flush=True)
    return [v * k_head for v in out]


def light_series(car, frames_n, fps):
    """Per-frame values for the car's light switches, from the replay and
    the studio's Lights tab."""
    E = car_lights(car)
    tail_k, brake_k = float(E["tail"]), float(E["brake"])
    brake = list(car.get("brake") or [0.0] * frames_n)
    # race cars run their tail lights all the time; the brake lights the same
    # LEDs at full (the game blends only switch them on with the brake)
    # by day the tail lamps are only just lit: at full they read as brake lights that never go off
    tail_day = max(0.22, 1.0 - DAYLIGHT, min(1.0, 2.0 * max(RAIN_LEVEL, WETNESS)))
    brake_on = [BRAKE_LIGHT * brake_k if b > 0.25 else TAIL_LIGHT * tail_day * tail_k for b in brake]
    glow, g = [], 0.0
    for b in brake:
        g = min(1.0, g + b * 0.5 / fps) if b > 0.25 else max(0.0, g - 0.12 / fps)
        glow.append(g * brake_k)
    # the rear rain light: on whenever the track is wet (FIA: wet races), or forced
    rmode = E["rain"]
    rl = 1.0 if rmode == "on" else 0.0 if rmode == "off" else (1.0 if RAIN_LEVEL > 0 or WETNESS > 0.08 else 0.0)
    if E is not LIGHTS and (LIGHTS.get("per_car") or {}).get(str(car.get("id"))):
        print(f"lights: car {car.get('id')} has its own lights {({k: E[k] for k in ('headlights', 'tail', 'brake', 'rain', 'flash', 'sync')})}", flush=True)
    return {"headlights": headlight_series(car, frames_n, fps, E), "brakelights": brake_on,
            "rainlight": [rl] * frames_n, "brake_glow": glow, "cockpit": [0.0] * frames_n}


def driver_factor(fc):
    expr = fc.driver.expression.replace(" ", "")
    m = re.match(r"^([-0-9.eE]+)\*v$", expr) or re.match(r"^v\*([-0-9.eE]+)$", expr)
    if m:
        return float(m.group(1))
    return 1.0 if expr == "v" else None


def driver_prop(fc):
    for v in fc.driver.variables:
        for t in v.targets:
            m = DRV_VAR.search(t.data_path or "")
            if m:
                return m.group(1)
    return None


GOBO_H, GOBO_V0, GOBO_V1 = 1.8, -0.7, 0.25    # tan range the gobo covers: +-61 deg, -35..+14 deg


def _gobo_image():
    """Headlight beam pattern, like the photometric picture of an LED
    projector headlight thrown on a wall: a sharp top cutoff with the step up
    on the near side, a blue fringe right at the cutoff edge (projector lens
    colour error), a bright hotspot a little under the horizon made of a few
    overlapping module images, a wide dim flood for the verges, faint lens
    striations and speckle, and a little light above the cutoff. Stored as an
    EXR in ~/.cache so it's file-backed for saved scenes. Pixels: RGB
    intensity, peak ~1, sampled by tan(horizontal), tan(vertical)."""
    img = bpy.data.images.get("lmu_gobo")
    if img is not None and "flux_sr" in img:
        return img
    W, H = 1024, 320
    h = np.linspace(-GOBO_H, GOBO_H, W)[None, :]
    v = np.linspace(GOBO_V0, GOBO_V1, H)[:, None]
    a = np.degrees(np.arctan(h))                          # horizontal deg (+ = right)
    e = np.degrees(np.arctan(v))                          # vertical deg (+ = up)
    rng = np.random.default_rng(7)

    def edge(e_c, width):                                 # 1 below the cutoff line, 0 above
        t = np.clip((e_c - e) / width * 0.5 + 0.5, 0.0, 1.0)
        return t * t * (3 - 2 * t)
    # GT3 endurance lamps: a wide flat-top cutoff (no road-car step, so other
    # drivers aren't blinded), slightly wavy because the lens isn't perfect
    e_c = -0.35 + 0.04 * np.sin(a * 0.35) + 0.02 * np.sin(a * 1.7 + 0.5)
    # vertical: the road at distance d is hit at angle e ~ h/d, so to light
    # the road evenly the intensity has to grow ~1/e^2 toward the cutoff
    # (real lamps: tens of thousands of cd just under it, little at the bumper)
    ve = (0.4 / np.maximum(0.4, -e)) ** 2.7
    t_ = np.clip((-e - 4.0) / 8.0, 0, 1)
    ve = ve * (1.0 - 0.7 * t_ * t_ * (3 - 2 * t_))        # the bonnet area gets less
    # flat and wide with defined sides (the pool on the road is a trapezoid)
    horiz = 0.7 * np.exp(-(a / 21.0) ** 4) + 0.22 * np.exp(-(a / 38.0) ** 2) + 0.08 * np.exp(-(a / 60.0) ** 2)
    # a few LED modules' hotspots overlapping just under the cutoff
    mods = sum(w * np.exp(-((a - da) / sa) ** 2 - ((e + 0.55) / 0.5) ** 2)
               for da, sa, w in ((-3.5, 5.0, 0.5), (0.5, 4.0, 0.7), (4.0, 6.0, 0.45)))
    under = ve * horiz * (1.0 + mods)
    # faint horizontal striations + speckle from the lens / reflector facets
    stri = 1.0 + 0.04 * np.sin(e * 9.0 + 1.3 * np.sin(a * 0.2)) + 0.02 * np.sin(e * 23.0)
    # multi-element LED lens: faint radial Fresnel rings round the hotspot and
    # a micro-hexagon texture
    rr = np.sqrt((a / 2.2) ** 2 + ((e + 1.3) / 1.0) ** 2)
    stri = stri * (1.0 + 0.05 * np.sin(rr * 4.2) * np.exp(-rr / 9.0))
    hx = np.radians(a) * 140.0
    hy = np.radians(e) * 140.0
    hexf = sum(np.cos(hx * math.cos(t) + hy * math.sin(t)) for t in (0.0, 2.094, 4.189)) / 3.0
    stri = stri * (1.0 + 0.035 * hexf)
    spk = 1.0 + 0.05 * rng.standard_normal((H, W)).astype(np.float32)
    k = np.ones(5) / 5
    spk = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, spk)
    spk = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, spk)
    base = under * stri * spk
    # a little stray light above the cutoff (signs, trees) - only up there
    glare = (0.005 * np.exp(-(a / 25.0) ** 2) + 0.0015 * np.exp(-(a / 50.0) ** 2)) \
        * np.exp(-((e - 1.0) / 6.0) ** 2) * np.clip((e + 1.5) / 1.5, 0, 1)
    rgb = np.zeros((H, W, 4), dtype=np.float32)
    # chromatic cutoff: blue edge a touch higher, red lower
    for ch, off in ((0, -0.05), (1, 0.0), (2, 0.13)):
        rgb[..., ch] = base * edge(e_c + off, 0.14) + glare
    rgb[..., 2] += 0.05 * base.max() * np.exp(-((e - e_c - 0.15) / 0.12) ** 2) * (under / under.max())
    # long-throw (high beam / spot) lobe: endurance cars light the road far
    # past the dipped pool - a narrow, intense beam right at the horizon
    hb = base.max() * (1.1 * np.exp(-(a / 6.0) ** 2 - (e / 0.7) ** 2)
                       + 0.25 * np.exp(-(a / 14.0) ** 2 - ((e + 0.2) / 1.2) ** 2)) * stri
    for ch in range(3):
        rgb[..., ch] += hb
    rgb[..., :3] /= rgb[..., 1].max()
    rgb[..., 3] = 1.0
    img = bpy.data.images.new("lmu_gobo", W, H, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgb.ravel())
    try:
        d = os.path.expanduser("~/.cache/lmu-replay-studio")
        os.makedirs(d, exist_ok=True)
        img.filepath_raw = os.path.join(d, "headlight_gobo.exr")
        img.file_format = "OPEN_EXR"
        img.save()
    except Exception as ex:  # noqa: BLE001
        print("gobo save failed:", ex, flush=True)
    img.update()
    # light the pattern sends out, in "steradians at intensity 1"
    dh, dv = 2 * GOBO_H / W, (GOBO_V1 - GOBO_V0) / H
    img["flux_sr"] = float((rgb[..., 1] * dh * dv / (1 + h * h + v * v) ** 1.5).sum())
    return img


def headlight_beam(ld, ob=None):
    """A real headlight beam instead of a round spot cone (Cycles light
    nodes; EEVEE keeps the soft cone): the lamp projects a gobo - a picture
    of a real projector headlight's beam pattern (see _gobo_image) - so the
    road gets a sharp, level cutoff, a hotspot down the road, a wide flood
    on the verges and a little lens structure. LMU_BEAM=0: off,
    LMU_BEAM_GAIN scales it."""
    # same total light as the game's spot cone, concentrated into the beam
    cone_sr = 2 * math.pi * (1 - math.cos(min(ld.spot_size, math.radians(150.0)) / 2)) * (1 - 0.4 * ld.spot_blend)
    ld.spot_size = math.radians(150.0)
    ld.spot_blend = 0.0
    # LMU puts the headlight lamps inside the nose (near the centreline), so
    # with shadows on, the car's own bodywork blocks most of the beam. The
    # game doesn't shadow headlights either.
    if os.environ.get("LMU_BEAM_SHADOW", "0") != "1":
        try:
            ld.use_shadow = False
        except Exception:  # noqa: BLE001
            pass
    ld.use_nodes = True
    nt = ld.node_tree
    for n in list(nt.nodes):
        if n.type not in ("OUTPUT_LIGHT", "EMISSION"):
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_LIGHT")
    em = next((n for n in nt.nodes if n.type == "EMISSION"), None) or nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    N, L = nt.nodes.new, nt.links.new
    # Cycles gives a lamp's "Normal" as the emission direction in the lamp's
    # own space (axis -Z). Up / right come from the car's upright pose, so
    # the cutoff stays level whatever the lamp's roll in the game blend.
    up = Vector((0.0, 1.0, 0.0))
    if ob is not None:
        try:
            up = world_of(ob).to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))
        except Exception:  # noqa: BLE001
            pass
    # the beam is levelled on the car's horizontal forward, not the lamp's
    # axis (game lamps are often aimed a few degrees down)
    up = up.normalized()
    ax = Vector((0.0, 0.0, -1.0))
    fwd = (ax - up * ax.dot(up))
    fwd = fwd.normalized() if fwd.length > 1e-3 else ax
    right = fwd.cross(up).normalized()
    tc = N("ShaderNodeTexCoord")

    def dot(vec):
        d = N("ShaderNodeVectorMath")
        d.operation = "DOT_PRODUCT"
        L(tc.outputs["Normal"], d.inputs[0])
        d.inputs[1].default_value = tuple(vec)
        return d.outputs["Value"]

    def mth(op, a, b=None, v2=None):
        m = N("ShaderNodeMath")
        m.operation = op
        L(a, m.inputs[0])
        if b is not None:
            L(b, m.inputs[1])
        elif v2 is not None:
            m.inputs[1].default_value = v2
        return m.outputs[0]
    f = mth("MAXIMUM", dot(fwd), v2=0.05)
    cx = N("ShaderNodeCombineXYZ")
    L(mth("DIVIDE", dot(right), f), cx.inputs["X"])
    L(mth("DIVIDE", dot(up), f), cx.inputs["Y"])
    mp = N("ShaderNodeMapping")
    mp.vector_type = "POINT"
    mp.inputs["Scale"].default_value = (1.0 / (2 * GOBO_H), 1.0 / (GOBO_V1 - GOBO_V0), 1.0)
    mp.inputs["Location"].default_value = (0.5, -GOBO_V0 / (GOBO_V1 - GOBO_V0), 0.0)
    L(cx.outputs[0], mp.inputs["Vector"])
    tex = N("ShaderNodeTexImage")
    tex.image = _gobo_image()
    tex.extension = "CLIP"
    tex.interpolation = "Linear"
    L(mp.outputs["Vector"], tex.inputs["Vector"])
    tint = N("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    L(tex.outputs["Color"], tint.inputs["A"])
    # LED cool white (~5800 K); LMU_BEAM_K=3000 for yellow endurance lamps
    bb = N("ShaderNodeBlackbody")
    bb.inputs[0].default_value = float(os.environ.get("LMU_BEAM_K", "5800"))
    L(bb.outputs[0], tint.inputs["B"])
    L(tint.outputs["Result"], em.inputs["Color"])
    em.inputs["Strength"].default_value = cone_sr / max(1e-4, tex.image["flux_sr"]) \
        * float(os.environ.get("LMU_BEAM_GAIN", "1.5"))
    if ob is not None and DAYLIGHT < 0.5 and float(os.environ.get("LMU_BEAM_HAZE", "0")) > 0:      # (off: every night look was matched without it)
        try:
            beam_haze(ob, fwd, up, right)
        except Exception as ex:  # noqa: BLE001
            print("beam haze failed:", ex, flush=True)


def _haze_material(fwd, up, right, length):
    """Haze density shaped like the beam itself (the gobo pattern in the
    lamp's space), so it's only there where the headlight shines - no box
    edges, and floodlights have nothing to light outside the beam. Fades in
    over the first few metres (no blown-out blob at the lamp) and out
    toward the far end. One material per lamp orientation."""
    key = "lmu_beam_haze_%s" % "_".join(f"{c:.2f}" for c in tuple(fwd) + tuple(up))
    m = bpy.data.materials.get(key)
    if m:
        return m
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    def mth(op, a, b=None, v2=None):
        n_ = N("ShaderNodeMath")
        n_.operation = op
        L(a, n_.inputs[0])
        if b is not None:
            L(b, n_.inputs[1])
        elif v2 is not None:
            n_.inputs[1].default_value = v2
        return n_.outputs[0]
    out = N("ShaderNodeOutputMaterial")
    sc_ = N("ShaderNodeVolumeScatter")
    sc_.inputs["Anisotropy"].default_value = 0.55        # forward scatter: shafts glow toward the lamp
    tc = N("ShaderNodeTexCoord")                          # haze object space = lamp space

    def dot(vec):
        d = N("ShaderNodeVectorMath")
        d.operation = "DOT_PRODUCT"
        L(tc.outputs["Object"], d.inputs[0])
        d.inputs[1].default_value = tuple(vec)
        return d.outputs["Value"]
    df = dot(fwd)
    f = mth("MAXIMUM", df, v2=0.05)
    cx = N("ShaderNodeCombineXYZ")
    L(mth("DIVIDE", dot(right), f), cx.inputs["X"])
    L(mth("DIVIDE", dot(up), f), cx.inputs["Y"])
    mp = N("ShaderNodeMapping")
    mp.vector_type = "POINT"
    mp.inputs["Scale"].default_value = (1.0 / (2 * GOBO_H), 1.0 / (GOBO_V1 - GOBO_V0), 1.0)
    mp.inputs["Location"].default_value = (0.5, -GOBO_V0 / (GOBO_V1 - GOBO_V0), 0.0)
    L(cx.outputs[0], mp.inputs["Vector"])
    tex = N("ShaderNodeTexImage")
    tex.image = _gobo_image()
    tex.extension = "CLIP"
    L(mp.outputs["Vector"], tex.inputs["Vector"])
    sepc = N("ShaderNodeSeparateColor")
    L(tex.outputs["Color"], sepc.inputs["Color"])
    mask = mth("POWER", mth("MAXIMUM", sepc.outputs["Green"], v2=0.0), v2=0.5)
    near = mth("MINIMUM", mth("DIVIDE", mth("MAXIMUM", df, v2=0.0), v2=3.0), v2=1.0)
    far = mth("MAXIMUM", mth("SUBTRACT", mth("MULTIPLY", df, v2=-1.0 / length), v2=-1.0), v2=0.0)
    geo = N("ShaderNodeNewGeometry")
    nz = N("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 3.0
    L(geo.outputs["Position"], nz.inputs["Vector"])
    mr = N("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.4
    mr.inputs["To Max"].default_value = 1.6
    L(nz.outputs["Fac"], mr.inputs["Value"])
    d = mth("MULTIPLY", mth("MULTIPLY", mask, near), far)
    d = mth("MULTIPLY", d, mr.outputs[0])
    d = mth("MULTIPLY", d, v2=0.004 * float(os.environ.get("LMU_BEAM_HAZE", "1")))
    L(d, sc_.inputs["Density"])
    L(sc_.outputs[0], out.inputs["Volume"])
    return m


def beam_haze(lamp, fwd, up, right):
    """Headlight beams seen from outside: night air always has a little
    dust / moisture, so the beam shows as a shaft coming out of the car.
    A thin scattering volume (a flat wedge round the beam, 40 m long, parented
    to the lamp) lit mostly by the lamp itself. LMU_BEAM_HAZE scales it
    (0 = off); night only."""
    L_ = float(os.environ.get("LMU_BEAM_HAZE_LEN", "40"))
    th, tv0, tv1 = math.tan(math.radians(32)), math.tan(math.radians(-14)), math.tan(math.radians(2.5))
    a0 = fwd * 0.15
    vs = [a0 + right * 0.08 * sx + up * 0.05 * sy for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    far = [fwd * L_ + right * (L_ * th * sx) + up * (L_ * (tv1 if sy > 0 else tv0)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    me = bpy.data.meshes.new("lmu_haze")
    me.from_pydata([tuple(v) for v in vs + far], [],
                   [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    me.validate()
    me.materials.append(_haze_material(fwd, up, right, L_))
    ob = bpy.data.objects.new("fx_beam_haze", me)
    for c in lamp.users_collection:
        c.objects.link(ob)
    ob.parent = lamp
    ob.matrix_parent_inverse.identity()
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    # shaft only while the headlights are on: follow the lamp's power
    ad = lamp.data.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves if hasattr(ad.action, "fcurves") else []:
            if fc.data_path == "energy":
                ks = [(k.co[0], k.co[1]) for k in fc.keyframe_points]
                if ks:
                    fr = np.array([k for k, _ in ks], dtype=np.float32)
                    animate(ob, "hide_render", [[1.0 if v < 1.0 else 0.0 for _, v in ks]], fr, interp="CONSTANT")
                break
    return ob


SHOT_ENGINE = [None]


def bake_car_lights(objs, series, frames):
    """Game car blends drive their lights from switches on the car root via
    drivers. Every copied car would share the template's switches, so turn the
    drivers into per-car keyframes (lights get their own data, glow materials
    a per-car copy). Cockpit lights are removed (tracks light the scene)."""
    mats = {}
    for o in list(objs):
        if o.type == "LIGHT" and o.data.animation_data and o.data.animation_data.drivers:
            fc = o.data.animation_data.drivers[0]
            prop, k = driver_prop(fc), driver_factor(fc)
            if prop == "cockpit" or "cockpit" in o.name.lower():
                bpy.data.objects.remove(o, do_unlink=True)
                continue
            o.data = o.data.copy()
            o.data.animation_data_clear()
            if prop in series and k is not None:
                ks = k * light_scale(prop, True)
                animate(o.data, "energy", [[ks * v for v in series[prop]]], frames)
                if prop == "headlights" and o.data.type == "SPOT":
                    o.data.spot_blend = max(o.data.spot_blend, 0.6)
                    if hasattr(o.data, "shadow_soft_size"):
                        o.data.shadow_soft_size = 0.08
                    # the gobo is a Cycles light shader; EEVEE keeps the game's cone
                    if os.environ.get("LMU_BEAM", "1") != "0" and SHOT_ENGINE[0] in (None, "CYCLES"):
                        headlight_beam(o.data, o)
            continue
        if o.type == "LIGHT" and "cockpit" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            nt = m.node_tree if m and m.use_nodes else None
            if not nt or not nt.animation_data or not nt.animation_data.drivers:
                continue
            if m.name not in mats:
                c = m.copy()
                c.node_tree.animation_data_clear()
                for fc in nt.animation_data.drivers:
                    prop, k = driver_prop(fc), driver_factor(fc)
                    if prop in series and k is not None:
                        # only the big emission multipliers get scaled, not the on/off switches
                        ks = k * light_scale(prop, False, m.name) if abs(k) > 2.0 else k
                        animate(c.node_tree, fc.data_path, [[ks * v for v in series[prop]]], frames)
                mats[m.name] = c
            slot.link = "OBJECT"
            slot.material = mats[m.name]


# ---------------------------------------------------------------- heat effects
# Glowing brake discs, exhaust pops, heat haze: driven by the replay's real
# braking / rpm / throttle / speed. LMU_DISC_GLOW, LMU_FLAMES, LMU_HAZE scale
# them (0 = off).

def _car_series(car, n):
    """(brake, rpm, throttle, speed m/s) per frame, as float arrays of length n."""
    b = np.zeros(n)
    bs = np.array([v if v is not None else 0.0 for v in (car.get("brake") or [])][:n], dtype=np.float64)
    b[:len(bs)] = bs
    rpm, thr, spd = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, e in enumerate((car.get("engine") or [])[:n]):
        if e:
            rpm[i], thr[i], spd[i] = float(e[0]), float(e[1]), float(e[2])
    return b, rpm, thr, spd


def disc_temps(brake, spd, fps, front=True):
    """Brake disc temperature (deg C) per frame: braking heats it (power ~
    brake x speed; the fronts take ~70 % of it), the air cools it, faster at
    speed. A GT3 carbon-steel / iron disc runs ~300-450 C between corners and
    peaks ~700-800 C after a long hard stop (e.g. the end of a long straight)."""
    dt = 1.0 / fps
    heat = 4.2 if front else 2.9
    skin = 3.2 if front else 2.2          # the rubbed faces run 100-200 C over the core while the pads press
    t, f, out = 350.0, 0.0, np.empty(len(spd))
    for i in range(len(spd)):
        tau = 20.0 / (1.0 + spd[i] / 40.0)
        t += heat * brake[i] * spd[i] * dt + (250.0 - t) * dt / tau
        f += (skin * brake[i] * spd[i] - f) * min(1.0, dt / 0.6)
        out[i] = t + f
    return out


def glow_strength(T, k=1.0):
    """How bright a disc at T deg C glows: a dull red you only see in the shade
    from ~430 C, clear in the sun at 600+."""
    return np.clip((np.asarray(T) - 420.0) / 330.0, 0.0, 1.3) ** 1.8 * 2.0 * k


def disc_glow_material(src, name, T, k, frames):
    """Pure glow: adds light by temperature and is invisible when cold. The
    game's DISCGLOW layer is a picture of a red-hot disc; used as paint it was
    orange in the sun with cold brakes and black in the shade with hot ones."""
    img = next((x.image for x in src.node_tree.nodes if x.type == "TEX_IMAGE" and x.image), None)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out, add, tr, em = N("ShaderNodeOutputMaterial"), N("ShaderNodeAddShader"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeEmission")
    bb, kk = N("ShaderNodeBlackbody"), N("ShaderNodeMath")
    bb.name, em.name, kk.name, kk.operation = "lmu_disc_bb", "lmu_disc_em", "lmu_disc_k", "MULTIPLY"
    kk.inputs[0].default_value = 1.0
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"                     # (EEVEE leaves out light on something see-through otherwise)
    if img:
        tx, bw, mu = N("ShaderNodeTexImage"), N("ShaderNodeRGBToBW"), N("ShaderNodeMath")
        tx.image, mu.operation = img, "MULTIPLY"
        L(tx.outputs["Color"], bw.inputs[0])
        L(bw.outputs[0], mu.inputs[0])
        L(tx.outputs["Alpha"], mu.inputs[1])
        nz = N("ShaderNodeMapRange")          # the picture's brightness only shapes the glow (hot band, cooler rim)
        nz.inputs["From Max"].default_value = 0.35
        L(mu.outputs[0], nz.inputs["Value"])
        L(nz.outputs[0], kk.inputs[0])
    else:
        # BMW, Lexus, Ferrari: a bare plate without a picture. A hot ring where the pads run,
        # fading towards the hub and the rim (the plate is centred on the wheel, x is the axle)
        tc, sp, yy, zz, r2 = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath")
        ring = N("ShaderNodeValToRGB")
        yy.operation = zz.operation = "MULTIPLY"
        r2.operation = "ADD"
        rt = N("ShaderNodeMath")
        rt.operation = "SQRT"
        L(tc.outputs["Object"], sp.inputs[0])
        for ax, mm in (("Y", yy), ("Z", zz)):
            L(sp.outputs[ax], mm.inputs[0])
            L(sp.outputs[ax], mm.inputs[1])
        L(yy.outputs[0], r2.inputs[0])
        L(zz.outputs[0], r2.inputs[1])
        L(r2.outputs[0], rt.inputs[0])
        L(rt.outputs[0], ring.inputs[0])
        e = ring.color_ramp.elements
        e[0].position, e[0].color = 0.105, (0, 0, 0, 1)
        e[1].position, e[1].color = 0.2, (0, 0, 0, 1)
        for at, v in ((0.135, 0.22), (0.165, 0.38), (0.188, 0.2)):
            x = e.new(at)
            x.color = (v, v, v, 1)
        L(ring.outputs[0], kk.inputs[0])
    L(kk.outputs[0], em.inputs["Strength"])
    L(bb.outputs[0], em.inputs["Color"])
    L(tr.outputs[0], add.inputs[0])
    L(em.outputs[0], add.inputs[1])
    L(add.outputs[0], out.inputs["Surface"])
    animate(nt, 'nodes["lmu_disc_bb"].inputs[0].default_value', [list(np.asarray(T) + 273.0 + 430.0)], frames)     # cameras show it far more orange than a pure black body
    animate(nt, 'nodes["lmu_disc_k"].inputs[1].default_value', [list(glow_strength(T, k))], frames)
    return m


def brake_disc_glow(objs, car, n, fps, frames):
    """Discs that glow through the rims after hard braking (blackbody colour
    of their temperature). Cars with a DISCGLOW layer glow there; on the
    others the disc's own material gets the glow added."""
    k = float(os.environ.get("LMU_DISC_GLOW", "1.0"))
    brake, _rpm, _thr, spd = _car_series(car, n)
    temps = {True: disc_temps(brake, spd, fps, True), False: disc_temps(brake, spd, fps, False)}
    real = (car.get("health") or {}).get("discs")
    real = real if real is not None and len(real) >= n else None

    def is_front(nm):
        """which temperature a part gets: the corner it's at (0-3) if the replay has them, else front or not"""
        k = next((j for j, w in enumerate((r"lf|fl", r"rf|fr", r"lr|rl", r"rr")) if re.search(rf"(^|_)({w})(_|\d|$|tire|spindle)", nm)), None)
        front = k in (0, 1) if k is not None else "_lf" in nm or "_rf" in nm or "front" in nm or "_f_" in nm
        return ("c", k if k is not None else (0 if front else 2)) if real is not None else front
    if real is not None:
        skin_ = {True: 1.0, False: 1.0}
        for j in range(4):                                  # (the replay has the disc through and through; the rubbed faces run hotter while the pads press)
            f_ = np.zeros(n)
            v_ = 0.0
            for i_ in range(n):
                v_ += ((3.2 if j < 2 else 2.2) * brake[i_] * spd[i_] - v_) * min(1.0, 1 / fps / .6)
                f_[i_] = v_
            temps[("c", j)] = real[:n, j] + f_ * .6
    layer = [(o, sl) for o in objs if o.type == "MESH" for sl in o.material_slots
             if sl.material and sl.material.use_nodes and re.search(r"DISC_?GLOW", sl.material.name, re.I)]
    mats, done = {}, 0
    for o, slot in layer:
        front = is_front(o.name.lower())
        key = (slot.material.name, front)
        if key not in mats:
            mats[key] = disc_glow_material(slot.material, f"lmu_discglow_{front[1] if isinstance(front, tuple) else 'F' if front else 'R'}_{car.get('id')}_{len(mats)}", temps[front], k, frames)
        slot.link = "OBJECT"
        slot.material = mats[key]
        done += 1
    for o in ([] if layer or k <= 0 else objs):
        nm = o.name.lower()
        if o.type != "MESH" or not ("_bd_" in nm or "disc" in nm or "rotor" in nm) or "decal" in nm:
            continue
        front = is_front(nm)
        for slot in o.material_slots:
            m = slot.material
            if not m or not m.use_nodes:
                continue
            key = (m.name, front)
            if key not in mats:
                c = m.copy()
                c.name = f"{m.name}_hot{front[1] if isinstance(front, tuple) else 'F' if front else 'R'}_{car.get('id')}"
                nt = c.node_tree
                out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.is_active_output), None) \
                    or next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL"), None)
                if out is None or not out.inputs["Surface"].links:
                    continue
                src = out.inputs["Surface"].links[0].from_socket
                bsdf = src.node
                mask = bsdf.inputs["Alpha"].links[0].from_socket \
                    if bsdf.type == "BSDF_PRINCIPLED" and "Alpha" in bsdf.inputs and bsdf.inputs["Alpha"].links else None
                bb, em, kk = nt.nodes.new("ShaderNodeBlackbody"), nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeMath")
                bb.name, em.name, kk.name, kk.operation = "lmu_disc_bb", "lmu_disc_em", "lmu_disc_k", "MULTIPLY"
                kk.inputs[0].default_value = 1.0
                if mask is not None:
                    nt.links.new(mask, kk.inputs[0])
                add = nt.nodes.new("ShaderNodeAddShader")
                nt.links.new(kk.outputs[0], em.inputs["Strength"])
                nt.links.new(bb.outputs[0], em.inputs["Color"])
                nt.links.new(src, add.inputs[0])
                nt.links.new(em.outputs[0], add.inputs[1])
                nt.links.new(add.outputs[0], out.inputs["Surface"])
                animate(nt, 'nodes["lmu_disc_bb"].inputs[0].default_value', [list(temps[front] + 273.0)], frames)
                animate(nt, 'nodes["lmu_disc_k"].inputs[1].default_value', [list(glow_strength(temps[front], k))], frames)
                mats[key] = c
            slot.link = "OBJECT"
            slot.material = mats[key]
            done += 1
    if done:
        print(f"disc glow: car {car.get('id')} {done} disc slots, peak {(temps[('c', 0)] if real is not None else temps[True]).max():.0f} C front{' (from the replay)' if real is not None else ''}", flush=True)
    return done


def single_interior(objs):
    """The car blends hold the interior twice in the same place: COCKPIT (for
    the cockpit cameras) and COCKPIT_OUT (a coarser one for outside). Drawn
    together their panels fight, and whole panels flash from frame to frame.
    Removes the coarse twins; returns the objects that are left."""
    def under(o):
        while o.parent:
            o = o.parent
            b = re.sub(r"\.\d+$", "", o.name).upper()
            if b in ("COCKPIT", "COCKPIT_OUT"):
                return b
        return ""
    stem = lambda o: re.sub(r"(_\d+)?_lod\d$", "", re.sub(r"\.\d+$", "", o.name), flags=re.I).lower()
    where = [(o, under(o)) for o in objs if o.type == "MESH"]
    fine = {stem(o) for o, w in where if w == "COCKPIT"}
    coarse = [o for o, w in where if w == "COCKPIT_OUT" and stem(o) in fine and not o.children]
    if not coarse:
        return list(objs)
    gone = {o.as_pointer() for o in coarse}
    left = [o for o in objs if o.as_pointer() not in gone]
    for o in coarse:
        bpy.data.objects.remove(o, do_unlink=True)
    return left


_AXES = {}              # car root -> its forward axis


def _car_axes(root, path, frames_n, fps):
    """The car's forward axis in the root's own frame (from its travel at
    speed), so effects can be placed behind / ahead of it."""
    if root.name in _AXES:
        return _AXES[root.name]
    _AXES[root.name] = None
    P = np.array([tuple(v) for v in path[:frames_n]], dtype=np.float64)
    if len(P) < 4:
        return None
    vel = np.gradient(P, axis=0) * fps
    sp = np.linalg.norm(vel[:, :2], axis=1)
    i = int(np.argmax(sp))
    if sp[i] < 5.0:
        return None
    fr = next((c_["frames"][i] for r_, c_ in CAR_ROOTS if r_ == root and i < len(c_["frames"])), None)
    if fr is None:
        bpy.context.scene.frame_set(i + 1)
        turn = root.matrix_world.to_quaternion()
    else:
        turn = cq(fr[3:7])
    fw = turn.inverted() @ Vector(tuple(vel[i])).normalized()
    fw.normalize()
    _AXES[root.name] = fw
    return fw


def _exhaust_tips(objs, root):
    """Exhaust pipe ends in the root's frame: the polygons of materials named
    like exhausts, the rear-most points of each cluster."""
    pts = []
    for o in objs:
        if o.type != "MESH":
            continue
        idx = [i for i, s in enumerate(o.material_slots)
               if s.material and any(w in s.material.name.lower() for w in ("exhaust", "echap", "exhst", "muffler"))]
        if not idx:
            continue
        M = world_of(o, root)
        for p in o.data.polygons:
            if p.material_index in idx:
                pts.append(M @ p.center)
    return pts


def _flame_material():
    m = bpy.data.materials.get("lmu_fx_flame")
    if m:
        return m
    m = bpy.data.materials.new("lmu_fx_flame")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    # a short pop: blue-white at the pipe, orange further out, fading to nothing
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Generated"], sep.inputs[0])
    ramp = N("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (0.45, 0.6, 1.0, 1.0)
    cr.elements[1].position, cr.elements[1].color = 0.35, (1.0, 0.55, 0.18, 1.0)
    e3 = cr.elements.new(1.0)
    e3.color = (0.8, 0.2, 0.02, 1.0)
    L(sep.outputs["Z"], ramp.inputs[0])
    fade = N("ShaderNodeMath")
    fade.operation = "POWER"
    one = N("ShaderNodeMath")
    one.operation = "SUBTRACT"
    one.inputs[0].default_value = 1.0
    L(sep.outputs["Z"], one.inputs[1])
    L(one.outputs[0], fade.inputs[0])
    fade.inputs[1].default_value = 1.6
    em = N("ShaderNodeEmission")
    em.name = "lmu_flame_em"
    L(ramp.outputs["Color"], em.inputs["Color"])
    mul = N("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.name = "lmu_flame_k"
    # soft, ragged edges: thin where the surface turns away, torn by noise
    lw = N("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    edge = N("ShaderNodeMath")
    edge.operation = "SUBTRACT"
    edge.inputs[0].default_value = 1.0
    L(lw.outputs["Facing"], edge.inputs[1])
    soft = N("ShaderNodeMath")
    soft.operation = "POWER"
    soft.inputs[1].default_value = 2.2
    L(edge.outputs[0], soft.inputs[0])
    nz = N("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 5.0
    nz.inputs["Detail"].default_value = 3.0
    L(tc.outputs["Generated"], nz.inputs["Vector"])
    torn = N("ShaderNodeMapRange")
    torn.inputs["From Min"].default_value, torn.inputs["From Max"].default_value = 0.38, 0.62
    L(nz.outputs["Fac"], torn.inputs["Value"])
    m1 = N("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    L(fade.outputs[0], m1.inputs[0])
    L(soft.outputs[0], m1.inputs[1])
    m2 = N("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    L(m1.outputs[0], m2.inputs[0])
    L(torn.outputs["Result"], m2.inputs[1])
    L(m2.outputs[0], mul.inputs[0])
    mul.inputs[1].default_value = 1.0
    L(mul.outputs[0], em.inputs["Strength"])
    tr = N("ShaderNodeBsdfTransparent")
    add = N("ShaderNodeAddShader")
    L(em.outputs[0], add.inputs[0])
    L(tr.outputs[0], add.inputs[1])
    L(add.outputs[0], out.inputs["Surface"])
    try:
        m.blend_method = "BLEND"
    except Exception:  # noqa: BLE001
        pass
    return m


def flame_events(rpm, thr, spd, brake, fps, rng):
    """Frames where the exhaust pops: some downshifts (rpm jumps up while
    slowing) and big lifts at high rpm. Kept rare and short on purpose."""
    ev = []
    n = len(rpm)
    lag = max(1, int(0.05 * fps))
    i = lag
    while i < n - lag:
        up = rpm[i + lag] - rpm[i - lag]
        slowing = spd[min(n - 1, i + lag)] < spd[i - lag] - 0.2
        if up > 700 and slowing and (brake[i] > 0.2 or thr[i] < 0.2) and spd[i] > 12:
            if rng.random() < 0.22:
                ev.append((i, 1.0))
            i += int(0.25 * fps)
            continue
        if thr[i - lag] > 0.9 and thr[i + lag] < 0.1 and rpm[i] > 6500 and rng.random() < 0.08:
            ev.append((i, 0.6))
            i += int(0.4 * fps)
            continue
        i += 1
    return ev


def game_backfire(objs, root):
    """The game's own backfire meshes (the Camaro) are only shown there for the moment of a pop; left alone they stand
    beside the car as grey blocks. Hides them; returns the pipe ends they mark: (place, way out) in the root's frame."""
    ends = []
    for o in objs:
        if o.type != "MESH" or not ("backfire" in o.name.lower() or any(
                s.material and "backfire" in s.material.name.lower() for s in o.material_slots)):
            continue
        o.hide_render = o.hide_viewport = True
        M, x = o.matrix_local.copy(), o.parent          # up the chain: world matrices may not be up to date yet
        while x is not None and x != root:
            M, x = x.matrix_local @ M, x.parent
        pts = [M @ v.co for v in o.data.vertices]
        if not pts:
            continue
        ax = max(range(2), key=lambda k: max(p[k] for p in pts) - min(p[k] for p in pts))    # across the car
        mid = (max(p[ax] for p in pts) + min(p[ax] for p in pts)) / 2
        for s in (1.0, -1.0):
            half = [p for p in pts if (p[ax] - mid) * s > 0.3]
            if half:
                near = min((p[ax] - mid) * s for p in half)
                tip = [p for p in half if (p[ax] - mid) * s < near + 0.05]
                out = Vector((0, 0, 0))
                out[ax] = s
                ends.append((sum(tip, Vector()) / len(tip), out))
    if ends:
        print(f"game backfire mesh hidden, {len(ends)} pipe(s)", flush=True)
    return ends


def exhaust_flames(scene, objs, root, car, path, n, fps, frames, pipes=()):
    """Small, short exhaust pops (not a flamethrower): a cone at each pipe end
    that flickers for ~0.05-0.1 s on the events above."""
    k = float(os.environ.get("LMU_FLAMES", "1.0"))
    if k <= 0:
        return 0
    tips = _exhaust_tips(objs, root)
    fw = _car_axes(root, path, n, fps)
    if not (tips or pipes) or fw is None:
        return 0
    # the rear-most exhaust points: one or two pipe ends
    back = [] if pipes else [p for p in tips if (p.dot(fw)) < min(q.dot(fw) for q in tips) + 0.06]
    side = fw.cross(Vector((0, 0, 1)))
    ends = []
    for p in sorted(back, key=lambda q: q.dot(side)):
        if not ends or (p - ends[-1][0]).length > 0.12:
            ends.append([p, 1])
        else:
            ends[-1][0] = (ends[-1][0] * ends[-1][1] + p) / (ends[-1][1] + 1)
            ends[-1][1] += 1
    brake, rpm, thr, spd = _car_series(car, n)
    rng = np.random.default_rng(77 + int(car.get("id", 0)))
    ev = flame_events(rpm, thr, spd, brake, fps, rng)
    if not ev:
        return 0
    strength = np.zeros(n)
    length = np.full(n, 0.01)
    for f, a in ev:
        dur = max(2, int(rng.uniform(0.04, 0.1) * fps))
        for j in range(dur):
            if f + j < n:
                fl = float(rng.uniform(0.5, 1.0))          # flicker
                strength[f + j] = max(strength[f + j], a * fl * (1.0 - j / dur) * 25.0 * k)
                length[f + j] = max(length[f + j], a * float(rng.uniform(0.12, 0.3)))
    if pipes:                                   # a big V8 with open side pipes
        length, strength = length * 2.0, strength * 1.5
    mat = _flame_material()
    for e, way in pipes or [(e, -fw) for e, _c in ends[:2]]:
        me, ring = bpy.data.meshes.new("fx_flame"), [2 * math.pi * k_ / 24 for k_ in range(24)]
        # cone base at the pipe, tip 1 unit out along +Z
        me.from_pydata([(q * math.sin(a), q * math.cos(a), z) for q, z in ((0.035, 0.0), (0.006, 1.0)) for a in ring], [],
                       [(k_ + 24, (k_ + 1) % 24 + 24, (k_ + 1) % 24, k_) for k_ in range(24)] + [tuple(range(24)), tuple(range(47, 23, -1))])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(f"fx_flame_{car.get('id')}", me)
        scene.collection.objects.link(ob)
        ob.data.materials.append(mat.copy())
        ob.parent = root
        ob.location = e + way * 0.01
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = way.to_track_quat("Z", "Y")
        if hasattr(ob, "visible_shadow"):
            ob.visible_shadow = False
        nt = ob.data.materials[0].node_tree
        animate(nt, 'nodes["lmu_flame_k"].inputs[1].default_value', [list(strength)], frames, "CONSTANT")
        animate(ob, "scale", [list(np.maximum(0.3, length * 4)), list(np.maximum(0.3, length * 4)), list(length)], frames, "CONSTANT")
        animate(ob, "hide_render", [list((strength <= 0).astype(float))], frames, "CONSTANT")
    print(f"exhaust pops: car {car.get('id')} {len(ev)} pops at {len(pipes or ends[:2])} pipe(s)", flush=True)
    return len(ev)


def _heat_material(strength):
    m = bpy.data.materials.new("lmu_fx_haze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    # air that bends light a little: refraction at IOR 1 through a wobbling
    # normal (animated 4D noise), fading out to plain transparent at the edges
    co = N("ShaderNodeTexCoord")
    nz = N("ShaderNodeTexNoise")
    nz.noise_dimensions = "4D"
    nz.name = "lmu_haze_noise"
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 3.0
    L(co.outputs["Object"], nz.inputs["Vector"])
    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.02
    L(nz.outputs["Fac"], bump.inputs["Height"])
    rf = N("ShaderNodeBsdfRefraction")
    rf.inputs["IOR"].default_value = 1.0
    rf.inputs["Roughness"].default_value = 0.0
    L(bump.outputs["Normal"], rf.inputs["Normal"])
    tr = N("ShaderNodeBsdfTransparent")
    # soft box edges: generated coords 0..1, 1 in the middle, 0 at the faces
    sep = N("ShaderNodeSeparateXYZ")
    L(co.outputs["Generated"], sep.inputs[0])
    f = None
    for ax in ("X", "Y", "Z"):
        a = N("ShaderNodeMath")
        a.operation = "PINGPONG"
        a.inputs[1].default_value = 0.5
        L(sep.outputs[ax], a.inputs[0])
        s = N("ShaderNodeMath")
        s.operation = "MULTIPLY"
        s.use_clamp = True
        s.inputs[1].default_value = 4.0
        L(a.outputs[0], s.inputs[0])
        if f is None:
            f = s
        else:
            mm = N("ShaderNodeMath")
            mm.operation = "MULTIPLY"
            L(f.outputs[0], mm.inputs[0])
            L(s.outputs[0], mm.inputs[1])
            f = mm
    mix = N("ShaderNodeMixShader")
    L(f.outputs[0], mix.inputs[0])
    L(tr.outputs[0], mix.inputs[1])
    L(rf.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs["Surface"])
    return m


def heat_haze(scene, objs, root, car, path, n, fps, frames):
    """Shimmer in the hot air behind the exhausts and over the bonnet vent
    (where the wind tunnel run sends the radiator air): a clear box whose air
    bends light a little, wobbling over time. Cycles only."""
    k = float(os.environ.get("LMU_HAZE", "1.0"))
    if k <= 0 or SHOT_ENGINE[0] not in (None, "CYCLES"):
        return 0
    fw = _car_axes(root, path, n, fps)
    if fw is None:
        return 0
    pts = []
    for o in objs:
        if o.type == "MESH" and len(o.data.vertices) > 50 and "glass" not in o.name.lower():
            M = world_of(o, root)
            vs = o.data.vertices
            step = max(1, len(vs) // 400)
            pts += [M @ vs[i].co for i in range(0, len(vs), step)]
    if len(pts) < 50:
        return 0
    up = Vector((0, 0, 1))
    side = fw.cross(up)
    al = [p.dot(fw) for p in pts]
    front, rear = max(al), min(al)
    zs = [p.z for p in pts]
    z0 = min(zs)
    made = 0
    tips = _exhaust_tips(objs, root)
    boxes = []
    if tips:
        e = sum(tips, Vector()) / len(tips)
        # behind the pipes: rises and spreads a little as it trails
        boxes.append((e - fw * 0.55 + up * 0.08, (0.55, 0.9, 0.35), 0.35))
    # over the bonnet vent: ~0.3 of the length back from the nose, just above the bodywork there
    sl = [p for p in pts if front - 0.85 < p.dot(fw) < front - 0.45 and abs(p.dot(side)) < 0.35]
    if sl:
        zt = max(p.z for p in sl)
        c = fw * (front - 0.65) + up * (zt + 0.12)
        boxes.append((c, (0.6, 0.5, 0.25), 0.25))
    t_ = np.arange(n) / fps
    for c, (w, l, h), s in boxes:
        me = bpy.data.meshes.new("fx_haze")
        k_ = (-0.5, 0.5)
        me.from_pydata([(x, y, z) for x in k_ for y in k_ for z in k_], [],
                       [(0, 1, 3, 2), (2, 3, 7, 6), (6, 7, 5, 4), (4, 5, 1, 0), (2, 6, 4, 0), (7, 3, 1, 5)])
        ob = bpy.data.objects.new(f"fx_haze_{car.get('id')}", me)
        scene.collection.objects.link(ob)
        ob.parent = root
        ob.location = c
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = fw.to_track_quat("Y", "Z")
        ob.scale = (w, l, h)
        mat = _heat_material(s * k)
        ob.data.materials.append(mat)
        for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_volume_scatter"):
            if hasattr(ob, attr):
                setattr(ob, attr, False)
        animate(mat.node_tree, 'nodes["lmu_haze_noise"].inputs["W"].default_value', [list(t_ * 2.5)], frames)
        made += 1
    if made:
        print(f"heat haze: car {car.get('id')} {made} hot-air boxes", flush=True)
    return made


_livery_cache = {}


def _load_livery(path):
    if path not in _livery_cache:
        try:
            _livery_cache[path] = _places().load(path)
        except Exception as e:  # noqa: BLE001
            print(f"livery {path}: {e}", flush=True)
            _livery_cache[path] = None
    return _livery_cache[path]


def l_name(m):
    return next((n.image.name for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), m.name)


def apply_livery(objs, car):
    """Game cars: one shared base model per .gen + a livery.json per entry.
    Show/hide the livery's parts and swap the textures that differ from the
    base's default livery (images in the base are named after their files)."""
    liv = _load_livery(car["livery"]) if car.get("livery") else None
    if not liv:
        return
    ldir = os.path.dirname(car["livery"])
    default = _load_livery(car["default_livery"]) if car.get("default_livery") else None
    show, hide = set(liv.get("show_meshes", [])), set(liv.get("hide_meshes", []))
    for o in objs:
        n = base_name(o.name)
        if n in hide:
            o.hide_render = o.hide_viewport = True
        elif n in show and o.get("lmu_rim_variant", "sharp") == "sharp":
            o.hide_render = o.hide_viewport = False
    # image swaps: default livery file name -> this livery's file
    swap = {}
    for mname, m in (liv.get("materials") or {}).items():
        for role, t in (m.get("textures") or {}).items():
            if t.get("same_as_base", True) or not t.get("file"):
                continue
            old = None
            if default:
                dt = ((default.get("materials") or {}).get(mname) or {}).get("textures", {}).get(role)
                old = os.path.basename(dt["file"]) if dt and dt.get("file") else None
            new = os.path.join(ldir, t["file"])
            if old and os.path.exists(new):
                swap[(mname, old)] = new
    finish = os.path.join(ldir, "finish.png")
    if not swap and not os.path.exists(finish):
        return
    done = {}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.use_nodes:
                continue
            mname = base_name(m.name)
            hits = [(n, swap[(mname, n.image.name)]) for n in m.node_tree.nodes
                    if n.type == "TEX_IMAGE" and n.image and (mname, n.image.name) in swap]
            if not hits:
                continue
            if m.name not in done:
                c = m.copy()
                for n in c.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image and (mname, n.image.name) in swap:
                        img = bpy.data.images.load(swap[(mname, n.image.name)], check_existing=True)
                        img.colorspace_settings.name = n.image.colorspace_settings.name
                        n.image = img
                # the picture's alpha says where the bodywork lights up. A team's own picture without any alpha would light up the whole car
                for l in list(c.node_tree.links):
                    if l.from_node.type == "TEX_IMAGE" and l.from_socket.name == "Alpha" and l.from_node.image and l.from_node.image.size[0] and l.from_node.image.depth in (8, 16, 24, 48) \
                            and (l.to_socket.name == "Emission Strength" or l.to_node.type == "MATH" and any(q.to_socket.name == "Emission Strength" for q in l.to_node.outputs[0].links)):
                        s_ = l.to_socket
                        c.node_tree.links.remove(l)
                        s_.default_value = 0.0
                        print(f"livery: {l_name(c)} has no alpha, so nothing of it lights up", flush=True)
                done[m.name] = c
            slot.link = "OBJECT"
            slot.material = done[m.name]
    # custom liveries: paint finishes from the region map (matte / metallic / carbon / chrome)
    if os.path.exists(finish):
        img = bpy.data.images.load(finish, check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        for c in set(done.values()):
            if base_name(c.name).split(".")[0].upper() != "WCCARBODY" and "WCCARBODY" not in c.name.upper():
                continue
            apply_finish(c, img)



_STANDINS = None
_STANDIN_DONE = set()


def _standin_table():
    global _STANDINS
    if _STANDINS is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "standins.json")
        try:
            _STANDINS = json.load(open(p))
        except Exception:
            _STANDINS = {}
    return _STANDINS


def _standin_image(kind, part):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "standin",
                     f"{kind}_{part}.png")
    name = f"standin_{kind}_{part}"
    img = bpy.data.images.get(name)
    if img is None and os.path.exists(p):
        img = bpy.data.images.load(p)
        img.name = name
        if part == "nrm":
            img.colorspace_settings.name = "Non-Color"
    return img


def _ao_socket(nt):
    """The material's baked AO (glTF Occlusion input, red channel), if any."""
    for n in nt.nodes:
        if n.type == "GROUP" and n.inputs.get("Occlusion") is not None and n.inputs["Occlusion"].is_linked:
            return n.inputs["Occlusion"].links[0].from_socket
    return None


def standin_materials(objs):
    """Interior / driver parts whose shared textures are in LMU's encrypted
    Core archives: give them a believable material (tools/standins.py) and
    bake each car material's AO into its base colour (EEVEE ignores glTF AO)."""
    table = _standin_table()
    n_std = n_ao = 0
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or not mat.use_nodes or mat.name in _STANDIN_DONE:
                continue
            _STANDIN_DONE.add(mat.name)
            nt = mat.node_tree
            bs = principled(mat)
            if bs is None:
                continue
            ao = _ao_socket(nt)
            st = table.get(base_name(mat.name))
            bc = bs.inputs["Base Color"]
            if st and not bc.is_linked:
                uv = nt.nodes.new("ShaderNodeUVMap")
                uv.uv_map = "UV0"
                mp = nt.nodes.new("ShaderNodeMapping")
                t = float(st.get("tile", 1.0))
                mp.inputs["Scale"].default_value = (t, t, t)
                nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
                alb_img, nrm_img = _standin_image(st["kind"], "alb"), _standin_image(st["kind"], "nrm")
                col = list(st["color"]) + [1.0]
                if alb_img:
                    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = alb_img
                    nt.links.new(mp.outputs["Vector"], ta.inputs["Vector"])
                    _m, a_in, b_in, m_out = mix_rgb(nt, "MULTIPLY", 1.0)
                    nt.links.new(ta.outputs["Color"], a_in)
                    b_in.default_value = col
                    nt.links.new(m_out, bc)
                else:
                    bc.default_value = col
                if nrm_img and not bs.inputs["Normal"].is_linked:
                    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img
                    nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
                    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UV0"
                    nm.inputs["Strength"].default_value = 0.6
                    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
                    nt.links.new(nm.outputs["Normal"], bs.inputs["Normal"])
                if not bs.inputs["Roughness"].is_linked:
                    bs.inputs["Roughness"].default_value = st["rough"]
                if not bs.inputs["Metallic"].is_linked:
                    bs.inputs["Metallic"].default_value = st["metal"]
                if st.get("coat"):
                    bs.inputs["Coat Weight"].default_value = st["coat"]
                    bs.inputs["Coat Roughness"].default_value = 0.05
                n_std += 1
            if ao is not None and bc.is_linked:
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(ao, sep.inputs["Color"])
                src = bc.links[0].from_socket
                _m, a_in, b_in, m_out = mix_rgb(nt, "MULTIPLY", 0.85)
                nt.links.new(src, a_in)
                nt.links.new(sep.outputs["Red"], b_in)
                nt.links.new(m_out, bc)
                n_ao += 1
    if n_std or n_ao:
        print(f"standins: {n_std} materials, AO baked into {n_ao}", flush=True)



def render_dash_frames(dash, out_dir, car_id):
    """Draw the per-frame dash values with tools/dash_frames.py (system Python:
    Blender's own Python has no PIL)."""
    d = os.path.join(out_dir, f"dash_{car_id}")
    src = os.path.join(out_dir, f"dash_{car_id}.json")
    with open(src, "w") as fh:
        fh.write(json.dumps(dash))       # (dump() to a file goes through slow Python code)
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dash_frames.py")
    r = subprocess.run(["python3", tool, src, d], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-400:])
    return d


def apply_dash(objs, car, out_dir, frames_n):
    """Live dash screen in renders: an image sequence on the screen material,
    emissive like an LCD (bright enough to read in daylight)."""
    dash = car.get("dash")
    if isinstance(dash, list):  # several screens (e.g. two wheel pages)
        for dd in dash:
            apply_dash(objs, dict(car, dash=dd, id=f"{car['id']}_{dd['key']}"), out_dir, frames_n)
        return
    if not dash or not dash.get("frames"):
        return
    if not any(sl.material and base_name(sl.material.name).removeprefix("DASHLIVE_") == dash["key"]
               for o in objs for sl in getattr(o, "material_slots", [])):
        print(f"dash: {dash['key']} not on car {car['id']} (interior left out), not drawn", flush=True)
        return
    try:
        d = render_dash_frames(dash, out_dir, car["id"])
    except Exception as e:
        print(f"dash frames failed: {e}", flush=True)
        return
    img = bpy.data.images.load(os.path.join(d, "0001.png"))
    img.source = "SEQUENCE"
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    hide = set(json.load(open(os.path.join(repo, "tools", "dash_layouts.json")))[dash["key"]].get("hide", []))
    clear = None
    done = 0
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if m and base_name(m.name) in hide:
                # overlay layer on the same surface (flags / bg): fully transparent
                if clear is None:
                    clear = bpy.data.materials.new("DASH_HIDDEN_LAYER")
                    clear.use_nodes = True
                    cn = clear.node_tree
                    for x in list(cn.nodes):
                        cn.nodes.remove(x)
                    out = cn.nodes.new("ShaderNodeOutputMaterial")
                    tr = cn.nodes.new("ShaderNodeBsdfTransparent")
                    cn.links.new(tr.outputs[0], out.inputs["Surface"])
                    set_blend(clear, "BLEND")
                    if hasattr(clear, "shadow_method"):
                        clear.shadow_method = "NONE"
                slot.material = clear
                continue
            if not m or base_name(m.name) != dash["key"] or not m.use_nodes:
                continue
            if not m.name.startswith("DASHLIVE_"):
                m = m.copy()
                m.name = "DASHLIVE_" + m.name
                slot.material = m
            nt = m.node_tree
            bs = principled(m)
            if bs is None:
                continue
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.interpolation = "Linear"
            u = tex.image_user
            u.frame_duration = frames_n
            u.frame_start = 1
            u.frame_offset = 0
            u.use_auto_refresh = True
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.uv_map = "UV0"
            nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
            for inp in ("Base Color", "Emission Color"):
                for lk in list(bs.inputs[inp].links):
                    nt.links.remove(lk)
            # an LCD is light, not paint: black diffuse, glossy glass, emissive image
            bs.inputs["Base Color"].default_value = (0.004, 0.004, 0.005, 1.0)
            nt.links.new(tex.outputs["Color"], bs.inputs["Emission Color"])
            bs.inputs["Emission Strength"].default_value = 6.0 + 34.0 * DAYLIGHT
            bs.inputs["Roughness"].default_value = 0.12
            bs.inputs["Metallic"].default_value = 0.0
            done += 1
    print(f"dash: {dash['key']} live on {done} slot(s), {frames_n} frames", flush=True)


_COCKPIT_LIGHTS = None


def _cockpit_table():
    global _COCKPIT_LIGHTS
    if _COCKPIT_LIGHTS is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "cockpit_lights.json")
        try:
            _COCKPIT_LIGHTS = json.load(open(p))
        except Exception:
            _COCKPIT_LIGHTS = {}
    return _COCKPIT_LIGHTS


def cockpit_lights(scene, root, car):
    """LMU's night cockpit glow: a small coloured point light per CockpitLight
    block in the car's materials, fading in as daylight goes."""
    night = 1.0 - DAYLIGHT
    if night < 0.05:
        return
    m = re.search(r"Vehicles/([^/]+)/Base/([^/]+)/", (car.get("model") or "").replace("\\", "/"))
    if not m:
        return
    lights = _cockpit_table().get(f"{m.group(1)}__{m.group(2)}") or []
    for i, l in enumerate(lights[:3]):
        ld = bpy.data.lights.new(f"cockpit_{car['id']}_{i}", "POINT")
        ld.color = tuple(max(0.0, min(1.0, c)) for c in l["color"])
        # game intensity ~12 for the main lamp -> a few watts in a cockpit
        ld.energy = 0.16 * float(l["intensity"]) * night
        # a broad soft source like the real UV strips, not a bulb (a small lamp
        # near the headliner made a hot spot in helmet / cage cams)
        ld.shadow_soft_size = 0.35
        if hasattr(ld, "use_custom_distance"):
            ld.use_custom_distance = True
            ld.cutoff_distance = max(0.5, 3.0 * float(l["range"]))
        ob = bpy.data.objects.new(ld.name, ld)
        scene.collection.objects.link(ob)
        ob.parent = root
        # the game's light positions aren't in one consistent frame across cars;
        # every cockpit light sits around the wheel, so anchor it above the hub
        hub = cv(car["hands"]["hub"]) if car.get("hands") else Vector((0.0, -0.4, 0.75))
        ob.location = hub + Vector((0.0, 0.0, 0.06 + 0.06 * i))
    if lights:
        # the roof strip: UV LEDs along the roof shining down on the driver's
        # legs and suit (what the cage / TV onboard cams see)
        l = lights[0]
        sd = bpy.data.lights.new(f"cockpit_strip_{car['id']}", "AREA")
        sd.shape = "RECTANGLE"
        sd.size, sd.size_y = 0.12, 0.55
        sd.color = tuple(max(0.0, min(1.0, c)) for c in l["color"])
        sd.energy = 0.9 * float(l["intensity"]) * night
        if hasattr(sd, "use_custom_distance"):
            sd.use_custom_distance = True
            sd.cutoff_distance = 2.5
        so = bpy.data.objects.new(sd.name, sd)
        scene.collection.objects.link(so)
        so.parent = root
        hub = cv(car["hands"]["hub"]) if car.get("hands") else Vector((0.0, -0.4, 0.75))
        so.location = hub + Vector((0.0, 0.0, 0.33))   # area lights shine down (-Z) by default
        print(f"car {car['id']}: {min(3, len(lights))} cockpit light(s) + roof strip, night {night:.2f}", flush=True)
    # team-specific accent lighting seen in real night onboards (not in the
    # game's light blocks): the McLaren GT3 runs green LEDs low in the cabin
    # alongside the purple UV
    hub = cv(car["hands"]["hub"]) if car.get("hands") else Vector((0.0, -0.4, 0.75))
    for pat, color, offs, energy in ACCENT_LIGHTS:
        if not re.search(pat, car.get("model") or "", re.I):
            continue
        for j, off in enumerate(offs):
            ad = bpy.data.lights.new(f"accent_{car['id']}_{j}", "POINT")
            ad.color = color
            ad.energy = energy * night
            ad.shadow_soft_size = 0.12
            if hasattr(ad, "use_custom_distance"):
                ad.use_custom_distance = True
                ad.cutoff_distance = 1.2
            ao = bpy.data.objects.new(ad.name, ad)
            scene.collection.objects.link(ao)
            ao.parent = root
            ao.location = hub + Vector(off)
        print(f"car {car['id']}: {len(offs)} accent light(s)", flush=True)


# (model path pattern, colour, offsets from the wheel hub in Blender car
# space: +Y is towards the driver, -Z down, energy W at full night)
ACCENT_LIGHTS = [
    (r"720S|MCLAREN", (0.2, 1.0, 0.35), [(0.28, 0.25, -0.42), (-0.28, 0.25, -0.42)], 0.9),
]


_GLOW_RE = re.compile(r"(_EM$|_EM_|_EM\.|PLASTEM|EMISSIVE|BACKLIGHT)", re.I)


def button_glow(objs):
    """Backlit wheel buttons / switch labels (LMU '_EM' materials): their own
    texture becomes the glow, faded in as it gets dark."""
    night = 1.0 - DAYLIGHT
    done = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in done or not _GLOW_RE.search(base_name(m.name)):
                continue
            done.add(m.name)
            bs = principled(m)
            if bs is None:
                continue
            bc = bs.inputs["Base Color"]
            if bc.is_linked:
                m.node_tree.links.new(bc.links[0].from_socket, bs.inputs["Emission Color"])
            else:
                bs.inputs["Emission Color"].default_value = bc.default_value
            # readable but not blinding: ~a backlit button at night, a hint by day
            bs.inputs["Emission Strength"].default_value = 0.4 + 5.0 * night
    if done:
        print(f"button glow: {len(done)} materials (night {night:.2f})", flush=True)


_LED_RE = re.compile(r"(^|_)(CHASSIS_)?LEDS?($|_|\.)|(^|_)DRLS?($|_|\.)", re.I)


def led_glow(objs):
    """LED strips (daytime running lights, e.g. the 720S's CHASSIS_LEDS) have
    no emission and no light driver in the game blends: in the game they're
    always lit while the car runs. Their texture becomes the glow."""
    done = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or m.name in done or not _LED_RE.search(base_name(m.name)):
                continue
            nt = m.node_tree
            if nt is None or (nt.animation_data and nt.animation_data.drivers):
                continue  # driven by a light property already
            done.add(m.name)
            bs = principled(m)
            if bs is None:
                continue
            bc = bs.inputs["Base Color"]
            if bc.is_linked:
                nt.links.new(bc.links[0].from_socket, bs.inputs["Emission Color"])
            else:
                bs.inputs["Emission Color"].default_value = bc.default_value
            bs.inputs["Emission Strength"].default_value = float(os.environ.get("LMU_DRL", "8.0"))
    if done:
        print(f"LED / DRL glow: {sorted(done)}", flush=True)


_GLASS_RE = re.compile(r"WINDSHIELD|WINDSCREEN|WINDOW|GLASS", re.I)


def smooth_glass(objs):
    """The game's windscreens are a few big flat-shaded triangles: their
    reflections (dash, verge) broke into hard triangular patches. Smooth
    shading, game normals dropped, so reflections slide across the glass."""
    n = 0
    for o in objs:
        if o.type != "MESH" or not any(sl.material and _GLASS_RE.search(sl.material.name) for sl in o.material_slots):
            continue
        me = o.data
        if me.get("lmu_smoothed"):
            continue
        try:
            glass = {i for i, sl in enumerate(o.material_slots) if sl.material and _GLASS_RE.search(sl.material.name)}
            only_glass = len(glass) == len(o.material_slots)
            # custom normals are per mesh: only reset them on glass-only meshes
            if only_glass and getattr(me, "has_custom_normals", False):
                me.normals_split_custom_set([(0.0, 0.0, 0.0)] * len(me.loops))
            for poly in me.polygons:
                if poly.material_index in glass:
                    poly.use_smooth = True
            me["lmu_smoothed"] = 1
            n += 1
        except Exception as e:  # noqa: BLE001
            print(f"smooth glass {o.name}: {e}", flush=True)
    if n:
        print(f"glass smoothed: {n} meshes", flush=True)


def apply_trackmap(objs, path):
    """The cockpit track-map sticker (WCSWHEEL): this track instead of the
    placeholder map baked into the models."""
    img = bpy.data.images.get("lmu_trackmap") or bpy.data.images.load(path)
    img.name = "lmu_trackmap"
    n = 0
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or base_name(m.name) != "WCSWHEEL" or not m.use_nodes:
                continue
            bs = principled(m)
            if bs is None or not bs.inputs["Base Color"].is_linked:
                continue
            node = bs.inputs["Base Color"].links[0].from_node
            if node.type == "TEX_IMAGE":
                node.image = img
                n += 1
    if n:
        print(f"track map: {n} sticker(s)", flush=True)


def apply_plate(objs, plate):
    """Player liveries: swap the placeholder "397" number plate for the entry's number."""
    img = None
    done = {}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.use_nodes:
                continue
            hits = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image
                    and "PLATE" in n.image.name.upper() and "397" in n.image.name]
            if not hits:
                continue
            if img is None:
                img = bpy.data.images.load(plate, check_existing=True)
            if m.name not in done:
                c = m.copy() if slot.link != "OBJECT" else m
                for n in c.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image and "PLATE" in n.image.name.upper() and "397" in n.image.name:
                        img.colorspace_settings.name = n.image.colorspace_settings.name
                        n.image = img
                done[m.name] = c
            slot.link = "OBJECT"
            slot.material = done[m.name]


def readable_uv(me, name="lmu_panel"):
    """A copy of a mesh's first UV set in which no face shows its picture as in a mirror (one side of the car does)."""
    if name in me.uv_layers:
        return
    old = me.uv_layers[0].name
    new = me.uv_layers.new(name=name, do_init=False)
    uv = np.empty(2 * len(me.loops), np.float32)
    me.uv_layers[old].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    for p in me.polygons:
        k = np.arange(p.loop_start, p.loop_start + p.loop_total)
        q, r_ = uv[k], uv[np.roll(k, -1)]
        if (q[:, 0] * r_[:, 1] - r_[:, 0] * q[:, 1]).sum() < 0:
            uv[k, 0] = 1.0 - uv[k, 0]
    me.uv_layers[name].data.foreach_set("uv", uv.ravel())


def side_panels(objs, panel, n, frames, out_dir=None):
    """The LED panels on the car's sides, lit with what the studio worked out they say (crates/studio/src/panels.rs): one
    picture for each thing said during the shot, switched on its frame. In the pits it's a clock with tenths: a film then."""
    files, which = panel["files"], np.array(panel["frames"][:n] + panel["frames"][-1:] * max(0, n - len(panel["frames"])))
    if not len(which):
        return 0
    ext = {m.name for o in objs for m in (x.material for x in getattr(o, "material_slots", [])) if m and m.name.upper().startswith("DISPLAY_PANEL_EXT")}
    made, dark, film = {}, None, None
    if out_dir and len(set(which.tolist())) > 24:
        d = os.path.join(out_dir, "panels", re.sub(r"\W+", "_", str(objs[0].name)) if objs else "car")
        os.makedirs(d, exist_ok=True)
        for k, i in enumerate(which.tolist()):
            f = os.path.join(d, f"p_{k + 1:05d}.png")
            if os.path.lexists(f):
                os.remove(f)
            os.symlink(files[i], f)
        film = bpy.data.images.load(os.path.join(d, "p_00001.png"))
        film.source = "SEQUENCE"
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.node_tree:
                continue
            u = m.name.upper()
            if u.startswith("DISPLAYPANEL") and ext:         # the game's empty screen in front of the LEDs
                if dark is None:
                    dark = bpy.data.materials.new("lmu_panel_clear")
                    dark.use_nodes = True
                    nt = dark.node_tree
                    nt.nodes.clear()
                    nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
                slot.link, slot.material = "OBJECT", dark
            elif u.startswith("DISPLAY_PANEL_EXT") or u.startswith("DISPLAYPANEL"):
                readable_uv(o.data)
                if m.name not in made:
                    c = m.copy()
                    nt, bs = c.node_tree, principled(c)
                    if bs is None:
                        continue
                    last, at = None, nt.nodes.new("ShaderNodeUVMap")
                    at.uv_map = "lmu_panel"
                    if film is not None:
                        t = nt.nodes.new("ShaderNodeTexImage")
                        t.image = film
                        u_ = t.image_user
                        u_.frame_duration, u_.frame_start, u_.frame_offset, u_.use_auto_refresh = len(which), int(frames[0]), 0, True
                        nt.links.new(at.outputs[0], t.inputs["Vector"])
                        last = t.outputs["Color"]
                    for i in sorted(set(which.tolist())) if film is None else ():
                        t = nt.nodes.new("ShaderNodeTexImage")
                        t.image = bpy.data.images.load(files[i], check_existing=True)
                        nt.links.new(at.outputs[0], t.inputs["Vector"])
                        if last is None:
                            last = t.outputs["Color"]
                            continue
                        mx = nt.nodes.new("ShaderNodeMixRGB")
                        nt.links.new(last, mx.inputs[1])
                        nt.links.new(t.outputs["Color"], mx.inputs[2])
                        on = (which == i).astype(float)
                        for k in [0] + [int(k) for k in np.flatnonzero(np.diff(on)) + 1]:
                            mx.inputs[0].default_value = on[k]
                            mx.inputs[0].keyframe_insert("default_value", frame=int(frames[0]) + k)
                        last = mx.outputs[0]
                    ad = nt.animation_data
                    for fc in action_curves(ad.action) if ad and ad.action else []:
                        if "MixRGB" in fc.data_path or "Mix" in fc.data_path:
                            for kp in fc.keyframe_points:
                                kp.interpolation = "CONSTANT"
                    nt.links.new(last, bs.inputs["Emission Color"])
                    # full brightness by day (the game: 25 by day, 5 at night), so that it reads in the sun
                    bs.inputs["Emission Strength"].default_value = float(os.environ.get("LMU_PANEL", "14" if DAYLIGHT > 0.5 else "3"))
                    made[m.name] = c
                slot.link, slot.material = "OBJECT", made[m.name]
    return len(made)


_PLAIN_ALC = re.compile(r"^(720|C8GT3|ARM_V_GT3|bmwm4gt3)_Alc_alb", re.I)


_ALC_JOB = {}


def _alcantara_seed(out):
    import random
    note = os.path.join(out, "alcantara_seed.txt")
    seed = os.environ.get("LMU_ALCANTARA_SEED")
    if seed is None and os.path.exists(note):
        seed = open(note).read()
    try:
        return int(seed)
    except (TypeError, ValueError):
        return random.SystemRandom().randrange(1, 10 ** 6)


def alcantara_ahead(shot):
    """has the marks drawn by another process while the scene's being built: they take half a minute"""
    out = shot.get("out_dir")
    if not out or not os.path.isdir(out) or not any(re.search(r"720|C8|Corvette|Vantage|AMV|M4|BMW", str(c.get("model")), re.I) for c in shot.get("cars") or []):
        return
    try:
        seed, f = _alcantara_seed(out), os.path.join(out, f"alcantara_{os.getpid()}.npy")
        here = os.path.dirname(os.path.abspath(__file__))
        exe = sys.executable if sys.executable and "python" in os.path.basename(sys.executable) else next(iter(glob.glob(os.path.join(sys.prefix, "bin", "python3*"))), "python3")
        code = f"import sys; sys.path.insert(0, {here!r}); import numpy as np, alcantara_marks; np.save({f!r}, alcantara_marks.marks({seed}))"
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        _ALC_JOB[out] = seed, subprocess.Popen([exe, "-c", code], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), f
    except Exception as e:  # noqa: BLE001
        print(f"alcantara marks: {type(e).__name__} {e}", flush=True)


def alcantara_picture(out):
    """The marks on the cloth, new for every render. The seed stays with the render: going on after a stop, or once more
    with less memory, it's the same dash. LMU_ALCANTARA_SEED=number picks one."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import alcantara_marks
    import OpenImageIO as oiio
    note, pic = os.path.join(out, "alcantara_seed.txt"), os.path.join(out, "alcantara_marks.png")
    job, a = _ALC_JOB.pop(out, None), None
    seed = job[0] if job else _alcantara_seed(out)
    if job:
        try:
            if job[1].wait(timeout=300) == 0:
                a = np.load(job[2])
        except Exception as e:  # noqa: BLE001
            print(f"alcantara marks: {type(e).__name__} {e}, drawn here then", flush=True)
        if os.path.exists(job[2]):
            os.remove(job[2])
    if a is None:
        a = alcantara_marks.marks(seed)
    b = oiio.ImageBuf(oiio.ImageSpec(a.shape[1], a.shape[0], 1, oiio.UINT8))
    b.set_pixels(oiio.ROI(), a[..., None].copy())
    if not b.write(pic):
        raise OSError(b.geterror())
    open(note, "w").write(str(seed))
    print(f"alcantara marks: seed {seed}", flush=True)
    return pic, seed


_ALC = {}


def alcantara(objs, out_dir):
    """The dash top of the McLaren, Corvette, Vantage, BMW: the game puts one smooth, scratched picture over the whole of it,
    a metre wide, which from the driver's eye is a blurred grey sheet. The same studio's Ferrari 296 has a real close-up of
    the cloth: that, at its true size (a 25 cm piece, repeated), with the old picture's wear left faintly on top."""
    base = os.path.join(_places().assets(), "batch_output", "Vehicles")
    pic = next(iter(sorted(glob.glob(os.path.join(base, "Ferrari_296GT3_2023", "Textures", "*__car", "files", "F296LMGT3_Alc_Alb__color.png")))), None)
    if pic is None:
        return 0
    done = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.node_tree or m.name in done:
                continue
            nt = m.node_tree
            old = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and _PLAIN_ALC.match(n.image.name)), None)
            bs = principled(m)
            if old is None or bs is None or not old.outputs["Color"].links or m.get("lmu_alcantara"):
                continue                                      # (cars of one kind share the material)
            m["lmu_alcantara"] = True
            done.add(m.name)
            N, L = nt.nodes.new, nt.links.new
            tc, mp = N("ShaderNodeTexCoord"), N("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (3.2, 3.2, 3.2)
            L(tc.outputs["Object"], mp.inputs["Vector"])
            t = N("ShaderNodeTexImage")
            t.image = bpy.data.images.load(pic, check_existing=True)
            t.projection, t.projection_blend = "BOX", 0.25
            L(mp.outputs[0], t.inputs["Vector"])
            to = [l.to_socket for l in old.outputs["Color"].links]
            rough = N("ShaderNodeBrightContrast")             # the weave stands out: deep between the tufts
            rough.inputs["Bright"].default_value, rough.inputs["Contrast"].default_value = 0.0, 0.2
            L(t.outputs["Color"], rough.inputs["Color"])
            # whatever ran against the cloth has laid its nap: fingers, a wiping cloth, a cable, the last one over the ones
            # before (tools/alcantara_marks.py draws them). Between them it lies even, with only the grain of the fibres
            hands = N("ShaderNodeTexImage")
            if out_dir not in _ALC:
                _ALC[out_dir] = alcantara_picture(out_dir)
            hands.image = bpy.data.images.load(_ALC[out_dir][0], check_existing=True)
            turn = __import__("random").Random(f"{_ALC[out_dir][1]} {m.name}")    # another piece of it on each kind of car
            hands.image.colorspace_settings.name = "Non-Color"
            hands.projection, hands.projection_blend = "BOX", 0.15
            place = N("ShaderNodeMapping")
            place.inputs["Scale"].default_value = (1.15, 1.15, 1.15)      # its 1.2 m a little smaller: a dash is no table
            place.inputs["Location"].default_value = (turn.random(), turn.random(), turn.random())
            place.inputs["Rotation"].default_value = (0.0, 0.0, turn.uniform(-0.35, 0.35))
            place.name = "lmu_hands"
            L(tc.outputs["Object"], place.inputs["Vector"])
            L(place.outputs[0], hands.inputs["Vector"])
            grain = N("ShaderNodeTexNoise")
            grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = 900.0, 2.0
            L(tc.outputs["Object"], grain.inputs["Vector"])
            # (how strong and how dark: as on the dash of the real 720S GT3 Evo in nine onboards, nearly black and nearly even)
            nap = []
            for src, a_, b_, lo, hi in ((hands, 0.1, 0.9, 0.5, 1.55), (grain, 0.33, 0.67, 0.84, 1.16)):
                v_ = N("ShaderNodeMapRange")
                v_.inputs["From Min"].default_value, v_.inputs["From Max"].default_value = a_, b_
                v_.inputs["To Min"].default_value, v_.inputs["To Max"].default_value = lo, hi
                L(src.outputs[0], v_.inputs["Value"])
                nap.append(v_.outputs[0])
            x_ = N("ShaderNodeMath")
            x_.operation = "MULTIPLY"
            L(nap[0], x_.inputs[0])
            L(nap[1], x_.inputs[1])
            nap[0] = x_.outputs[0]
            wear = N("ShaderNodeMixRGB")
            wear.blend_type = "OVERLAY"
            wear.inputs[0].default_value = 0.35
            L(rough.outputs["Color"], wear.inputs[1])
            L(old.outputs["Color"], wear.inputs[2])
            dark = N("ShaderNodeMixRGB")                      # near black, as race cars have it against reflections
            dark.blend_type = "MULTIPLY"
            dark.inputs[0].default_value = 1.0
            tint = N("ShaderNodeMixRGB")
            tint.blend_type = "MULTIPLY"
            tint.inputs[0].default_value = 1.0
            tint.inputs[1].default_value = (0.06, 0.056, 0.058, 1.0)
            L(nap[0], tint.inputs[2])
            L(tint.outputs[0], dark.inputs[2])
            L(wear.outputs[0], dark.inputs[1])
            for k in to:
                L(dark.outputs[0], k)
            bump = N("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.1        # (deeper looks like leather)
            bump.inputs["Distance"].default_value = 0.0006
            L(t.outputs["Color"], bump.inputs["Height"])
            L(bump.outputs[0], bs.inputs["Normal"])
            for l in list(bs.inputs["Roughness"].links) + list(bs.inputs["Metallic"].links):
                nt.links.remove(l)
            bs.inputs["Roughness"].default_value, bs.inputs["Metallic"].default_value = 1.0, 0.0
            if "Specular IOR Level" in bs.inputs:             # cloth has no shine of its own: that made it plastic
                bs.inputs["Specular IOR Level"].default_value = 0.0
            if "Sheen Weight" in bs.inputs:                   # the soft light short fibres catch: nearly all you see of black cloth
                k_ = N("ShaderNodeMath")
                k_.operation, k_.inputs[1].default_value = "MULTIPLY", 0.011
                L(nap[0], k_.inputs[0])
                L(k_.outputs[0], bs.inputs["Sheen Weight"])
                bs.inputs["Sheen Roughness"].default_value = 0.6
    if done:
        print(f"alcantara: {sorted(done)}", flush=True)
    return len(done)


def solid_rims(objs):
    """Sharp rims / spokes are solid: some (McLaren front rims) carry other data
    in alpha, which made them see-through."""
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.use_nodes:
                continue
            n = m.name.lower()
            if ("rim" not in n and "spoke" not in n) or "blur" in n:
                continue
            for b in m.node_tree.nodes:
                if b.type == "BSDF_PRINCIPLED" and b.inputs["Alpha"].is_linked:
                    for l in list(b.inputs["Alpha"].links):
                        m.node_tree.links.remove(l)
                    b.inputs["Alpha"].default_value = 1.0
            if hasattr(m, "blend_method"):
                m.blend_method = "OPAQUE"


def apply_finish(mat, img):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    base = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and bsdf.inputs["Base Color"].is_linked
                 and any(l.from_node == n for l in bsdf.inputs["Base Color"].links)), None)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (bsdf.location.x - 600, bsdf.location.y - 400)
    if base is not None and base.inputs["Vector"].is_linked:
        nt.links.new(base.inputs["Vector"].links[0].from_socket, tex.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (bsdf.location.x - 300, bsdf.location.y - 400)
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    for out, name in ((0, "Roughness"), (1, "Metallic"), (2, "Coat Weight")):
        sock = bsdf.inputs.get(name) or (bsdf.inputs.get("Clearcoat") if name == "Coat Weight" else None)
        if sock is None:
            continue
        for l in list(sock.links):
            nt.links.remove(l)
        nt.links.new(sep.outputs[out], sock)
    if bsdf.inputs.get("Coat Roughness") is not None:
        bsdf.inputs["Coat Roughness"].default_value = 0.03


def denoise_available():
    """Render a tiny throwaway scene with OIDN to see if this build has it."""
    test = bpy.data.scenes.new("oidn_probe")
    try:
        test.render.engine = "CYCLES"
        test.cycles.samples = 1
        test.cycles.use_denoising = True
        test.cycles.denoiser = "OPENIMAGEDENOISE"
        test.render.resolution_x = test.render.resolution_y = 8
        cam = bpy.data.objects.new("probe_cam", bpy.data.cameras.new("probe_cam"))
        test.collection.objects.link(cam)
        test.camera = cam
        bpy.ops.render.render(scene=test.name)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"denoiser unavailable: {e}", flush=True)
        return False
    finally:
        bpy.data.scenes.remove(test)


def denoise_seconds(w, h, gpu):
    """How long the noise filter takes for one picture of this size, on the card or on the processor: an empty scene
    rendered with it and without it. For the studio's time estimate (render_eta.py keeps it)."""
    test = bpy.data.scenes.new("oidn_clock")
    try:
        test.render.engine = "CYCLES"
        c = test.cycles
        c.samples, c.use_denoising, c.denoiser = 1, True, "OPENIMAGEDENOISE"
        c.device = "CPU"
        for k, v in (("denoising_use_gpu", gpu), ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
                     ("denoising_prefilter", "ACCURATE"), ("denoising_quality", "HIGH")):
            if hasattr(c, k):
                setattr(c, k, v)
        test.render.resolution_x, test.render.resolution_y = int(w), int(h)
        test.render.threads_mode, test.render.threads = bpy.context.scene.render.threads_mode, bpy.context.scene.render.threads
        cam = bpy.data.objects.new("clock_cam", bpy.data.cameras.new("clock_cam"))
        test.collection.objects.link(cam)
        test.camera = cam
        took = []
        for on in (True, True, False):                      # (the first one loads it)
            c.use_denoising = on
            t = time.time()
            bpy.ops.render.render(scene=test.name)
            took.append(time.time() - t)
        return max(0.02, took[1] - took[2])
    except Exception as e:  # noqa: BLE001
        print(f"denoiser not timed: {e}", flush=True)
        return None
    finally:
        bpy.data.scenes.remove(test)


def car_min_cam_dist(car, shot):
    """Closest the camera gets to this car over the shot (metres)."""
    try:
        cam = np.array([c[:3] for c in shot["camera"]], dtype=np.float32)
        fr = car.get("frames") or []
        idx = [i for i, f in enumerate(fr[:len(cam)]) if f is not None]
        if not idx:
            return 1e9
        pos = np.array([fr[i][:3] for i in idx], dtype=np.float32)
        d = np.linalg.norm(pos - cam[idx], axis=1)
        if shot.get("still_frame"):                    # a photo's long lens brings the car as close as walking up to it
            d = d * np.array([min(1.0, math.tan(math.radians(shot["camera"][i][7]) / 2) / 0.414) for i in idx])
        return float(d.min())
    except Exception:  # noqa: BLE001
        return 0.0


DECAL_LAYERS = ("advert", "banner", "marker", "decal", "logo", "spons", "sticker", "_details",
                "sign", "_tag", "billboard", "graffiti")


# "<thing>AD<n>": advert layers named like Spa's TYRECANVASAD1 (tyre-wall covers)
DECAL_AD = re.compile(r"(canvas|wall|barrier|fence|tyre|tire|board|banner|bridge)_?ads?\d*(\.\d+)?$")


def lift_decals(objs):
    """Track decal layers (adverts, banners, distance markers on barriers and
    walls) lie exactly on the surface under them; the game draws them with a
    depth offset. Coplanar in Cycles / EEVEE they flicker or vanish: move
    their vertices 6 mm out along the normals (each mesh once)."""
    done, n = set(), 0
    for o in objs:
        if o.type != "MESH" or o.data.name in done:
            continue
        slots = [sl.material.name.lower() if sl.material else "" for sl in o.material_slots]
        dec = [(any(k in nm for k in DECAL_LAYERS) or DECAL_AD.search(nm) is not None) and "puddle" not in nm
               for nm in slots]
        if not any(dec):
            continue
        me = o.data
        done.add(me.name)
        nv = len(me.vertices)
        if nv == 0:
            continue
        co = np.empty(nv * 3, dtype=np.float32)
        nr = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        me.vertices.foreach_get("normal", nr)
        if all(dec):
            mask = np.ones(nv, dtype=bool)
        else:
            # mixed object: only the decal faces' own vertices (not ones
            # shared with the barrier under them)
            mi = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("material_index", mi)
            ls = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("loop_start", ls)
            lt = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("loop_total", lt)
            lv = np.empty(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("vertex_index", lv)
            pd = np.array([dec[i] if 0 <= i < len(dec) else False for i in mi])
            loop_poly = np.repeat(np.arange(len(mi)), lt)
            on_dec = np.zeros(nv, dtype=bool)
            on_other = np.zeros(nv, dtype=bool)
            on_dec[lv[pd[loop_poly]]] = True
            on_other[lv[~pd[loop_poly]]] = True
            mask = on_dec & ~on_other
            if not mask.any():
                continue
        sc = max(1e-6, (abs(o.matrix_world.to_scale().x) + abs(o.matrix_world.to_scale().z)) / 2)
        co = co.reshape(-1, 3)
        co[mask] += nr.reshape(-1, 3)[mask] * (0.006 / sc)
        me.vertices.foreach_set("co", co.ravel())
        me.update()
        n += 1
    if n:
        print(f"decal layers lifted off their surfaces: {n} meshes", flush=True)


_JSON = {}


def json_file(p):
    """A json file, read once (every car asks for the same telemetry)."""
    if p not in _JSON:
        _JSON[p] = json.load(open(p))
    return _JSON[p]


def telemetry_vert_g(shot, car, times):
    """The player's car vertical G (LMU telemetry, models/telemetry/<replay>.json)
    at `times` (session seconds), if this is that car; else None."""
    try:
        stem = os.path.splitext(shot.get("replay", ""))[0]
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "telemetry", stem + ".json")
        j = json_file(p)
        who = (j.get("driver") or "").split("#")[0].strip().lower()
        name = (car.get("name") or "").split("#")[0].strip().lower()
        if not who or not name or (who not in name and name not in who):
            return None
        t = np.array(j["t"], dtype=np.float64)
        g = np.array([np.nan if v is None else v for v in j.get("gvert") or []], dtype=np.float64)
        if len(g) != len(t) or not np.isfinite(g).any():
            return None
        ok = np.isfinite(g)
        return np.interp(times, t[ok], g[ok], left=np.nan, right=np.nan)
    except Exception:  # noqa: BLE001
        return None


def shake_setting(key, default):
    """A value from the studio's shake.json (Shake window), env LMU_<KEY> wins."""
    env = os.environ.get("LMU_" + key.upper())
    if env:
        return float(env)
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "shake.json")
        return float(json.load(open(p)).get(key, default))
    except Exception:  # noqa: BLE001
        return default


KERB_WORDS = ("curb", "kerb", "rmbl", "rumbl")


def _box_blur(a, r):
    """Separable box blur of a 2D array, radius r cells (twice ~ gaussian)."""
    if r < 1:
        return a
    for ax in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(2)]), axis=ax)
        a = (np.take(c, range(2 * r + 1, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), axis=ax)) / (2 * r + 1)
    return a


RUBBER_MAP = [None]       # (lo xy, cell m, marbles array) once the track rubber is built


def marbles_at(x, y):
    m = RUBBER_MAP[0]
    if m is None:
        return 0.0
    lo, cell, a = m
    i, j = int((y - lo[1]) / cell), int((x - lo[0]) / cell)
    if 0 <= i < a.shape[0] and 0 <= j < a.shape[1]:
        return float(a[i, j])
    return 0.0


def session_line(shot, car_paths, reach=450.0):
    """Where everybody has driven up to this moment, out of the replay itself: both tyre tracks of every car, half a metre apart,
    round where the shot is. A photo (or a short clip) then has the line the whole session laid down."""
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "release", "vcrdump")
    rp = shot.get("replay_path")
    if not rp or not os.path.exists(rp) or not os.path.exists(exe):
        return None
    tmp = os.path.join(shot["out_dir"], "positions.bin")
    try:
        subprocess.run([exe, rp, "--positions", tmp, "12"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=True)
        with open(tmp, "rb") as fh:
            h = json.loads(fh.readline())
            A = np.frombuffer(fh.read(), "<f4").reshape(len(h["cars"]), h["n"], 3)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    t = h["start"] + np.arange(h["n"]) / h["hz"]
    A = A[:, t <= float(shot.get("start_time") or 0) + 1.0]
    here = np.concatenate([np.array([tuple(v) for v in p[::15]], float).reshape(-1, 3) for p in car_paths if len(p)])[:, :2]
    here = here[np.unique(np.round(here / 40), axis=0, return_index=True)[1]]
    out = []
    for c in A:
        P = np.c_[c[:, 0], -c[:, 2]].astype(np.float64)
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        ok = np.isfinite(L) & (L * h["hz"] > 9.0) & (L * h["hz"] < 110.0)
        near = np.zeros(len(L), bool)
        i = np.flatnonzero(ok)
        for q in np.array_split(i, max(1, len(i) // 20000)):
            near[q] = (((P[q, None] - here[None]) ** 2).sum(2).min(1) < reach ** 2) if len(q) else False
        i = np.flatnonzero(near)
        if not len(i):
            continue
        k = np.maximum(1, np.ceil(L[i] / .5).astype(int))
        j = np.repeat(i, k)
        u = (np.arange(len(j)) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
        Q = P[j] + d[j] * u[:, None]
        s_ = np.stack([d[j, 1], -d[j, 0]], 1) / L[j][:, None]
        out += [Q + s_ * .8, Q - s_ * .8]
    if not out:
        return None
    out = np.concatenate(out)
    print(f"racing line: {len(out)} tyre marks from the session so far", flush=True)
    return out


def add_track_rubber(shot, car_paths, track_objs):
    """Rubbered-in track like real race footage: where the tyres run (the
    racing line, and the kerbs cars use) the asphalt is darker and a little
    smoother, and just off the line there's a band of marbles (rubber
    pellets, a dark speckle). Built from the tyre tracks of every car in the
    shot, painted onto the road / kerb materials through a world-space map.
    shake.json 'rubber' (LMU_RUBBER) scales it, 0 = off."""
    k = shake_setting("rubber", 1.0)
    if k <= 0:
        return
    fps = float(shot["fps"])
    pts = []
    for path in car_paths:
        P = np.array([tuple(v) for v in path], dtype=np.float64)
        if len(P) < 3:
            continue
        ok = P[:, 2] > -5000
        vel = np.gradient(P, axis=0) * fps
        sp = np.linalg.norm(vel[:, :2], axis=1)
        ok &= (sp > 8.0) & (sp < 120.0)
        f = vel[:, :2] / (sp[:, None] + 1e-6)
        side = np.stack([f[:, 1], -f[:, 0]], axis=1)
        for r in (0.8, -0.8):                       # left / right tyre lines
            pts.append((P[:, :2] + side * r)[ok])
    try:
        whole = session_line(shot, car_paths)
        if whole is not None and len(whole) > 400:
            pts = [whole]
    except Exception as e:  # noqa: BLE001
        print(f"session line failed: {type(e).__name__} {e}", flush=True)
    if not pts:
        return
    pts = np.concatenate(pts)
    if len(pts) < 200:
        print("track rubber: too few car samples (photo?) - skipped", flush=True)
        return
    cell = 0.5
    lo = pts.min(0) - 20.0
    hi = pts.max(0) + 20.0
    W, H = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    if W * H > 9_000_000:                            # keep the map ~<36 MB
        cell = math.sqrt((hi[0] - lo[0]) * (hi[1] - lo[1]) / 9_000_000)
        W, H = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    cnt = np.zeros((H, W), dtype=np.float32)
    ij = ((pts - lo) / cell).astype(np.int64)
    np.add.at(cnt, (ij[:, 1].clip(0, H - 1), ij[:, 0].clip(0, W - 1)), 1.0)
    r1 = max(1, int(0.35 / cell))
    line = _box_blur(_box_blur(cnt, r1), r1)
    ref = np.percentile(line[line > 0], 90) if (line > 0).any() else 1.0
    rub = 1.0 - np.exp(-line / max(1e-6, ref) * 1.2)          # 0..1 rubber
    if os.environ.get("LMU_DEBUG_RUBBER"):
        print(f"rubber debug: cnt {cnt.sum():.0f} line max {line.max():.3f} ref {ref:.3f} rub>0.1 {(rub > 0.1).sum()}", flush=True)
    # marbles: rubber pellets thrown off the tyres pile up beside the line
    # (from ~1 m to ~5 m off it), not on it - the cars sweep the line clean
    r2 = max(2, int(3.0 / cell))
    wide = _box_blur(_box_blur(rub, r2), r2)
    marbles = np.clip((wide * 1.6 - rub * 1.4) * 2.5, 0, 1)
    RUBBER_MAP[0] = (lo.copy(), cell, marbles)
    img = bpy.data.images.new("lmu_rubber", W, H, alpha=True, float_buffer=False)
    rgba = np.zeros((H, W, 4), dtype=np.float32)
    rgba[..., 0] = rub
    rgba[..., 1] = marbles
    rgba[..., 3] = 1.0
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    n = 0
    done = set()
    for o in track_objs:
        if o.type != "MESH":
            continue
        for sl in o.material_slots:
            m = sl.material
            if not m or m.name in done or not m.use_nodes:
                continue
            nm = m.name.lower()
            road = any(w in nm for w in ROAD_SURFACE) and not any(w in nm for w in NOT_SURFACE)
            kerb = any(w in nm for w in KERB_WORDS)
            if not (road or kerb):
                continue
            done.add(m.name)
            bs = principled(m)
            if bs is None:
                continue
            nt = m.node_tree
            N, L = nt.nodes.new, nt.links.new
            geo = N("ShaderNodeNewGeometry")
            mp = N("ShaderNodeMapping")
            mp.vector_type = "POINT"
            mp.inputs["Location"].default_value = (-lo[0] / (W * cell), -lo[1] / (H * cell), 0.0)
            mp.inputs["Scale"].default_value = (1.0 / (W * cell), 1.0 / (H * cell), 1.0)
            L(geo.outputs["Position"], mp.inputs["Vector"])
            tex = N("ShaderNodeTexImage")
            tex.image = img
            tex.extension = "CLIP"
            tex.interpolation = "Linear"
            L(mp.outputs["Vector"], tex.inputs["Vector"])
            sep = N("ShaderNodeSeparateColor")
            L(tex.outputs["Color"], sep.inputs["Color"])
            # marbles: separate dark rubber pellets (~1-2 cm), more of them
            # where the map says, in patches (they gather in drifts)
            vor = N("ShaderNodeTexVoronoi")
            vor.inputs["Scale"].default_value = 55.0
            L(geo.outputs["Position"], vor.inputs["Vector"])
            pel = N("ShaderNodeMapRange")
            pel.inputs["From Min"].default_value = 0.22
            pel.inputs["From Max"].default_value = 0.42
            pel.inputs["To Min"].default_value = 1.0
            pel.inputs["To Max"].default_value = 0.0
            L(vor.outputs["Distance"], pel.inputs["Value"])
            rnd = N("ShaderNodeSeparateColor")
            L(vor.outputs["Color"], rnd.inputs["Color"])
            pnz = N("ShaderNodeTexNoise")
            pnz.inputs["Scale"].default_value = 0.7
            pnz.inputs["Detail"].default_value = 3.0
            L(geo.outputs["Position"], pnz.inputs["Vector"])
            patch = N("ShaderNodeMapRange")
            patch.inputs["From Min"].default_value = 0.35
            patch.inputs["From Max"].default_value = 0.7
            patch.inputs["To Min"].default_value = 0.25
            patch.inputs["To Max"].default_value = 1.3
            L(pnz.outputs["Fac"], patch.inputs["Value"])
            dens = N("ShaderNodeMath")
            dens.operation = "MULTIPLY"
            L(sep.outputs["Green"], dens.inputs[0])
            L(patch.outputs[0], dens.inputs[1])
            dens2 = N("ShaderNodeMath")
            dens2.operation = "MULTIPLY"
            L(dens.outputs[0], dens2.inputs[0])
            dens2.inputs[1].default_value = 1.3 * min(1.5, k)
            has = N("ShaderNodeMath")
            has.operation = "LESS_THAN"
            L(rnd.outputs["Red"], has.inputs[0])
            L(dens2.outputs[0], has.inputs[1])
            marb0 = N("ShaderNodeMath")
            marb0.operation = "MULTIPLY"
            L(pel.outputs[0], marb0.inputs[0])
            L(has.outputs[0], marb0.inputs[1])
            # bigger chunks of rubber (3-6 cm), irregular, dotted about: more
            # in the marbles band, a few anywhere off the line
            wob = N("ShaderNodeTexNoise")
            wob.inputs["Scale"].default_value = 40.0
            L(geo.outputs["Position"], wob.inputs["Vector"])
            wv = N("ShaderNodeVectorMath")
            wv.operation = "MULTIPLY_ADD"
            L(wob.outputs["Color"], wv.inputs[0])
            wv.inputs[1].default_value = (0.02, 0.02, 0.02)
            L(geo.outputs["Position"], wv.inputs[2])
            vch = N("ShaderNodeTexVoronoi")
            vch.inputs["Scale"].default_value = 9.0
            L(wv.outputs[0], vch.inputs["Vector"])
            chp = N("ShaderNodeMapRange")
            chp.inputs["From Min"].default_value = 0.12
            chp.inputs["From Max"].default_value = 0.22
            chp.inputs["To Min"].default_value = 1.0
            chp.inputs["To Max"].default_value = 0.0
            L(vch.outputs["Distance"], chp.inputs["Value"])
            chr_ = N("ShaderNodeSeparateColor")
            L(vch.outputs["Color"], chr_.inputs["Color"])
            chd = N("ShaderNodeMath")
            chd.operation = "MULTIPLY_ADD"
            L(sep.outputs["Green"], chd.inputs[0])
            chd.inputs[1].default_value = 0.3 * min(1.5, k)
            chd.inputs[2].default_value = 0.02 * min(1.5, k)
            offl = N("ShaderNodeMath")                        # not on the line itself
            offl.operation = "MULTIPLY_ADD"
            L(sep.outputs["Red"], offl.inputs[0])
            offl.inputs[1].default_value = -1.0
            offl.inputs[2].default_value = 1.0
            chd2 = N("ShaderNodeMath")
            chd2.operation = "MULTIPLY"
            L(chd.outputs[0], chd2.inputs[0])
            L(offl.outputs[0], chd2.inputs[1])
            chh = N("ShaderNodeMath")
            chh.operation = "LESS_THAN"
            L(chr_.outputs["Red"], chh.inputs[0])
            L(chd2.outputs[0], chh.inputs[1])
            chunk = N("ShaderNodeMath")
            chunk.operation = "MULTIPLY"
            L(chp.outputs[0], chunk.inputs[0])
            L(chh.outputs[0], chunk.inputs[1])
            marb = N("ShaderNodeMath")
            marb.operation = "MAXIMUM"
            L(marb0.outputs[0], marb.inputs[0])
            L(chunk.outputs[0], marb.inputs[1])
            # fine rubber dust in the marbles band darkens it a little too
            haze = N("ShaderNodeMath")
            haze.operation = "MULTIPLY_ADD"
            L(sep.outputs["Green"], haze.inputs[0])
            haze.inputs[1].default_value = 0.22 * k
            L(marb.outputs[0], haze.inputs[2])
            dark = N("ShaderNodeMath")
            dark.operation = "MULTIPLY_ADD"
            L(sep.outputs["Red"], dark.inputs[0])
            dark.inputs[1].default_value = (0.72 if road else 0.75) * k
            L(haze.outputs[0], dark.inputs[2])
            amt = N("ShaderNodeMath")
            amt.operation = "MINIMUM"
            L(dark.outputs[0], amt.inputs[0])
            amt.inputs[1].default_value = 0.9
            mix = N("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            L(amt.outputs[0], mix.inputs["Factor"])
            mix.inputs["B"].default_value = (0.11, 0.105, 0.10, 1.0)   # rubber
            bc = bs.inputs["Base Color"]
            if bc.is_linked:
                L(bc.links[0].from_socket, mix.inputs["A"])
            else:
                mix.inputs["A"].default_value = bc.default_value
            L(mix.outputs["Result"], bc)
            # rubbered line is a touch smoother (picks up a sheen)
            rg = bs.inputs["Roughness"]
            sub = N("ShaderNodeMath")
            sub.operation = "MULTIPLY_ADD"
            L(sep.outputs["Red"], sub.inputs[0])
            sub.inputs[1].default_value = -0.12 * k
            if rg.is_linked:
                L(rg.links[0].from_socket, sub.inputs[2])
            else:
                sub.inputs[2].default_value = rg.default_value
            L(sub.outputs[0], rg)
            n += 1
    print(f"track rubber: {W}x{H} map at {cell:.2f} m from {len(pts)} tyre samples, {n} materials (x{k:.2f})", flush=True)


GRAVEL_WORDS = ("grvl", "gravel", "sand", "trap")


def kerb_grid(track_objs, words=None):
    """Triangles on the ground (x, y) of the track materials named with one
    of `words` (default kerbs), in 2 m cells."""
    words = words or KERB_WORDS
    grid = {}
    for o in track_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        idx = [i for i, sl in enumerate(o.material_slots)
               if sl.material and any(w in sl.material.name.lower() for w in words)]
        if not idx:
            continue
        me = o.data
        mw = o.matrix_world
        co = [mw @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        for lt in me.loop_triangles:
            if lt.material_index not in idx:
                continue
            t = [co[v] for v in lt.vertices]
            xs, ys = [p.x for p in t], [p.y for p in t]
            if max(xs) - min(xs) > 60 or max(ys) - min(ys) > 60:
                continue
            tri = ((t[0].x, t[0].y), (t[1].x, t[1].y), (t[2].x, t[2].y))
            for gx in range(int(math.floor(min(xs) / 2)), int(math.floor(max(xs) / 2)) + 1):
                for gy in range(int(math.floor(min(ys) / 2)), int(math.floor(max(ys) / 2)) + 1):
                    grid.setdefault((gx, gy), []).append(tri)
    return grid


def on_kerb(grid, x, y):
    for a, b, c in grid.get((int(math.floor(x / 2)), int(math.floor(y / 2))), ()):
        d0 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        d1 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0])
        d2 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0])
        if (d0 >= 0 and d1 >= 0 and d2 >= 0) or (d0 <= 0 and d1 <= 0 and d2 <= 0):
            return True
    return False


def _fx_material(kind):
    name = "lmu_fx_" + kind
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    info = nt.nodes.new("ShaderNodeObjectInfo")
    if kind == "dust":
        # Dry gravel dust: light tan, scatters forward, and broken up into
        # billows and wisps by world-space turbulent noise, so overlapping puffs
        # merge into one cloud instead of reading as separate round sprites.
        N, L = nt.nodes.new, nt.links.new

        def mth(op, a=None, b=None, v2=None):
            m_ = N("ShaderNodeMath")
            m_.operation = op
            L(a, m_.inputs[0])
            if b is not None:
                L(b, m_.inputs[1])
            elif v2 is not None:
                m_.inputs[1].default_value = v2
            return m_.outputs[0]

        vol = N("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (0.74, 0.65, 0.52, 1.0)
        vol.inputs["Anisotropy"].default_value = 0.45
        tc = N("ShaderNodeTexCoord")
        geo = N("ShaderNodeNewGeometry")
        # pattern drifts partly with the puff (not frozen to the world)
        drift = N("ShaderNodeVectorMath")
        drift.operation = "MULTIPLY_ADD"
        L(info.outputs["Location"], drift.inputs[0])
        drift.inputs[1].default_value = (-0.55, -0.55, -0.55)
        L(geo.outputs["Position"], drift.inputs[2])
        # domain warp -> swirly billows
        warp = N("ShaderNodeTexNoise")
        warp.inputs["Scale"].default_value = 0.55
        warp.inputs["Detail"].default_value = 2.0
        L(drift.outputs[0], warp.inputs["Vector"])
        wv = N("ShaderNodeVectorMath")
        wv.operation = "MULTIPLY_ADD"
        L(warp.outputs["Color"], wv.inputs[0])
        wv.inputs[1].default_value = (1.6, 1.6, 1.6)
        L(drift.outputs[0], wv.inputs[2])
        big = N("ShaderNodeTexNoise")
        big.inputs["Scale"].default_value = 1.1
        big.inputs["Detail"].default_value = 4.0
        big.inputs["Roughness"].default_value = 0.62
        L(wv.outputs[0], big.inputs["Vector"])
        bill = N("ShaderNodeMapRange")
        bill.interpolation_type = "SMOOTHSTEP"
        bill.inputs["From Min"].default_value = 0.40
        bill.inputs["From Max"].default_value = 0.72
        L(big.outputs["Fac"], bill.inputs["Value"])
        fine = N("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value = 6.0
        fine.inputs["Detail"].default_value = 3.0
        L(wv.outputs[0], fine.inputs["Vector"])
        wisp = N("ShaderNodeMapRange")
        wisp.inputs["From Min"].default_value = 0.3
        wisp.inputs["From Max"].default_value = 0.7
        wisp.inputs["To Min"].default_value = 0.35
        L(fine.outputs["Fac"], wisp.inputs["Value"])
        # soft falloff from each puff's centre; the sphere mesh is a bit
        # bigger than the falloff so its facets never show
        grad = N("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"
        L(tc.outputs["Object"], grad.inputs["Vector"])
        soft = mth("POWER", grad.outputs["Fac"], v2=2.0)
        d = mth("MULTIPLY", mth("MULTIPLY", soft, bill.outputs["Result"]), wisp.outputs["Result"])
        d = mth("MULTIPLY", d, info.outputs["Alpha"])
        d = mth("MULTIPLY", d, v2=float(os.environ.get("LMU_DUST_DENSITY", "6.0")))
        L(d, vol.inputs["Density"])
        L(vol.outputs[0], out.inputs["Volume"])
        return m
    if kind == "spark":
        em = nt.nodes.new("ShaderNodeEmission")
        bb = nt.nodes.new("ShaderNodeBlackbody")
        bb.inputs[0].default_value = 2100.0             # hot steel / titanium skid, white-hot core
        nt.links.new(bb.outputs[0], em.inputs["Color"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = float(os.environ.get("LMU_SPARK_GLOW", "42"))
        nt.links.new(info.outputs["Alpha"], mul.inputs[0])   # per-burst fade
        # bright head fading along the streak (what the shutter smears)
        tcs = nt.nodes.new("ShaderNodeTexCoord")
        sxy = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tcs.outputs["UV"], sxy.inputs[0])
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 1.8
        nt.links.new(sxy.outputs["X"], pw.inputs[0])
        mul2 = nt.nodes.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"
        nt.links.new(mul.outputs[0], mul2.inputs[0])
        nt.links.new(pw.outputs[0], mul2.inputs[1])
        nt.links.new(mul2.outputs[0], em.inputs["Strength"])
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    else:
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bs.inputs["Base Color"].default_value = (0.025, 0.024, 0.023, 1.0) if kind == "rubber" else (0.21, 0.19, 0.16, 1.0)
        bs.inputs["Roughness"].default_value = 0.6 if kind == "rubber" else 0.95
        mix = nt.nodes.new("ShaderNodeMixShader")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(info.outputs["Alpha"], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(bs.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def _burst(kind, f0, tracks, fps, width):
    """One burst as a mesh of small crossed streaks whose positions are shape
    keys, one per frame from f0. tracks: per particle a list of (head, tail)
    Vectors per frame (None once gone)."""
    L = max(len(t) for t in tracks)
    nverts = 8 * len(tracks)

    def frame_verts(k):
        vs = []
        for tr in tracks:
            if k < len(tr) and tr[k] is not None:
                h, t = tr[k]
            else:
                last = next((x for x in reversed(tr) if x is not None), None)
                h = t = last[0] if last else Vector((0, 0, -1e4))
            d = h - t
            if d.length < 1e-4:
                d = Vector((0.0, 0.0, 1e-3))
            a = d.cross(Vector((0.0, 0.0, 1.0)))
            if a.length < 1e-6:
                a = d.cross(Vector((1.0, 0.0, 0.0)))
            a = a.normalized() * (width / 2)
            b = d.cross(a).normalized() * (width / 2)
            alive = k < len(tr) and tr[k] is not None
            if not alive:
                a = b = Vector((0.0, 0.0, 0.0))
            at, bt = a * 0.3, b * 0.3                     # thin tail: a streak, not a bar
            vs += [t - at, t + at, h + a, h - a, t - bt, t + bt, h + b, h - b]
        return vs

    me = bpy.data.meshes.new(f"fx_{kind}_{f0}")
    v0 = frame_verts(0)
    faces = []
    for i in range(len(tracks)):
        o = 8 * i
        faces += [(o, o + 1, o + 2, o + 3), (o + 4, o + 5, o + 6, o + 7)]
    me.from_pydata([tuple(v) for v in v0], [], faces)
    uv = me.uv_layers.new(name="UVMap")                 # u: 0 at the tail, 1 at the head
    us = {0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 0.0, 6: 1.0, 7: 1.0}
    for poly in me.polygons:
        for li in poly.loop_indices:
            uv.data[li].uv = (us[me.loops[li].vertex_index % 8], 0.5)
    me.materials.append(_fx_material(kind))
    ob = bpy.data.objects.new(f"fx_{kind}_{f0}", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    key = me.shape_keys
    for k in range(L):
        kb = ob.shape_key_add(name=f"f{k}", from_mix=False)
        kb.data.foreach_set("co", np.array([c for v in frame_verts(k) for c in v], dtype=np.float32))
        fr = np.array([f0 + k - 1, f0 + k, f0 + k + 1], dtype=np.float32)
        animate(key, f'key_blocks["f{k}"].value', [[0.0, 1.0, 0.0]], fr, interp="CONSTANT")
    # visible only during the burst; per-burst fade through the object colour alpha
    fr = np.array([f0 - 1, f0, f0 + L], dtype=np.float32)
    animate(ob, "hide_render", [[1.0, 0.0, 1.0]], fr, interp="CONSTANT")
    fade = [1.0 if i < L * 0.35 else max(0.0, 1.0 - (i - L * 0.35) / (L * 0.65)) for i in range(L + 1)]
    animate(ob, "color", [[1.0] * (L + 1), [1.0] * (L + 1), [1.0] * (L + 1), fade],
            np.arange(f0, f0 + L + 1, dtype=np.float32))
    ob.visible_shadow = False
    return ob


def _spark_trails(f0, trails, lives, leads, fps, width, ride=None):
    """Sparks as thin curved ribbons (two crossed ones, tapering to the tail) along the line each really flew.
    trails: per launch frame (frames, sparks, points, 3) from car_air.fly, head first. ride(k): where the car is k frames in;
    the ribbons ride along with it during the exposure (their own movement is already drawn in them: without this a
    camera that follows the car dragged every spark into a sheet of flame)."""
    n = trails[0].shape[2]
    N = sum(t.shape[1] for t in trails)
    L = max(l + int(v.max()) for l, v in zip(leads, lives))
    rng = np.random.default_rng(f0)
    size = np.concatenate([rng.uniform(0.6, 1.5, t.shape[1]) for t in trails])
    taper = np.linspace(1.0, 0.25, n)

    def verts(k):
        X, live = np.zeros((N, n, 3)), np.zeros(N)
        a = 0
        for t, v, l in zip(trails, lives, leads):
            b = a + t.shape[1]
            f = min(max(k - l, 0), t.shape[0] - 1)
            X[a:b] = t[f]
            age = (k - l) / np.maximum(1, v)
            live[a:b] = np.where((k >= l) & (k - l < v), np.clip(1.25 - age, 0, 1) ** 0.6, 0)     # they burn away
            a = b
        d = np.gradient(X, axis=1)
        d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9)
        s = np.cross(d, [0.0, 0.0, 1.0])
        s /= np.maximum(np.linalg.norm(s, axis=2, keepdims=True), 1e-9)
        u = np.cross(s, d)
        w = (width / 2) * taper[None, :, None] * size[:, None, None] * live[:, None, None]
        X = X - ride(k)
        return np.stack([X - s * w, X + s * w, X - u * w, X + u * w], 2).reshape(-1, 3)

    faces, us = [], []
    for i in range(N):
        for j in range(n - 1):
            o = (i * n + j) * 4
            for c in (0, 2):
                faces.append((o + c, o + c + 1, o + c + 5, o + c + 4))
                h, t = 1 - j / (n - 1), 1 - (j + 1) / (n - 1)
                us += [h, h, t, t]
    me = bpy.data.meshes.new(f"fx_spark_{f0}")
    me.from_pydata(verts(0).tolist(), [], faces)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.stack([us, np.full(len(us), 0.5)], 1).astype(np.float32).ravel())
    me.materials.append(_fx_material("spark"))
    ob = bpy.data.objects.new(f"fx_spark_{f0}", me)
    animate(ob, "location", [list(q) for q in np.array([ride(k) for k in range(-1, L + 2)]).T], np.arange(f0 - 1, f0 + L + 2, dtype=np.float32))
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    for k in range(L):
        kb = ob.shape_key_add(name=f"f{k}", from_mix=False)
        kb.data.foreach_set("co", verts(k).astype(np.float32).ravel())
        animate(me.shape_keys, f'key_blocks["f{k}"].value', [[0.0, 1.0, 0.0]], np.array([f0 + k - 1, f0 + k, f0 + k + 1], dtype=np.float32), interp="CONSTANT")
    animate(ob, "hide_render", [[1.0, 0.0, 1.0]], np.array([f0 - 1, f0, f0 + L], dtype=np.float32), interp="CONSTANT")
    fade = [1.0 if i < L * 0.35 else max(0.0, 1.0 - (i - L * 0.35) / (L * 0.65)) for i in range(L + 1)]
    animate(ob, "color", [[1.0] * (L + 1)] * 3 + [fade], np.arange(f0, f0 + L + 1, dtype=np.float32))
    ob.visible_shadow = False
    return ob


def _puffs(f0, tracks):
    """Dust as volumetric puffs: one small object per puff (they share one
    sphere mesh), moved and scaled per frame, so each puff's density can
    fall off softly from its own centre. tracks: per puff a list of
    (centre, radius) per frame (None before it's born)."""
    mesh = bpy.data.meshes.get("lmu_puff2")
    if mesh is None:
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.12)   # falloff ends at 1.0
        mesh = bpy.data.meshes.new("lmu_puff2")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(_fx_material("dust"))
    n_obj = 0
    for tr in tracks:
        born = next((k for k, x in enumerate(tr) if x is not None), None)
        if born is None:
            continue
        life = [x for x in tr[born:] if x is not None]
        L = len(life)
        if L < 2:
            continue
        ob = bpy.data.objects.new(f"fx_dust_{f0}_{n_obj}", mesh)
        bpy.context.scene.collection.objects.link(ob)
        fr = np.arange(f0 + born, f0 + born + L, dtype=np.float32)
        animate(ob, "location", [[c[k] for c, _ in life] for k in range(3)], fr)
        animate(ob, "scale", [[r for _, r in life]] * 3, fr)
        animate(ob, "hide_render", [[1.0, 0.0, 1.0]], np.array([fr[0] - 1, fr[0], fr[-1] + 1], dtype=np.float32),
                interp="CONSTANT")
        # fades in fast, thins out as it spreads (same dust in a bigger volume)
        r_0 = life[0][1]
        fade = [min(1.0, (k + 1) / 3.0) * (1.0 - k / L) ** 1.4 * (r_0 / max(r_0, life[k][1])) ** 0.6 for k in range(L)]
        animate(ob, "color", [[1.0] * L] * 3 + [fade], fr)
        ob.rotation_euler = (float(np.random.uniform(0, 6.3)), float(np.random.uniform(0, 6.3)), float(np.random.uniform(0, 6.3)))
        n_obj += 1
    return n_obj

_SMOKE_N = [0]
_SMOKE_OUT = [None]


def _smoke_dir():
    """Folder for the dust smoke grids: fx_dust in the render's own folder
    (deleted with the render), else a per-process folder in ~/.cache whose
    stale siblings (processes that are gone) are cleared out."""
    if _SMOKE_OUT[0]:
        d = os.path.join(_SMOKE_OUT[0], "fx_dust")
        os.makedirs(d, exist_ok=True)
        return d
    base = os.path.expanduser("~/.cache/lmu-replay-studio/dust")
    os.makedirs(base, exist_ok=True)
    for d in os.listdir(base):
        try:
            pid = int(d)
        except ValueError:
            continue
        if pid != os.getpid() and not os.path.exists(f"/proc/{pid}"):
            import shutil
            shutil.rmtree(os.path.join(base, d), ignore_errors=True)
    d = os.path.join(base, str(os.getpid()))
    os.makedirs(d, exist_ok=True)
    return d


def _baked_billows():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import native
    return native.lib("air") is not None


def _smoke_material():
    m = bpy.data.materials.get("lmu_fx_smoke")
    if m:
        return m
    m = bpy.data.materials.new("lmu_fx_smoke")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    vol = N("ShaderNodeVolumePrincipled")                 # reads the grid's "density"
    # light tan gravel dust (renders turn on volume bounces when there's dust)
    vol.inputs["Color"].default_value = (0.88, 0.80, 0.68, 1.0)
    vol.inputs["Anisotropy"].default_value = 0.25
    if _baked_billows():        # (the fine detail is in the grid already: _smoke_cloud)
        vol.inputs["Density"].default_value = float(os.environ.get("LMU_DUST_DENSITY", "4.0"))
        L(vol.outputs[0], out.inputs["Volume"])
        return m
    # gentle fine detail on top of the simulated billows (no hard thresholds)
    geo = N("ShaderNodeNewGeometry")
    nz = N("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.3
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.62
    nz.inputs["Distortion"].default_value = 0.6
    L(geo.outputs["Position"], nz.inputs["Vector"])
    mr = N("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value = 0.32
    mr.inputs["From Max"].default_value = 0.68
    mr.inputs["To Min"].default_value = 0.12
    mr.inputs["To Max"].default_value = 1.7
    L(nz.outputs["Fac"], mr.inputs["Value"])
    mul = N("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L(mr.outputs[0], mul.inputs[0])
    mul.inputs[1].default_value = float(os.environ.get("LMU_DUST_DENSITY", "4.0"))
    L(mul.outputs[0], vol.inputs["Density"])
    L(vol.outputs[0], out.inputs["Volume"])
    return m


def _tyre_smoke_material():
    """Tyre smoke: the dust volume in a cool grey-white, a bit thinner."""
    m = bpy.data.materials.get("lmu_fx_tyresmoke")
    if m:
        return m
    m = _smoke_material().copy()
    m.name = "lmu_fx_tyresmoke"
    for nd in m.node_tree.nodes:
        if nd.type == "PRINCIPLED_VOLUME":
            # greyer than dust: at 0.86 it lit up like fog in the sun (Dec 14)
            # cool blue-grey like real tyre smoke on video
            nd.inputs["Color"].default_value = (0.50, 0.53, 0.58, 1.0)
            # little forward scatter: backlit by the low sun it glowed like a lamp
            nd.inputs["Anisotropy"].default_value = 0.1
        if nd.type == "MATH" and nd.operation == "MULTIPLY" and not nd.inputs[1].links:
            nd.inputs[1].default_value *= 0.7 * 0.55 * float(os.environ.get("LMU_TYRE_SMOKE", "3.0"))
    return m


def _smoke_cloud(f0, tracks, seed=0, car_box=None, mat=None, subs=8, dilute=1.6, bits=None, air=None):
    """Dust as one smoke volume instead of separate puffs: every puff track
    is split into a handful of small particles that drift apart, and each
    frame they're splatted as soft gaussians into a density grid (mass kept,
    so the cloud thins as it spreads). The grids are written as an OpenVDB
    sequence and loaded as a Volume object - it renders like coloured smoke.
    tracks: per puff a list of (centre, radius) per frame (None before born).
    Returns the Volume object, or None if OpenVDB isn't there."""
    try:
        import openvdb as vdb
    except Exception:  # noqa: BLE001
        return None
    from concurrent.futures import ThreadPoolExecutor
    import ctypes
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import native
    rng = np.random.default_rng(1000 + seed)
    parts = []                     # (frame offsets k, centres (L,3), sigma (L,), mass (L,))
    for tr in tracks:
        born = next((k for k, x in enumerate(tr) if x is not None), None)
        if born is None:
            continue
        life = [x for x in tr[born:] if x is not None]
        L = len(life)
        if L < 2:
            continue
        C = np.array([tuple(c) for c, _ in life], dtype=np.float32)
        R = np.array([r for _, r in life], dtype=np.float32)
        t = np.arange(L, dtype=np.float32)
        fade = np.minimum(1.0, (t + 1) / 3.0) * (1.0 - t / L) ** 1.3
        for _ in range(subs):
            # each sub-particle wanders off the puff centre by up to ~0.7 r,
            # along a smooth random path (billows, not a sphere)
            ph = rng.uniform(0, 6.3, 3)
            fr = rng.uniform(0.4, 1.1, 3)
            off = np.stack([np.sin(t / L * fr[i] * 6.3 + ph[i]) for i in range(3)], 1) * rng.uniform(0.3, 0.7)
            off[:, 2] = np.abs(off[:, 2]) * 0.8
            Ck = C + off * R[:, None]
            sig = R * float(rng.uniform(0.22, 0.45))
            mass = fade * (R[0] / R) ** dilute / float(subs) * float(rng.uniform(0.5, 1.5))
            parts.append((born, Ck, sig, mass))
    for born, C, Z, fade in bits or ():       # from car_air.carry: every bit already flew its own way
        parts.append((born, C, Z, fade * (Z[0] / Z) ** dilute * float(rng.uniform(0.5, 1.5)) / 7.0))
    if not parts:
        return None
    allc = np.concatenate([p[1] for p in parts]).astype(np.float32)
    alls = np.concatenate([np.asarray(p[2], np.float32) for p in parts])
    allm = np.concatenate([np.asarray(p[3], np.float32) for p in parts])
    allk = np.concatenate([np.arange(p[0], p[0] + len(p[1])) for p in parts])
    n_fr = int(allk.max()) + 1
    ok = np.flatnonzero(allm > 1e-4)
    if not len(ok):
        return None
    ok = ok[np.argsort(allk[ok], kind="stable")]
    allc, alls, allm = allc[ok], alls[ok], allm[ok]
    cut = np.searchsorted(allk[ok], np.arange(n_fr + 1))
    # room for the whole puff (the kernel reaches 2.6 sigma): a puff cut off by the
    # grid's side shows as a flat-faced box of smoke
    smax = float(alls.max())
    lo = allc.min(0) - 3.0 * smax
    hi = allc.max(0) + 3.0 * smax
    ext = hi - lo
    vs = max(0.1, float((ext[0] * ext[1] * ext[2] / 5e6) ** (1 / 3)))
    dims = np.maximum(1, np.ceil(ext / vs).astype(int))
    d = os.path.join(_smoke_dir(), f"c{_SMOKE_N[0]:03d}")
    _SMOKE_N[0] += 1
    os.makedirs(d, exist_ok=True)
    billow = None
    if native.lib("air") is not None:
        billow, lo_ = np.empty(tuple(dims), np.float32), np.asarray(lo, np.float64)
        native.lib("air").billow(ctypes.c_void_p(lo_.ctypes.data), ctypes.c_double(vs), *(int(x_) for x_ in dims), ctypes.c_void_p(billow.ctypes.data), native.THREADS)
    if car_box:
        gx = (lo[0] + (np.arange(dims[0]) + 0.5) * vs).astype(np.float32)[:, None, None]
        gy = (lo[1] + (np.arange(dims[1]) + 0.5) * vs).astype(np.float32)[None, :, None]
        gz = (lo[2] + (np.arange(dims[2]) + 0.5) * vs).astype(np.float32)[None, None, :]

    def one_frame(k):
        # the box the smoke fills in this frame (a young cloud is a corner of the
        # whole grid): only that is cleared, filled and written
        w = slice(cut[k], cut[k + 1])
        q, sv, mm = (allc[w] - lo) / vs - 0.5, np.maximum(0.5, alls[w] / vs), allm[w]
        b0, b1 = np.zeros(3, int), np.ones(3, int)
        if len(q):
            r_ = np.ceil(2.6 * sv)[:, None] + 1
            b0 = np.clip(np.floor((q - r_).min(0)).astype(int), 0, dims - 1)
            b1 = np.clip(np.ceil((q + r_).max(0)).astype(int) + 2, b0 + 1, dims)
        grid = np.zeros(tuple(b1 - b0), dtype=np.float32)
        lib_ = native.lib("air")
        if lib_ is not None and len(q):
            q_, sv_, mm_ = (np.ascontiguousarray(x_, np.float32) for x_ in (q - b0, sv, mm))
            lib_.splat(ctypes.c_long(len(q_)), *(ctypes.c_void_p(x_.ctypes.data) for x_ in (q_, sv_, mm_, grid)), *(int(x_) for x_ in grid.shape))
            q = q[:0]
        # puffs of about one size together: put down as points, then blurred once to that size
        size = np.round(np.log(sv / 0.5) / math.log(1.18)).astype(int)
        for z in np.unique(size) if len(q) else ():
            m_ = size == z
            s_ = 0.5 * 1.18 ** z
            rad = int(math.ceil(2.6 * s_))
            c0 = np.floor(q[m_].min(0)).astype(int) - rad
            n_ = np.floor(q[m_].max(0)).astype(int) + rad + 2 - c0
            f_ = q[m_] - c0
            i_ = np.floor(f_).astype(int)
            f_ = f_ - i_
            box = np.zeros(int(n_.prod()), np.float32)
            for c_ in range(8):
                e = np.array([c_ >> 2, c_ >> 1 & 1, c_ & 1])
                j = i_ + e
                wt = np.prod(np.where(e, f_, 1 - f_), 1) * mm[m_]
                box += np.bincount((j[:, 0] * n_[1] + j[:, 1]) * n_[2] + j[:, 2], wt, len(box)).astype(np.float32)
            box = box.reshape(n_)
            # a gaussian that falls to exactly zero at the kernel's edge: a plain cut-off
            # one left a faint cube round every puff, and big puffs added up to visible boxes
            ax = np.arange(-rad, rad + 1)
            g1 = np.maximum(0.0, np.exp(-0.5 * (ax / s_) ** 2) - math.exp(-0.5 * ((rad + 0.5) / s_) ** 2))
            for ax_ in range(3):
                src_ = np.moveaxis(box, ax_, 0)
                out = np.zeros_like(box)
                dst = np.moveaxis(out, ax_, 0)
                N_ = len(src_)
                for o_, g_ in zip(ax, g1):
                    if abs(o_) < N_ and g_ > 0:
                        dst[max(0, o_):N_ + min(0, o_)] += np.float32(g_) * src_[max(0, -o_):N_ - max(0, o_)]
                box = out
            a0, a1 = np.maximum(c0, b0), np.minimum(c0 + n_, b1)
            if (a1 > a0).all():
                grid[tuple(slice(*x) for x in zip(a0 - b0, a1 - b0))] += box[tuple(slice(*x) for x in zip(a0 - c0, a1 - c0))]
        if car_box and k < len(car_box):
            # clear the car's own space (soft edges), so the dust goes round it
            (cc, cf) = car_box[k]
            fx_, fy_, fz_ = gx[b0[0]:b1[0]], gy[:, b0[1]:b1[1]], gz[:, :, b0[2]:b1[2]]
            lf = np.abs((fx_ - cc.x) * cf.x + (fy_ - cc.y) * cf.y)
            ls = np.abs(-(fx_ - cc.x) * cf.y + (fy_ - cc.y) * cf.x)
            h = fz_ - cc.z
            inside = (np.clip((2.5 - lf) / 0.4, 0, 1) * np.clip((1.1 - ls) / 0.3, 0, 1)
                      * np.clip((1.35 - h) / 0.3, 0, 1))
            grid *= (1.0 - inside).astype(np.float32)
        if billow is not None:
            grid *= billow[tuple(slice(*x_) for x_ in zip(b0, b1))]
        if air is not None:
            air.bodies(lo, vs, b0, grid, f0 - 1 + k)
        fg = vdb.FloatGrid()
        fg.copyFromArray(grid, ijk=tuple(int(v) for v in b0), tolerance=2e-3)
        fg.name = "density"
        fg.saveFloatAsHalf = True
        fg.transform = vdb.createLinearTransform(matrix=[[vs, 0, 0, 0], [0, vs, 0, 0], [0, 0, vs, 0],
                                                         [float(lo[0]), float(lo[1]), float(lo[2]), 1]])
        vdb.write(os.path.join(d, f"dust_{k + 1:04d}.vdb"), grids=[fg])

    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        list(ex.map(one_frame, range(n_fr)))
    vol = bpy.data.volumes.new(f"fx_smoke_{f0}")
    vol.filepath = os.path.join(d, "dust_0001.vdb")
    vol.is_sequence = True
    vol.frame_duration = n_fr
    vol.frame_start = f0
    vol.sequence_mode = "CLIP"
    vol.materials.append(mat or _smoke_material())
    ob = bpy.data.objects.new(f"fx_smoke_{f0}", vol)
    bpy.context.scene.collection.objects.link(ob)
    return ob




_ROAD_Z = {}
_ROAD_PARTS = []        # [world box x0 y0 z0 x1 y1 z1, object, BVH (built on first use)] of the track's meshes


def set_road_parts(track_objs):
    """The meshes road_z looks for the road in."""
    _ROAD_Z.clear()
    _ROAD_PARTS.clear()
    for o in track_objs:
        try:
            if o.type != "MESH" or not o.data.polygons or o.hide_viewport:
                continue
            c = [o.matrix_world @ Vector(b) for b in o.bound_box]
        except ReferenceError:      # removed since (tree cards)
            continue
        _ROAD_PARTS.append([min(v.x for v in c), min(v.y for v in c), min(v.z for v in c),
                            max(v.x for v in c), max(v.y for v in c), max(v.z for v in c), o, None])


def road_z(p, car_z, exact=False):
    """Height of the road (or kerb / grass) under p. A car's replay position
    is its origin, ~0.34 m above the tyres' contact patch: skid marks laid at
    that height floated in the air (and showed through low smoke), and the
    smoke's 'ground' was a third of a metre up. Cars and effects are skipped."""
    key = (round(p.x * 4), round(p.y * 4))
    z = None if exact else _ROAD_Z.get(key)      # (25 cm squares: up to 4 cm out on Raidillon)
    if z is not None:
        return z
    # rays against the track's own meshes only: scene.ray_cast goes through every
    # instance (a million grass clumps and trees) for each point
    top = car_z + 1.5
    z = car_z - 0.34
    best = None
    for part in _ROAD_PARTS:
        x0, y0, z0, x1, y1, z1, ob = part[:7]
        if not (x0 <= p.x <= x1 and y0 <= p.y <= y1 and z0 <= top and z1 >= top - 4.0):
            continue
        if part[7] is None:
            from mathutils.bvhtree import BVHTree
            mw = ob.matrix_world.copy()
            mi = mw.inverted()
            part[7] = (BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get()), mw, mi,
                       mi.to_3x3().transposed(), mi.to_3x3() @ Vector((0, 0, -1)))
        bvh, mw, mi, nm_, dl = part[7]
        o = Vector((p.x, p.y, top))
        for _ in range(6):
            loc, nrm, _i, _d = bvh.ray_cast(mi @ o, dl)
            if loc is None:
                break
            loc = mw @ loc
            if loc.z < top - 4.0:
                break
            if (nm_ @ nrm).normalized().z < 0.5:
                o = loc - Vector((0, 0, 0.002))
                continue
            if best is None or loc.z > best:
                best = loc.z
            break
    if best is not None:
        z = best
    if not exact:
        _ROAD_Z[key] = z
    return z


def wheel_locks(car, fps, n):
    """Front wheels that stop turning while the car still moves (a lockup),
    from the replay's own wheel rotations (the rim nodes, every frame).
    Returns per frame: 0 none, +1 left front, -1 right front locked.
    Rolling makes v / r / fps radians a frame; at 30 fps that folds over a
    full turn at ~64 m/s, so frames near those speeds are skipped."""
    wr = car.get("wheel_speed")
    if wr and any(any(w) for w in wr):
        # the replay's own wheel speeds: a wheel turning at less than half the car's pace is sliding
        W = np.array(wr[:n], dtype=np.float64)
        out = np.zeros(n)
        P = np.array([f[0:3] if f else [np.nan] * 3 for f in (car.get("frames") or [])[:n]], dtype=np.float64)
        if len(P) < 4:
            return out
        v = np.linalg.norm(np.gradient(P, axis=0), axis=1) * fps
        for k, side in ((0, 1.0), (1, -1.0)):
            stop = (v[:len(W)] > 6.0) & (np.abs(W[:len(P), k]) * 0.34 < 0.5 * v[:len(W)])
            out[:len(stop)][stop & (out[:len(stop)] == 0)] = side
        return out
    nodes = [x.lower() for x in (car.get("nodes") or [])]
    fr = car.get("frames") or []
    out = np.zeros(n)
    if not nodes or len(fr) < 4:
        return out
    P = np.array([f[0:3] if f else [np.nan] * 3 for f in fr[:n]], dtype=np.float64)
    v = np.linalg.norm(np.gradient(P, axis=0), axis=1) * fps
    R = 0.36
    e = v / R / fps
    fold = np.abs(e - 2 * np.pi * np.round(e / (2 * np.pi)))
    usable = (v > 12.0) & ((e < 2.6) | (fold > 0.6))
    w = max(2, min(int(0.1 * fps), max(2, n)))
    for side, keys in ((1.0, ("lf", "fl")), (-1.0, ("rf", "fr"))):
        ri = next((i for i, nm in enumerate(nodes)
                   if "rim" in nm and "blur" not in nm and any("_" + k in nm or k + "_" in nm for k in keys)), None)
        if ri is None:
            continue
        o = 8 + 10 * ri
        Q = np.array([f[o + 3:o + 7] if f and len(f) > o + 6 else [np.nan] * 4 for f in fr[:n]], dtype=np.float64)
        d = np.abs(np.sum(Q[1:] * Q[:-1], axis=1)).clip(0, 1)
        a = np.concatenate([[np.nan], 2 * np.arccos(d)])
        stop = usable & np.isfinite(a) & (a < 0.12 * np.minimum(e, np.pi))
        # needs a few frames in a row (one still frame can be a replay hiccup)
        run = np.convolve(stop.astype(float), np.ones(w), mode="same") >= w - 0.5
        out[run & (out == 0)] = side
    return out


def _skid_marks(marks, n):
    """Fresh lockup marks: a dark rubber strip under the locked tyre that
    appears as the tyre slides along (each point carries the frame it was
    laid, the material shows it from then on) and stays on the road."""
    verts, faces, born = [], [], []
    for pts in marks:
        if len(pts) < 2:
            continue
        for j, (p, k) in enumerate(pts):
            q = pts[min(j + 1, len(pts) - 1)][0] - pts[max(j - 1, 0)][0]
            q.z = 0.0
            if q.length < 1e-4:
                q = Vector((1, 0, 0))
            s = Vector((q.y, -q.x, 0.0)).normalized()
            # a lock leaves a ~25 cm wide mark, darkest in the middle of the slide
            for sgn in (-1.0, 1.0):
                verts.append(tuple(p + s * (0.13 * sgn) + Vector((0, 0, 0.006))))
                born.append(float(k + 1))
            if j:
                b = len(verts) - 4
                faces.append((b, b + 1, b + 3, b + 2))
    if not faces:
        return None
    me = bpy.data.meshes.new("fx_skidmarks")
    me.from_pydata(verts, [], faces)
    at = me.attributes.new("born", "FLOAT", "POINT")
    at.data.foreach_set("value", born)
    ob = bpy.data.objects.new("fx_skidmarks", me)
    bpy.context.scene.collection.objects.link(ob)
    if hasattr(ob, "visible_shadow"):
        ob.visible_shadow = False
    m = bpy.data.materials.new("lmu_fx_skid")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    bs = N("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (0.018, 0.017, 0.016, 1.0)
    bs.inputs["Roughness"].default_value = 0.55
    attr = N("ShaderNodeAttribute")
    attr.attribute_name = "born"
    now = N("ShaderNodeValue")
    now.name = "lmu_skid_now"
    gt = N("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    L(now.outputs[0], gt.inputs[0])
    L(attr.outputs["Fac"], gt.inputs[1])
    # streaky, not a flat strip: the tread leaves lines along the slide
    tc = N("ShaderNodeTexCoord")
    wave = N("ShaderNodeTexNoise")
    wave.inputs["Scale"].default_value = 40.0
    L(tc.outputs["Generated"], wave.inputs["Vector"])
    al = N("ShaderNodeMath")
    al.operation = "MULTIPLY"
    L(gt.outputs[0], al.inputs[0])
    mr = N("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.45
    mr.inputs["To Max"].default_value = 0.85
    L(wave.outputs["Fac"], mr.inputs["Value"])
    L(mr.outputs[0], al.inputs[1])
    L(al.outputs[0], bs.inputs["Alpha"])
    L(bs.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    frames = np.arange(1, n + 1, dtype=np.float32)
    animate(nt, 'nodes["lmu_skid_now"].outputs[0].default_value', [list(frames + 0.5)], frames)
    print(f"skid marks: {len(marks)} marks, {len(faces)} quads", flush=True)
    return ob


FX_EVENTS = []      # (kind, frame, car index) - logged for finding test windows


def add_car_fx(scene, shot, car_paths, cam_locs, track_objs):
    """Sparks and kerb debris like real GT racing footage: a short burst of
    glowing streaks from under the splitter / diffuser when a car bottoms out
    on a hard hit at speed (the car-hit detection: LMU telemetry vertical G
    for the player, replay heights for others), and a flick of gravel /
    dust when a tyre hits a kerb hard. Only for cars near the camera.
    shake.json 'sparks' / 'debris' (LMU_SPARKS / LMU_DEBRIS) scale them."""
    _SMOKE_OUT[0] = shot.get("out_dir")
    set_road_parts(track_objs)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import car_air
    air = car_air.CarAir([c_ for _r, c_ in CAR_ROOTS], shot["fps"], len(cam_locs))
    print("air: " + ", ".join(sorted({c_["f"]["name"] for c_ in air.cars if c_})), flush=True)
    ks, kd = shake_setting("sparks", 1.0), shake_setting("debris", 1.0)
    if ks <= 0 and kd <= 0 and shake_setting("dust", 1.0) <= 0:
        return
    fps = float(shot["fps"])
    dt = 1.0 / fps
    n = len(cam_locs)
    rng = np.random.default_rng(2024)
    grid = kerb_grid(track_objs) if kd > 0 else {}
    t0 = float(shot.get("start_time", 0.0))
    n_sp = n_db = 0
    g = Vector((0.0, 0.0, -9.81))

    def flick(c, k, o, v, life, v_ref, blur, min_len, lead=0, **kw):
        """Bits thrown from frame index k -> streaks for _burst (car_air.fly: any car's air moves them)."""
        life = np.maximum(2, np.asarray(life, int))
        P_, U_ = car_air.fly(air, c, k, np.array(o, float), np.array(v, float), life, rng, **kw)
        return car_air.streaks(P_, U_, np.array(v_ref, float), life, blur, min_len, lambda q: Vector(q), lead)

    for c, path in enumerate(car_paths):
        P = np.array([tuple(v) for v in path[:n]], dtype=np.float64)
        if len(P) < 6:
            continue
        present = P[:, 2] > -5000
        C = np.array([tuple(v) for v in cam_locs[:len(P)]])
        near = present & (np.linalg.norm(P - C, axis=1) < 120.0)
        if not near.any():
            continue
        vel = np.gradient(P, axis=0) * fps
        speed = np.linalg.norm(vel[:, :2], axis=1)
        car = CAR_ROOTS[c][1] if c < len(CAR_ROOTS) else {}
        # hits: sudden vertical acceleration (as car_motion_jolts)
        acc = np.zeros(len(P))
        acc[1:-1] = (P[2:, 2] - 2 * P[1:-1, 2] + P[:-2, 2]) / dt ** 2
        acc[np.abs(acc) > 400] = 0.0
        # (a photo is only a few sub-frames at ~16000 fps: keep the window
        # within them, or numpy's "same" convolve returns the longer array)
        w = max(3, min(int(0.3 * fps), len(P)))
        hp = acc - np.convolve(acc, np.ones(w) / w, mode="same")
        gv = telemetry_vert_g(shot, car, t0 + np.arange(len(P)) / fps)
        thr = 22.0                     # replay heights: only big, clear bottoming
        if gv is not None and np.isfinite(gv).sum() > 10:
            gv = np.nan_to_num(gv - np.nanmedian(gv))
            hp = (gv - np.convolve(gv, np.ones(w) / w, mode="same")) * 9.81 * 1.6
            thr = 19.0                 # telemetry: ~1.2 g sudden compression
        last = -1e9
        if ks > 0:
            # longitudinal acceleration: braking pitches the nose down (splitter
            # hits), otherwise it's the plank under the middle / rear
            along = np.gradient(speed) * fps
            i = 2
            while i < len(P) - 2:
                # bottoming out: the body is pushed UP hard (compression), at speed
                if not near[i] or speed[i] < 30.0 or hp[i] < thr or i - last < 1.0 * fps:
                    i += 1
                    continue
                if rng.random() > 0.8 * min(1.0, ks):
                    i += int(0.3 * fps)
                    continue
                # the contact lasts as long as the body stays compressed
                a_ = i
                while a_ > 1 and hp[a_ - 1] > thr * 0.5:
                    a_ -= 1
                b_ = i
                while b_ < len(P) - 2 and hp[b_ + 1] > thr * 0.5 and b_ - a_ < int(0.4 * fps):
                    b_ += 1
                last = b_
                fwd = Vector((vel[i, 0], vel[i, 1], 0.0)).normalized()
                side = Vector((fwd.y, -fwd.x, 0.0))
                # which end hit: front and rear axle heights each on their own (braking also puts the nose down)
                ends = ["front", "middle", "rear"]
                ca_ = air.cars[c]
                if ca_ is None:
                    i = b_ + 1
                    continue
                wb = ca_["f"]["wheelbase"] / 2
                zf = ca_["O"][:, 2] - wb * ca_["M"][:, 2, 1]
                zr = ca_["O"][:, 2] + wb * ca_["M"][:, 2, 1]
                j0, j1 = max(1, a_ - 1), min(len(P) - 1, b_ + 2)
                pf, pr = (max(0.0, float(np.max(np.diff(z_, 2)[j0 - 1:j1 - 1], initial=0.0))) for z_ in (zf, zr))
                tilt_ = (pf - pr) / max(1e-9, pf + pr) + (0.7 if along[i] < -8.0 else -0.15)
                share = np.exp(np.array([2.2 * tilt_, 0.0, -2.2 * tilt_]))
                share /= share.sum()
                # a tyre on a kerb lifts that side: the other side of the floor scrapes
                kside = 0.0
                if grid:
                    for r in (0.95, -0.95):
                        if on_kerb(grid, P[i, 0] + side.x * r, P[i, 1] + side.y * r):
                            kside -= r
                tracks = []
                peak = float(hp[a_:b_ + 1].max())
                for k in range(a_, b_ + 1):
                    # how hard it is pressed down times how fast it scrapes: that's the heat the sparks come from
                    amount = max(0.0, (hp[k] - thr * 0.5) / max(1e-3, peak - thr * 0.5))
                    fast_ = float(np.clip(speed[k] / 60.0, 0.3, 1.7))
                    cnt = int((30 + 62 * min(2.5, (peak - thr * 0.7) / 8.0)) * amount * max(1.0, ks) * fast_ ** 1.8)
                    if cnt < 1:
                        continue
                    o_, v_ = [], []
                    # (tunnel +x is the car's left or right alike; kside is along `side`)
                    lean = kside * (1.0 if Vector(tuple(ca_["M"][k][:, 0])).dot(side) > 0 else -1.0)
                    for e_, m_ in zip(ends, rng.multinomial(cnt, share)):
                        if m_:
                            q_, vc_ = car_air.scrape(air, c, k + 0.0, int(m_), e_, lean, rng)
                            o_.append(q_)
                    o_ = np.concatenate(o_)
                    # born all through the frame, not in one row per frame
                    vk = np.array(ca_["V"][k])
                    o_ = o_ - vk * (rng.random((cnt, 1)) * dt)
                    sd_, up_ = np.array(ca_["M"][k][:, 0]), np.array(ca_["M"][k][:, 2])
                    # (filmed: they keep most of the car's speed and hang behind it as a swarm; most go up, some splash out low)
                    low_ = rng.random((cnt, 1)) < 0.35
                    v_ = vk * rng.uniform(0.84, 1.0, (cnt, 1)) + sd_ * rng.normal(0, np.where(low_, 2.2, 0.7), (cnt, 1)) \
                        + up_ * (rng.gamma(2.6, 1.25, (cnt, 1)) * np.where(low_, 0.3, 1.0) * fast_ ** 0.6)
                    life = np.maximum(2, (fps * rng.gamma(3.0, 0.13, cnt) * fast_ ** 0.5 * (0.7 + 0.5 * amount)).astype(int))
                    tracks.append((car_air.fly(air, c, k, o_, v_, life, rng, tau=0.5, grav=1.0, swirl=2.4, scatter=1.6, trail=1.0 / 75.0, v_ref=vk, curl=3.4), life, k - a_))
                if tracks:
                    _spark_trails(a_ + 1, [q_[0] for q_ in tracks], [q_[1] for q_ in tracks], [q_[2] for q_ in tracks], fps, 0.0042,
                                  ride=lambda k_: np.array(air.pose(ca_, a_ + k_)[0]))
                    FX_EVENTS.append(("spark", a_ + 1, c))
                    n_sp += 1
                i = b_ + 1
                if n_sp > 150:
                    break
        if kd > 0 and grid:
            fwd_all = vel[:, :2] / (speed[:, None] + 1e-6)
            prev = [False] * 4
            lastd = -1e9
            for i in range(len(P)):
                if not near[i] or speed[i] < 12.0:
                    prev = [False] * 4
                    continue
                fx, fy = fwd_all[i]
                sx, sy = fy, -fx
                now = []
                for r, f in ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3)):
                    now.append(on_kerb(grid, P[i, 0] + sx * r + fx * f, P[i, 1] + sy * r + fy * f))
                hit = [a and not b for a, b in zip(now, prev)]
                prev = now
                # a flick needs a hard, fast kerb strike; most kerb rides don't
                if not any(hit) or i - lastd < 1.5 * fps or speed[i] < 25.0 or rng.random() > 0.15 * min(1.0, kd):
                    continue
                lastd = i
                wi = hit.index(True)
                r, f = ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3))[wi]
                fwd = Vector((fx, fy, 0.0))
                side = Vector((sx, sy, 0.0))
                o0 = Vector(tuple(P[i])) + side * r + fwd * f
                v_car = Vector(tuple(vel[i]))
                ground = float(P[i, 2])
                amount = kd * min(1.5, speed[i] / 40.0)
                cnt = int(14 + 26 * amount)
                sg, fv, sv = (1 if r > 0 else -1), np.array(v_car), np.array(side)
                o_ = np.array(o0) + sv * (rng.uniform(-0.25, 0.35, (cnt, 1)) * sg) + [0, 0, 0.03]
                o_[:, 2] = air.road(c, o_, i) + 0.03
                v_ = fv * rng.uniform(0.3, 0.6, (cnt, 1)) + sv * (rng.normal(0.0, 1.5, (cnt, 1)) * sg) \
                    + np.array([0, 0, 1.0]) * rng.uniform(0.8, 3.5, (cnt, 1))
                tracks = flick(c, i, o_, v_, fps * rng.uniform(0.3, 0.6, cnt), fv, 1.0 / 120.0, 0.015, tau=0.45, bounce=0.2, skip=0.6)
                _burst("debris", i + 1, tracks, fps, 0.018)
                FX_EVENTS.append(("debris", i + 1, c))
                n_db += 1
                if n_db > 250:
                    break
    # gravel / sand traps: a car with a tyre in the gravel throws up a dust
    # cloud that billows, grows and hangs (Portimao night reference)
    kdu = shake_setting("dust", 1.0)
    n_du = 0
    clouds = []
    ggrid = kerb_grid(track_objs, GRAVEL_WORDS) if kdu > 0 else {}
    if ggrid:
        for c, path in enumerate(car_paths):
            P = np.array([tuple(v) for v in path[:n]], dtype=np.float64)
            if len(P) < 6:
                continue
            present = P[:, 2] > -5000
            C = np.array([tuple(v) for v in cam_locs[:len(P)]])
            near = present & (np.linalg.norm(P - C, axis=1) < 150.0)
            if not near.any():
                continue
            vel = np.gradient(P, axis=0) * fps
            speed = np.linalg.norm(vel[:, :2], axis=1)
            group, g_start = [], None
            for i in range(len(P)):
                on = []
                if near[i] and speed[i] > 6.0:
                    fx, fy = vel[i, 0] / (speed[i] + 1e-6), vel[i, 1] / (speed[i] + 1e-6)
                    sx, sy = fy, -fx
                    for r, f in ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3)):
                        if on_kerb(ggrid, P[i, 0] + sx * r + fx * f, P[i, 1] + sy * r + fy * f):
                            on.append((r, f))
                if on:
                    if g_start is None:
                        g_start = i
                    fwd = Vector((vel[i, 0], vel[i, 1], 0.0)) / (speed[i] + 1e-6)
                    side = Vector((fwd.y, -fwd.x, 0.0))
                    v3 = vel[i]
                    for r, f in on:
                        cnt = 14 * int(1 + 2 * kdu * min(1.5, speed[i] / 25.0))
                        sg = 1 if r > 0 else -1
                        u_ = rng.random(cnt)
                        o_ = P[i] + np.array(side) * (r + 0.1 * sg + rng.normal(0, 0.12, (cnt, 1))) + np.array(fwd) * (f - 0.35 + rng.normal(0, 0.15, (cnt, 1))) \
                            + v3 * (u_[:, None] / fps)
                        o_[:, 2] = air.road(c, o_, i) + rng.uniform(0.03, 0.25, cnt)
                        v_ = v3 * rng.uniform(0.1, 0.55, (cnt, 1)) + np.array(side) * (sg * rng.normal(0.5, 1.4, (cnt, 1))) \
                            + np.array([0, 0, 1.0]) * rng.gamma(2.0, 0.9, (cnt, 1))
                        group.append((i + u_, o_, v_, rng.uniform(0.07, 0.14, cnt), (fps * rng.uniform(2.6, 5.5, cnt)).astype(int)))
                end = (not on) or i == len(P) - 1 or (g_start is not None and i - g_start > fps)
                if group and end:
                    FX_EVENTS.append(("dust", g_start + 1, c))
                    bits = car_air.carry(air, c, *(np.concatenate([g_[q] for g_ in group]) for q in range(5)), seed=n_du)
                    clouds.append((g_start, bits))
                    n_du += 1
                    if n_du > 40:
                        break
                    group, g_start = [], None
                if n_du > 60:
                    break
    # dust that hangs in the same place at the same time is one cloud: rays go through one grid instead of five
    boxes = []
    for a_, bits in clouds:
        al = np.concatenate([x_[1] for x_ in bits]) if bits else None
        if al is not None:
            boxes.append([a_, max(b_ + len(c_) for b_, c_, *_r in bits), al.min(0) - 5, al.max(0) + 5, bits])
    merged = True
    while merged:
        merged = False
        for i_ in range(len(boxes)):
            for j_ in range(i_ + 1, len(boxes)):
                A_, B_ = boxes[i_], boxes[j_]
                lo_, hi_ = np.minimum(A_[2], B_[2]), np.maximum(A_[3], B_[3])
                if A_[0] < B_[1] and B_[0] < A_[1] and (A_[2] < B_[3]).all() and (B_[2] < A_[3]).all() and (hi_ - lo_).max() < 260:
                    boxes[i_] = [min(A_[0], B_[0]), max(A_[1], B_[1]), lo_, hi_, A_[4] + B_[4]]
                    del boxes[j_]
                    merged = True
                    break
            if merged:
                break
    for i_, (a_, _e, _lo, _hi, bits) in enumerate(boxes):
        _smoke_cloud(a_ + 1, [], i_, bits=[(b_ - a_, *x_) for b_, *x_ in bits], air=air)
    print(f"gravel dust: {n_du} stretches in {len(boxes)} clouds (x{kdu:.2f}), {sum(len(v) for v in ggrid.values())} gravel cells", flush=True)
    # rubber bits: marbles are so light that a car running over them at speed
    # flicks them up and its wake throws them about before they settle
    kr = shake_setting("rubber", 1.0)
    n_rb = 0
    if kr > 0 and RUBBER_MAP[0] is not None:
        for c, path in enumerate(car_paths):
            P = np.array([tuple(v) for v in path[:n]], dtype=np.float64)
            if len(P) < 6:
                continue
            present = P[:, 2] > -5000
            C = np.array([tuple(v) for v in cam_locs[:len(P)]])
            near = present & (np.linalg.norm(P - C, axis=1) < 90.0)
            vel = np.gradient(P, axis=0) * fps
            speed = np.linalg.norm(vel[:, :2], axis=1)
            for i in range(0, len(P), 2):
                if not near[i] or speed[i] < 15.0:
                    continue
                fwd = Vector((vel[i, 0], vel[i, 1], 0.0)) / (speed[i] + 1e-6)
                side = Vector((fwd.y, -fwd.x, 0.0))
                tracks = []
                for r, f in ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3)):
                    w = Vector(tuple(P[i])) + side * r + fwd * f
                    mv = marbles_at(w.x, w.y)
                    if mv < 0.2 or rng.random() > 0.35 * mv * kr:
                        continue
                    cnt = int(rng.integers(2, 7))
                    o_ = np.array(w) + rng.normal(0, 0.08, (cnt, 3)) * [1, 1, 0]
                    o_[:, 2] = air.road(c, o_, i) + 0.03
                    v_ = vel[i] * rng.uniform(0.3, 0.75, (cnt, 1)) + np.array(side) * rng.normal(0.0, 1.8, (cnt, 1)) \
                        + np.array([0, 0, 1.0]) * rng.uniform(1.0, 4.0, (cnt, 1))
                    tracks += flick(c, i, o_, v_, fps * rng.uniform(0.6, 1.4, cnt), vel[i], 1.0 / 300.0, 0.012, tau=0.12, grav=0.55, bounce=0.15, skip=0.7)
                if tracks:
                    _burst("rubber", i + 1, tracks, fps, 0.014)
                    FX_EVENTS.append(("rubber", i + 1, c))
                    n_rb += 1
                if n_rb > 200:
                    break
    print(f"rubber bits: {n_rb} flicks (x{kr:.2f})", flush=True)
    # lockups: a front wheel that stops turning in the replay while the car
    # still moves: a puff of grey tyre smoke and a fresh black mark on the road
    kl = float(os.environ.get("LMU_LOCKUP", "1.0"))
    n_lk = 0
    marks = []          # (contact points, frame of each point)
    if kl > 0:
        for c, path in enumerate(car_paths):
            P = np.array([tuple(v) for v in path[:n]], dtype=np.float64)
            if len(P) < 10:
                continue
            present = P[:, 2] > -5000
            C = np.array([tuple(v) for v in cam_locs[:len(P)]])
            near = present & (np.linalg.norm(P - C, axis=1) < 120.0)
            if not near.any():
                continue
            car = CAR_ROOTS[c][1] if c < len(CAR_ROOTS) else {}
            vel = np.gradient(P, axis=0) * fps
            speed = np.linalg.norm(vel[:, :2], axis=1)
            wl = wheel_locks(car, fps, len(P))
            lock = near & (wl != 0)
            per_car = 0
            i = 0
            while i < len(P):
                if not lock[i]:
                    i += 1
                    continue
                a_ = i
                while i < len(P) and lock[i]:
                    i += 1
                b_ = min(len(P) - 1, i + int(0.1 * fps))
                if per_car >= 6:
                    continue
                per_car += 1
                inside = float(wl[a_])          # +1 left front, -1 right front
                group, pts = [], []
                for k in range(a_, b_ + 1):
                    fx, fy = vel[k, 0] / (speed[k] + 1e-6), vel[k, 1] / (speed[k] + 1e-6)
                    fwd = Vector((fx, fy, 0.0))
                    side = Vector((fy, -fx, 0.0))
                    wpt = Vector(tuple(P[k])) + fwd * 1.35 - side * (0.95 * inside)
                    wpt.z = road_z(wpt, float(P[k, 2]))
                    pts.append((wpt, k))
                    cnt = 5 * int(1 + 2 * kl)
                    u_ = rng.random(cnt)
                    o_ = np.array(wpt) + vel[k] * (u_[:, None] / fps) + rng.normal(0, 0.08, (cnt, 3)) + [0, 0, 0.12]
                    v_ = vel[k] * rng.uniform(0.05, 0.3, (cnt, 1)) - np.array(side) * (inside * rng.uniform(0, 2.0, (cnt, 1))) + [0, 0, 0.4]
                    group.append((k + u_, o_, v_, rng.uniform(0.06, 0.12, cnt), (fps * rng.uniform(0.8, 1.6, cnt)).astype(int)))
                bits = car_air.carry(air, c, *(np.concatenate([g_[q] for g_ in group]) for q in range(5)), seed=n_lk, flat=True, grow=0.35)
                _smoke_cloud(a_ + 1, [], 500 + n_lk, None, _tyre_smoke_material(), bits=[(b_k - a_, *x_) for b_k, *x_ in bits], air=air)
                marks.append(pts)
                FX_EVENTS.append(("lockup", a_ + 1, c))
                n_lk += 1
                if n_lk > 30:
                    break
    # slides and spins: the car's nose points away from where it's going, so the
    # tyres scrub sideways: grey smoke from each sliding tyre (thicker the faster
    # it slides sideways) and black marks along each tyre's path
    def _wheelspin(root, car, along, near, fps):
        """how much faster than the road each driven tyre goes (m/s; frames x 4: right front, left front, right rear, left rear), 0 where it
        doesn't spin, and where the wheels are on the car [(to its right, forwards)]"""
        n_, out = len(along), np.zeros((len(along), 4))
        W = np.array([list(w) if w else [0.0] * 4 for w in (car.get("wheel_speed") or [])[:n_]], float).reshape(-1, 4)
        hubs = {}
        try:
            for o in root.children_recursive:
                m = re.match(r"(LF|RF|LR|RR)TIRE", o.name)
                if m and m.group(1) not in hubs:
                    x = (root.matrix_world.inverted() @ o.matrix_world).translation
                    hubs[m.group(1)] = (-x.x, -x.y)
        except Exception:  # noqa: BLE001
            hubs = {}
        hubs = [hubs[k] for k in ("RF", "LF", "RR", "LR")] if len(hubs) == 4 and all(.5 < abs(v[0]) < 1.2 and 1.0 < abs(v[1]) < 2.2 for v in hubs.values()) else None
        if len(W) < 10 or os.environ.get("LMU_WHEELSPIN", "1") == "0":
            return out, hubs
        v = np.abs(along[:len(W)])
        go = (v > 15) & (W.min(1) > 10)
        R = np.median(v[go, None] / W[go], 0) if go.sum() > 20 else np.full(4, .35)
        R = np.clip(R, .30, .38)
        for a, b in ((0, 1), (1, 0), (2, 3), (3, 2)):            # ours: right front, left front ..; the replay's: left front, right front ..
            s = W[:, b] * R[b] - v
            s = np.where(near[:len(W)] & (s > 3.0) & (s < 40) & (v < 45), s, 0)
            w = max(2, int(.1 * fps))
            s = np.where(np.convolve(s > 0, np.ones(w), "same") >= w - .5, s, 0)
            out[:len(W), a] = s
        if (out > 0).any():
            print(f"wheelspin: car {car.get('id')}, {(out > 0).any(1).sum()} frames, up to {out.max():.0f} m/s faster than the road", flush=True)
        return out, hubs

    def _slide_fx(roots, n_, fps, cams_, shift=0):
        """Slide / spin tyre smoke and skid marks for the cars in roots
        (their "frames" at fps). shift: frames of lead-up before the shot
        (photo history), so a cloud started k frames into it starts at
        k - shift in the scene. Returns the number of smoke clouds."""
        n_sl = 0
        air_ = air if roots is CAR_ROOTS else car_air.CarAir([c_ for _r, c_ in roots], fps, n_)
        for c, (_root, car) in enumerate(roots):
            # position and heading both from this car's own replay frames (so they always match)
            fr = car.get("frames") or []
            P = np.array([tuple(cv(fr[k][0:3])) if k < len(fr) and fr[k] else (0.0, 0.0, -1e4)
                          for k in range(n_)], dtype=np.float64)
            if len(P) < 10:
                continue
            present = P[:, 2] > -5000
            C = np.array([tuple(v) for v in cams_[:len(P)]])
            # a spin's smoke cloud is big: it shows from a trackside camera far down the track
            near = present & (np.linalg.norm(P - C, axis=1) < float(os.environ.get("LMU_SLIDE_RANGE", "600")))
            if not near.any():
                continue
            nose = np.zeros((len(P), 3))
            for k in range(min(len(P), len(fr))):
                if fr[k]:
                    nose[k] = tuple(cq(fr[k][3:7]) @ Vector((0.0, -1.0, 0.0)))
            vel = np.gradient(P, axis=0) * fps
            speed = np.linalg.norm(vel[:, :2], axis=1)
            vh = vel[:, :2] / (speed[:, None] + 1e-9)
            nh = nose[:, :2] / (np.linalg.norm(nose[:, :2], axis=1)[:, None] + 1e-9)
            cosang = np.clip(np.sum(vh * nh, 1), -1.0, 1.0)
            lat = speed * np.sqrt(np.maximum(0.0, 1.0 - cosang ** 2))   # sideways sliding speed
            slide = near & (speed > 5.0) & (lat > 3.0)
            # wheels that turn faster than the car goes: it lights them up leaving its box, or out of a slow corner
            spin, hubs = _wheelspin(_root, car, np.sum(vel[:, :2] * nh, 1), near, fps)
            # a slide needs a few frames (one odd frame of replay noise isn't one)
            w = max(2, min(int(0.1 * fps), len(P)))
            slide &= np.convolve(slide.astype(float), np.ones(w), mode="same") >= w - 0.5
            if os.environ.get("LMU_SLIDE_DEBUG"):
                print(f"slide debug car {car.get('id')} cam {tuple(round(x) for x in C[0])} car {tuple(round(x) for x in P[0])}: near {int(near.sum())} frames, max speed {speed[near].max():.1f}, "
                      f"max sideways {lat[near].max():.1f} m/s, slide frames {int(slide.sum())}, frames list {len(fr)}", flush=True)
            slip_ = slide.copy()
            slide |= (spin > 0).any(1)
            if not slide.any():
                continue
            wheels = hubs or ((0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3))
            tracks = {wi: [] for wi in range(4)}
            # one light breeze for all of this car's smoke (it drifts together)
            _ba = float(rng.uniform(0, 6.283))
            breeze = Vector((math.cos(_ba), math.sin(_ba), 0.0)) * float(os.environ.get("LMU_SMOKE_BREEZE", "0.6"))
            group, g_start = [], None
            for k in range(len(P)):
                if slide[k]:
                    if g_start is None:
                        g_start = k
                    nf = Vector((nh[k, 0], nh[k, 1], 0.0))
                    ns = Vector((nh[k, 1], -nh[k, 0], 0.0))
                    v_k = Vector(tuple(vel[k]))
                    vf = Vector((vh[k, 0], vh[k, 1], 0.0))
                    vs = Vector((vh[k, 1], -vh[k, 0], 0.0))
                    ang = math.degrees(math.acos(float(cosang[k])))
                    for wi, (r, f) in enumerate(wheels):
                        # the rears break away first; the fronts slide too once it's a real spin
                        lit = spin[k, wi]
                        if not lit and (not slip_[k] or f > 0 and ang < 30.0):
                            if tracks[wi] and len(tracks[wi][-1]) > 1:
                                tracks[wi].append([])
                            continue
                        wpt = Vector(tuple(P[k])) + nf * f + ns * r
                        wpt.z = road_z(wpt, float(P[k, 2]))
                        if not tracks[wi]:
                            tracks[wi].append([])
                        tracks[wi][-1].append((wpt, k - shift))
                        if lit:                              # smoke off a spinning tyre: thrown out behind it, curling up round the arch
                            amt = float(np.clip((lit - 2.0) / 14.0, .12, 1.0))
                            cnt = 7 * (1 + int(3 * amt * kl))
                            u_ = rng.random(cnt)
                            o_ = np.array(wpt) - np.array(nf) * rng.uniform(.05, .35, (cnt, 1)) + vel[k] * (u_[:, None] / fps) + rng.normal(0, .08, (cnt, 3)) + [0, 0, .08]
                            v_ = vel[k] * .30 - np.array(nf) * (lit * rng.uniform(.02, .13, (cnt, 1))) + np.array(ns) * rng.normal(0, .6, (cnt, 1)) + np.c_[np.zeros((cnt, 2)), rng.uniform(.25, .9, cnt)]
                            group.append((k + u_, o_, v_, rng.uniform(.10, .18, cnt) * (.60 + .60 * amt), (fps * rng.uniform(2.5, 4.5, cnt)).astype(int)))
                        elif (k + wi) % 2 == 0:
                            amt = min(1.0, (lat[k] - 3.0) / 12.0)
                            cnt = 5 * (1 + int(2 * amt * kl))
                            u_ = rng.random(cnt)
                            o_ = np.array(wpt) + vel[k] * (u_[:, None] * 2 / fps) + rng.normal(0, 0.1, (cnt, 3)) + [0, 0, 0.12]
                            v_ = vel[k] * rng.uniform(0.05, 0.18, (cnt, 1)) + np.array(ns) * rng.normal(0, 0.9, (cnt, 1)) + [0, 0, 0.2]
                            group.append((k + 2 * u_, o_, v_, rng.uniform(0.08, 0.14, cnt) * (0.6 + 0.4 * amt),
                                          (fps * rng.uniform(3.5, 5.5, cnt)).astype(int)))
                else:
                    for wi in range(4):
                        if tracks[wi] and tracks[wi][-1]:
                            tracks[wi].append([])
                end = (not slide[k]) or k == len(P) - 1 or (g_start is not None and k - g_start >= fps)
                if group and end:
                    bits = car_air.carry(air_, c, *(np.concatenate([g_[q] for g_ in group]) for q in range(5)), seed=n_sl,
                                         breeze=tuple(breeze), flat=True, grow=0.45)
                    _smoke_cloud(g_start + 1 - shift, [], 700 + n_sl, None, _tyre_smoke_material(), dilute=1.8,
                                 bits=[(b_k - g_start, *x_) for b_k, *x_ in bits], air=None if shift else air_)
                    FX_EVENTS.append(("slide", g_start + 1 - shift, c))
                    n_sl += 1
                    group, g_start = [], None
                elif not slide[k]:
                    g_start = None
            for wi in range(4):
                marks.extend([t for t in tracks[wi] if len(t) > 2])
            if n_sl > 40:
                break
        return n_sl

    n_sl = 0
    if kl > 0:
        _hist = [(r_, c_) for r_, c_ in CAR_ROOTS if c_.get("history")]
        if shot.get("still_frame") and _hist:
            # a photo: the smoke and marks come from each car's lead-up, so
            # the trail it laid before the moment is there in the picture
            nh = max(len(c_["history"]) for _, c_ in _hist)
            sh = nh - int(shot["still_frame"])
            hroots = [(r_, {"id": c_.get("id"), "frames": c_["history"], "model": c_.get("model"), "model_transform": c_.get("model_transform")}) for r_, c_ in _hist]
            n_sl = _slide_fx(hroots, nh, 30, [cam_locs[0]] * nh, shift=sh)
            print(f"photo: smoke from {nh / 30:.0f} s of lead-up", flush=True)
        else:
            n_sl = _slide_fx(CAR_ROOTS, n, fps, cam_locs)
    if marks:
        _skid_marks(marks, n)
    print(f"lockups: {n_lk}, slide smoke clouds: {n_sl} (x{kl:.2f})", flush=True)
    try:
        json.dump(FX_EVENTS, open(os.path.join(shot.get("out_dir", "."), "fx_events.json"), "w"))
    except Exception:  # noqa: BLE001
        pass
    print(f"car fx: {n_sp} spark bursts, {n_db} kerb debris flicks (x{ks:.2f} / x{kd:.2f}), "
          f"{sum(len(v) for v in grid.values())} kerb cells", flush=True)


def phone_camera(shot, cl, cr):
    """iPhone look: a phone held up by a person, with the phone's optical +
    electronic stabilisation. What's left of the hand on video: a slow body /
    arm sway and roll (0.1-0.5 Hz, ~half a degree), a gentle float of the
    stabiliser's crop window (~1 Hz), almost none of the hand tremor (the
    stabiliser removes it), a centimetre or so of drift in position, and pans
    eased in with a slight lag (the stabiliser smooths the motion).
    LMU_PHONE_SHAKE scales it (1 = default, 0 = off)."""
    # the studio's "Phone shake" slider (LMU_PHONE_SHAKE overrides)
    k = float(os.environ.get("LMU_PHONE_SHAKE") or shot.get("phone_shake", 1.0))
    n = len(cl)
    # keyframed sway (each key's shake, blended key to key) scales it per frame
    pf = shot.get("phone_shake_frames")
    if pf and not os.environ.get("LMU_PHONE_SHAKE"):
        kf = np.array([float(x) for x in pf][:n] + [float(pf[-1])] * max(0, n - len(pf)))
    else:
        kf = np.full(n, k)
    if kf.max() <= 0 or n < 2:
        return cl, cr
    fps = float(shot["fps"])
    dt = 1.0 / fps
    t = np.arange(n) * dt + float(shot.get("start_time", 0.0))   # photos: same sway as the video at that moment
    rng = np.random.default_rng(int(os.environ.get("LMU_PHONE_SEED", "26")))

    def band(f_lo, f_hi):
        # a few sines with random frequencies / phases in the band, unit rms (works for 7 photo sub-frames too)
        f = rng.uniform(f_lo, f_hi, 4)
        ph = rng.uniform(0, 2 * math.pi, 4)
        a = rng.uniform(0.6, 1.0, 4)
        x = sum(a[j] * np.sin(2 * math.pi * f[j] * t + ph[j]) for j in range(4))
        return x / math.sqrt(0.5 * float(np.sum(a ** 2)))

    d = math.radians
    # amplitudes measured from a real iPhone 17 Pro clip held at the track (Dec 14):
    # ~0.9 deg slow sway, ~0.3 deg arm float, ~0.02 deg tremor, nothing above
    # ~6 Hz (stabilised away), roll only ~0.1 deg
    yaw = kf * (d(0.9) * band(0.1, 0.5) + d(0.3) * band(0.5, 2.0) + d(0.025) * band(2.0, 6.0))
    pitch = kf * (d(0.9) * band(0.1, 0.5) + d(0.3) * band(0.5, 2.0) + d(0.02) * band(2.0, 6.0))
    roll = kf * (d(0.1) * band(0.1, 0.5) + d(0.08) * band(0.5, 2.0))
    tx, ty, tz = (kf * 0.012 * band(0.15, 0.6) for _ in range(3))
    # stabiliser smoothing of pans: the view eases after the path (~0.12 s), snapping on cuts
    a = 1.0 - math.exp(-dt / 0.12)
    qf = cr[0].copy()
    ocl, ocr = [], []
    for i in range(n):
        qt = cr[i]
        if qf.rotation_difference(qt).angle > math.radians(25.0):
            qf = qt.copy()
        else:
            qf = qf.slerp(qt, a)
        q = qf @ mathutils.Euler((pitch[i], yaw[i], roll[i]), "XYZ").to_quaternion()
        ocr.append(q)
        ocl.append(cl[i] + qf.to_matrix() @ Vector((tx[i], ty[i], tz[i])))
    print(f"phone camera: hand-held with stabilisation (x{kf.min():.2f}-{kf.max():.2f})", flush=True)
    return ocl, ocr


def handheld_camera(shot, cl, cr, car_paths):
    """Trackside / TV / fan cameras like real GT World Challenge footage
    (measured from reference clips): never locked off. A slow wander
    (~0.7-2 Hz, ~0.4 % of the frame width), bigger sway while panning after
    a car (2-3 Hz, a few %), and the operator's pan lagging the car and
    overshooting a little when it slows. Only for frames where the camera
    stands (not riding a car, barely moving). shake.json 'handheld',
    'pan_lag' (LMU_HANDHELD / LMU_PAN_LAG)."""
    k = shake_setting("handheld", 1.0)
    lag = shake_setting("pan_lag", 1.0)
    if (k <= 0 and lag < 0.05) or len(cl) < 4:
        return cr
    fps = float(shot["fps"])
    dt = 1.0 / fps
    n = len(cl)
    aspect = float(shot.get("width", 16)) / max(1.0, float(shot.get("height", 9)))
    standing = []
    for i in range(n):
        rides = any(i < len(p) and (p[i] - cl[i]).length < 3.0 for p in car_paths)
        j = min(n - 1, i + 1)
        speed = (cl[j] - cl[max(0, j - 1)]).length * fps
        standing.append(not rides and speed < 4.0)
    if not any(standing):
        return cr
    out = list(cr)
    # pan lag: a spring-damper follows the camera path's rotation
    if lag >= 0.05:
        # operator response ~5 Hz (stiffer = less lag); explicit steps stay
        # stable below wn*dt ~ 0.8
        wn = min(2 * math.pi * 5.0 / lag, 0.8 * fps)
        zeta = 0.7                                     # ~5 % overshoot
        qf = cr[0].copy()
        w = Vector((0.0, 0.0, 0.0))
        for i in range(n):
            qt = cr[i]
            err = (qf.inverted() @ qt)
            if err.w < 0:
                err = -err
            ang = 2.0 * math.acos(max(-1.0, min(1.0, err.w)))
            if not standing[i] or ang > math.radians(25.0):
                qf, w = qt.copy(), Vector((0.0, 0.0, 0.0))     # cut / not handheld: snap
                out[i] = qt
                continue
            axis = Vector((err.x, err.y, err.z))
            e = axis.normalized() * ang if axis.length > 1e-9 else Vector((0.0, 0.0, 0.0))
            w += (e * wn * wn - w * 2 * zeta * wn) * dt
            step = w * dt
            if step.length > 1e-12:
                qf = qf @ Quaternion(step.normalized(), step.length)
            out[i] = qf.copy()
    if k > 0:
        rng = np.random.default_rng(77)
        t = np.arange(n) * dt

        def band(f_lo, f_hi, seed_off):
            # smoothed random walk in a frequency band, unit rms
            m = max(8, int(t[-1] * f_hi * 4) + 8)
            g = rng.standard_normal(m)
            x = np.interp(t, np.linspace(0, t[-1] if n > 1 else 1, m), g)
            wlo = max(1, min(int(fps / f_lo / 2), len(x)))
            x = x - np.convolve(x, np.ones(wlo) / wlo, mode="same")
            return x / (x.std() + 1e-9)

        wander = np.stack([band(0.6, 2.0, 0), band(0.6, 2.0, 1), band(0.4, 1.2, 2)], axis=1)
        sway = np.stack([band(1.8, 3.2, 3), band(1.8, 3.2, 4)], axis=1)
        # pan rate (deg/s) of the camera path: tracking a car sways more
        rate = np.zeros(n)
        for i in range(1, n):
            rate[i] = math.degrees(cr[i - 1].rotation_difference(cr[i]).angle) * fps
        _w9 = max(1, min(9, len(rate)))
        rate = np.convolve(rate, np.ones(_w9) / _w9, mode="same")
        for i in range(n):
            if not standing[i]:
                continue
            fov_v = math.radians(shot["camera"][i][7])
            fov_h = 2 * math.atan(math.tan(fov_v / 2) * aspect)
            tracking = min(1.0, rate[i] / 25.0)
            a_w = 0.004 * fov_h * k
            a_s = 0.012 * fov_h * k * tracking
            yaw = a_w * wander[i, 0] + a_s * sway[i, 0]
            pitch = a_w * 0.7 * wander[i, 1] + a_s * 0.6 * sway[i, 1]
            roll = 0.0025 * k * wander[i, 2]
            out[i] = out[i] @ Quaternion((0.0, 1.0, 0.0), yaw) @ Quaternion((1.0, 0.0, 0.0), pitch) \
                @ Quaternion((0.0, 0.0, 1.0), roll)
    print(f"handheld camera: x{k:.2f}, pan lag x{lag:.2f}, {sum(standing)}/{n} frames", flush=True)
    return continuous_quats(out)


def motion_strength():
    """Car-motion jolt strength: LMU_MOTION_SHAKE, else shake.json 'motion'
    (the studio's Shake window), else 1."""
    if os.environ.get("LMU_MOTION_SHAKE"):
        return float(os.environ["LMU_MOTION_SHAKE"])
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "shake.json")
        return float(json.load(open(p)).get("motion", 1.0))
    except Exception:  # noqa: BLE001
        return 1.0


def car_motion_jolts(shot, cl, cr, car_paths):
    """A camera riding in a car (onboard, bumper, helmet) is kicked by what
    the car's body actually does: sudden vertical hits (kerb strikes, bumps,
    landings) and side jolts, ringing like a camera on a stiff mount
    (~10 Hz, decaying in ~0.1 s). Smooth suspension motion is already in
    the camera path; only the sudden part (high-passed acceleration) kicks."""
    k = motion_strength()
    if k <= 0 or not car_paths:
        return cl, cr
    try:
        rot_only = bool(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                    "models", "lmu", "shake.json"))).get("rot_only", False))
    except Exception:  # noqa: BLE001
        rot_only = False
    rot_only = os.environ.get("LMU_SHAKE_ROT_ONLY", "1" if rot_only else "0") == "1"
    fps = float(shot["fps"])
    n = len(cl)
    # which car the camera rides in, per frame
    host = [-1] * n
    for i in range(n):
        for c, pth in enumerate(car_paths):
            if i < len(pth) and (pth[i] - cl[i]).length < 3.0:
                host[i] = c
                break
    if all(h < 0 for h in host):
        return cl, cr
    dt = 1.0 / fps
    f0 = min(10.0, fps * 0.3)           # mount ring, under Nyquist
    m = max(3, int(0.25 * fps))
    tt = np.arange(m) / fps
    ring = np.exp(-tt / 0.09) * np.sin(2 * np.pi * f0 * tt + 0.5)
    out_l, out_r = list(cl), list(cr)
    hits = 0
    for c in set(h for h in host if h >= 0):
        P = np.array([tuple(v) for v in car_paths[c][:n]], dtype=np.float64)
        if len(P) < 5:
            continue
        acc = np.zeros_like(P)
        acc[1:-1] = (P[2:] - 2 * P[1:-1] + P[:-2]) / dt ** 2
        acc[np.linalg.norm(acc, axis=1) > 400] = 0.0     # teleports / cuts
        w = max(3, int(0.3 * fps))
        smooth = np.stack([np.convolve(acc[:, j], np.ones(w) / w, mode="same") for j in range(3)], axis=1)
        hp = acc - smooth                                 # the sudden part (m/s^2)
        vel = np.gradient(P, axis=0) * fps
        fwd = vel[:, :2] / (np.linalg.norm(vel[:, :2], axis=1)[:, None] + 1e-6)
        right = np.stack([fwd[:, 1], -fwd[:, 0]], axis=1)
        vert = hp[:, 2]
        side = np.einsum("ij,ij->i", hp[:, :2], right)
        # the player's car: LMU's own vertical G is far sharper than the
        # replay's smoothed heights (kerb strikes up to ~3 g)
        car = CAR_ROOTS[c][1] if c < len(CAR_ROOTS) else {}
        times = float(shot.get("start_time", 0.0)) + np.arange(len(P)) / fps
        gv = telemetry_vert_g(shot, car, times)
        if gv is not None and np.isfinite(gv).sum() > 10:
            gv = np.nan_to_num(gv - np.nanmedian(gv))
            vert = (gv - np.convolve(gv, np.ones(w) / w, mode="same")) * 9.81 * 1.6
            print(f"car motion jolts: car {car.get('id')} from telemetry vertical G", flush=True)
        # small stuff is replay noise; hits stand out
        def gate(x, thr):
            return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)
        # Other cars' places are stored ~1 cm coarse, which reads as constant
        # 3 m/s^2 hits: only what stands well out of a car's own noise counts
        moving = np.linalg.norm(vel, axis=1) > 5.0
        noise = (lambda x: 4.5 * float(np.median(np.abs(x[moving]))) if moving.sum() > 20 else 0.0)
        ev = np.convolve(gate(vert, max(1.5, noise(vert))), ring, mode="full")[:len(P)] * dt
        es = np.convolve(gate(side, max(8.0, noise(side))), ring, mode="full")[:len(P)] * dt
        hits += int((np.abs(vert) > 6).sum())
        for i in range(len(P)):
            if host[i] != c:
                continue
            # tuned on LMU telemetry: a hard kerb strike (~2 g sudden) gives
            # ~1.2 deg / 2.5 cm, an ordinary kerb (~0.6 g) a third of that
            dz = 0.0 if rot_only else float(np.clip(ev[i] * 0.027 * k, -0.05, 0.05))
            pitch = float(np.clip(ev[i] * 0.023 * k, -0.06, 0.06))
            roll = float(np.clip(es[i] * 0.012 * k, -0.04, 0.04))
            out_l[i] = cl[i] + Vector((0.0, 0.0, dz))
            out_r[i] = cr[i] @ Quaternion((1.0, 0.0, 0.0), pitch) @ Quaternion((0.0, 0.0, 1.0), roll)
    print(f"car motion jolts: x{k:.2f}, {hits} hard hit frames", flush=True)
    return out_l, out_r


WEAR_CARS = []


def near_side(f, cam):
    """How far to focus on a car (its frame f from the shot): the bodywork nearest the lens, not the middle of the car, so the
    nose, lights and badge are what's sharp when it comes towards you."""
    c = cv(f[:3]) + Vector((0, 0, 0.45))
    v = c - cam
    d = v.length
    if d < 4.0 or len(f) < 7:
        return d
    u, q = v / d, cq(f[3:7])
    reach = 2.25 * abs(u.dot(q @ Vector((0, 1, 0)))) + 0.95 * abs(u.dot(q @ Vector((1, 0, 0))))
    return max(1.0, d - 0.82 * reach)


def lived_in(shot, car_paths, track_objs, cl):
    """Used cars and tyres, a road with a history, people in the stands, wind and litter (car_wear.py, road_wear.py, crowd3d.py, trackside.py)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import car_health, car_wear, crowd3d, loose_parts, road_wear, trackside, tyre_look
    lens = lambda P: _lens_distance(shot, P)
    wet = max(float(shot.get("rain") or 0), float(shot.get("wetness") or 0))
    done = 0
    kids = child_map()
    shod = 0
    for root, _objs, car in WEAR_CARS:
        objs = descendants(root, kids)                      # (as it is now: parts were joined and dropped since)
        shod += tyre_look.dress(objs, car, wet) > 0
        near = car_min_cam_dist(car, shot)
        if near is not None and near > 400:
            continue
        seed = float(car.get("id") or 0)
        a = car_wear.amount_of(car, seed, float(shot.get("start_time") or 0)) * (1 - .6 * wet)
        done += car_wear.dirty_car(root, objs, a, seed * .137) > 0
        age = car_health.tyre_age(shot, car)
        car_wear.worn_tyres(objs, (.22 + .70 * min(1.0, age / 2700)) * float(os.environ.get("LMU_WEAR", "1")), seed * .211)
        car_wear.cloth_folds(objs)
        if near is None or near < 70:
            try:
                got = loose_parts.loosen(root, objs, car, shot["fps"], animate, shot.get("still_frame") is not None)
                print(f"loose parts of car {car.get('id')}: {got[0]} aerials, {got[1]} wipers", flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"loose parts failed: {e}", flush=True)
    print(f"wear: {done} cars dirty from the race, {shod} on the game's own tyres", flush=True)
    road_wear.roads(track_objs, shot)
    dg = bpy.context.evaluated_depsgraph_get()

    def ground(P):
        """The road under each place, straight down from just above it (not the bridge over it)."""
        z = np.full(len(P), np.nan)
        for i, p in enumerate(P):
            top = p[2] + 1.2
            for _ in range(6):                                  # (through leaves, banners and what else hangs over it)
                ok, loc, nr, _i, ob_, _m = bpy.context.scene.ray_cast(dg, Vector((p[0], p[1], top)), Vector((0, 0, -1)), distance=max(.01, top - p[2] + 1.8))
                if not ok:
                    break
                if abs(nr.z) > .6 and not ob_.name.startswith(("lmu_", "car_", "fx_")):
                    z[i] = loc.z
                    break
                top = loc.z - .02
        return z

    def crosses(P):
        """whether somebody walking along these places would be on the road, or go through a wall or a fence"""
        for i, p in enumerate(P):
            ok, loc, _nr, k, ob_, _m = bpy.context.scene.ray_cast(dg, Vector((p[0], p[1], p[2] + .4)), Vector((0, 0, -1)), distance=1.2)
            if not ok:
                return True
            me = ob_.evaluated_get(dg).data
            m = me.materials[me.polygons[k].material_index] if len(me.materials) and k < len(me.polygons) else None
            nm = (m.name if m else ob_.name).lower()
            if any(w in nm for w in ("asph", "apsh", "road", "tarmac", "curb", "kerb", "runoff", "track_rd")):
                return True
            if i:
                a, b = Vector(tuple(P[i - 1])), Vector(tuple(p))
                for h in (.35, .9):
                    q = b - a
                    if q.length > .05 and bpy.context.scene.ray_cast(dg, a + Vector((0, 0, h)), q.normalized(), distance=q.length)[0]:
                        return True
        return False
    ground.crosses = crosses
    # who the crowd looks at: at each moment the car nearest to what the camera sees
    n = max((len(p) for p in car_paths), default=0)
    at = []
    if n:
        C = np.array([[tuple(p[min(i, len(p) - 1)]) for p in car_paths] for i in range(n)], float)
        cam = np.array([tuple(v) for v in cl], float)
        cam = cam[np.minimum(np.arange(n), len(cam) - 1)]
        look = np.array([tuple(cam_q(c[3:7]) @ Vector((0, 0, -1))) for c in shot["camera"]])[np.minimum(np.arange(n), len(shot["camera"]) - 1)]
        d = C - cam[:, None]
        far = np.linalg.norm(d, axis=2)
        off = 1 - (d * look[:, None]).sum(2) / np.maximum(far, .1)
        score = far * (1 + 12 * off)
        best, now = [], int(score[0].argmin())
        for i in range(n):                                  # they don't switch for every small difference
            k = int(score[i].argmin())
            if score[i, k] < .7 * score[i, now]:
                now = k
            best.append(now)
        at = C[np.arange(n), best]
        k = min(n, int(shot["fps"] * .5) | 1)
        if k > 2 and shot.get("still_frame") is None:
            pad = np.pad(at, ((k // 2, k // 2), (0, 0)), mode="edge")
            at = np.stack([np.convolve(pad[:, j], np.ones(k) / k, "valid") for j in range(3)], 1)
        at = [tuple(v) for v in at]
        ob = crowd3d.add_crowd(shot, track_objs, lens, at, np.concatenate([np.array([tuple(v) for v in p[::10]], float).reshape(-1, 3) for p in car_paths if len(p)]), ground)
        if ob is not None:
            track_objs.append(ob)
        MARSHALS[0] = (at, lens)
    cen = np.concatenate([np.array([tuple(v) for v in p[::max(1, len(p) // 600)]], float).reshape(-1, 3) for p in car_paths if len(p)])
    trackside.rubber(RUBBER_MAP[0], lens, ground, cen)
    if shot.get("still_frame") is None:
        trackside.sway()


def crashes(shot, track_objs, cl, cam_ob=None):
    """Hard hits in this shot: crushed bodywork, flying pieces, a flat tyre, a bent barrier (crash.py)."""
    import crash
    if not _ROAD_PARTS:
        set_road_parts(track_objs)
    kids = child_map()
    cars = [(r, descendants(r, kids), c) for r, c in CAR_ROOTS]
    cam = np.array([tuple(v) for v in cl], float)
    import car_health
    health = car_health.get(shot)
    for _r, _o, c in cars:
        c["health"] = health.get(int(c.get("id", -1)))
    try:                                                     # what earlier knocks did to them stays until their team mends it
        import bodywork
        close = [q for q in cars if (car_min_cam_dist(q[2], shot) or 0) < 90]
        bodywork.old_dents(close)
    except Exception as e:  # noqa: BLE001
        print(f"old damage: {type(e).__name__} {e}", flush=True)
    if shot.get("still_frame") is not None:
        n_ = shot["frame_count"]
        for ci, (r_, o_, c) in enumerate(cars):
            P_, Q_ = crash.path_of(r_, n_)
            if c.get("health"):                              # only what's gone by then
                c["health"] = dict(c["health"], off=[(0, [b_ for f_, b_ in c["health"]["off"] if f_ <= int(shot["still_frame"])][-1])])
            w = crash.come_off(dict(ride={}), r_, o_, c, ci, P_, Q_, n_, float(shot["fps"]), np.random.default_rng(5), animate)
            if w:
                print(f"damage: car {c.get('id')} {w}", flush=True)
        return
    import loose_parts
    k = 0
    for r, objs, c in cars:                                  # tyres that give, on the cars seen from close by
        near = car_min_cam_dist(c, shot)
        if near is None or near < 22:
            sp_, side_, fwd_ = loose_parts.motion(c, float(shot["fps"]))
            if len(sp_) >= shot["frame_count"]:
                n_ = shot["frame_count"]
                k += crash.tyres_work(r, objs, n_, float(shot["fps"]), animate, sp_[:n_], side_[:n_], fwd_[:n_])
    print(f"tyres that give: {k}", flush=True)
    got = crash.run(cars, shot["frame_count"], float(shot["fps"]), track_objs, lambda x, y, z: road_z(Vector((x, y, z)), z, True), animate, cam)
    print(got or "crash: nobody hit anything", flush=True)
    if crash.HITS and shot.get("out_dir") and os.path.isdir(shot["out_dir"]):       # for the sound (crash_audio.py)
        rail = re.compile(r"rail|armco|guard|barrier", re.I)
        with open(os.path.join(shot["out_dir"], "crash_events.json"), "w") as f_:
            json.dump(dict(hits=[dict(car=h["car"], frame=h["f"], speed=round(h["v"], 2), what="tyres" if h["tyres"] else "car" if h["what"] is None
                                      else "rail" if h["soft"] or rail.search(h["what"].name) else "wall") for h in crash.HITS]), f_)
    if cam_ob is not None:                                   # a camera on the car goes into the barrier with it
        n_ = shot["frame_count"]
        for ci, (r_, _o, c) in enumerate(cars):
            d = crash.MOVED.get(c.get("id"))
            if d is None or not np.abs(d).max() > .01:
                continue
            P_, _q = crash.path_of(r_, n_)
            on = np.linalg.norm(P_ - cam[np.minimum(np.arange(n_), len(cam) - 1)], axis=1) < 3.0
            if on.any():
                animate(cam_ob, "delta_location", (d * on[:, None]).T.tolist(), np.arange(1, n_ + 1, dtype=np.float32))
    if crash.HITS and float(os.environ.get("LMU_CRASH_DUST", "1")) > 0:
        import car_air
        _SMOKE_OUT[0] = shot.get("out_dir")
        n_, fps_ = shot["frame_count"], float(shot["fps"])
        air = car_air.CarAir([c for _r, c in CAR_ROOTS], fps_, n_)
        for j, h in enumerate(crash.HITS):
            for kind, bits in enumerate(crash.dust(h, n_, fps_, j)):
                if bits:
                    f0 = min(b[0] for b in bits)
                    _smoke_cloud(f0 + 1, [], 900 + 2 * j + kind, None, _tyre_smoke_material() if kind == 0 else _smoke_material(),
                                 bits=[(b - f0, *x) for b, *x in bits], air=air)
        print(f"crash: dust of {len(crash.HITS)} hits", flush=True)


def pit_stops(shot, track_objs, cl):
    """The pit lane: garages with their teams in them, and crews that come out for a car, at the times the replay gives (pitcrew.py,
    garage.py; what their screens show: pit_tv.py)."""
    import car_health
    boxes = car_health.pits(shot)
    if not boxes and not any((c.get("health") or {}).get("stops") for _r, c in CAR_ROOTS):
        return
    cam = np.array([tuple(v) for v in cl], float)
    at = np.array([[v["box"][0], -v["box"][2], v["box"][1]] for v in boxes.values()]).reshape(-1, 3)
    if len(at) and np.linalg.norm(cam[::max(1, len(cam) // 80), None] - at[None], axis=2).min() > 160:
        return
    import crash, garage, pitcrew
    kids = child_map()
    cars = [(r, descendants(r, kids), c) for r, c in CAR_ROOTS]
    if not _ROAD_PARTS:
        set_road_parts(track_objs)
    n_ = shot["frame_count"]
    pics = {}
    if os.environ.get("LMU_GARAGE_TV", "1") != "0" and len(at) and np.linalg.norm(cam[::max(1, len(cam) // 80), None] - at[None], axis=2).min() < 45:
        try:
            # (the system's Python draws them: Blender's own has no PIL)
            r_ = subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pit_tv.py"), os.path.join(shot["out_dir"], "shot.json")],
                                capture_output=True, text=True, timeout=1800)
            if r_.returncode:
                raise RuntimeError((r_.stderr.strip().splitlines() or ["?"])[-1])
            pics = {k: tuple(v) for k, v in json.loads(r_.stdout.strip().splitlines()[-1]).items()}
        except Exception as e:  # noqa: BLE001
            print(f"garage screens: {type(e).__name__} {e}", flush=True)
    pitcrew.run(cars, shot, [crash.path_of(r, n_) for r, _o, _c in cars], lambda x, y, z: road_z(Vector((x, y, z)), z, True), animate, cam,
                pitcrew.lanes(shot), pitcrew.towers(track_objs), track_objs, boxes, garage.screens(pics))


MARSHALS = [None]


def put_marshals(shot, track_objs):
    """Real marshals for the game's stiff ones (crowd_real.py); near a crash they wave yellow."""
    if MARSHALS[0] is None or os.environ.get("LMU_CROWD", "1") == "0":
        return
    import crash, crowd3d, crowd_real
    at, lens = MARSHALS[0]
    if os.path.exists(crowd_real.LIB):
        crowd_real.marshals(track_objs, at, lens, float(shot["fps"]), shot["frame_count"], [(h["f"], h["at_w"]) for h in crash.HITS])
    crowd3d.marshals_look([o for o in track_objs if not o.hide_render], at, lens)


def rest_scatter(on):
    """on: the trees, grass and ferns (hundreds of thousands of copies) stay out of the scene Blender keeps up to date while
    it's being built (renders have them either way): with them every small update took half a second. off: back in, for the file."""
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "NODES" and o.name.startswith("lmu_"):
                m.show_viewport = not on


def build(shot):
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import car_health
        got = car_health.get(shot)
        for c in shot.get("cars") or []:
            c["health"] = got.get(int(c.get("id", -1)))
    except Exception as e:  # noqa: BLE001
        print(f"car health failed: {e}", flush=True)
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    n = shot["frame_count"]
    frames = np.arange(1, n + 1, dtype=np.float32)
    scene.frame_start, scene.frame_end = 1, n
    # LMU_FRAME_STEP=k: render every k-th frame only (quick checks)
    scene.frame_step = max(1, int(os.environ.get("LMU_FRAME_STEP", "1")))
    scene.render.fps = shot["fps"]
    scene.render.resolution_x = shot["width"]
    scene.render.resolution_y = shot["height"]
    scene.render.resolution_percentage = 100

    if shot.get("track", {}).get("model"):
        say("STAGE", "reading car models")
        alcantara_ahead(shot)
        try:
            preload_cars(shot)
        except Exception as e:  # noqa: BLE001
            print(f"cars will be read later: {e}", flush=True)
    # Track.
    say("STAGE", "loading track")
    CUR_TRACK[0] = shot.get("track_name") or ""
    tr = shot["track"]
    objs = []
    if tr.get("model"):
        objs = load_model(tr["model"])
        root = bpy.data.objects.new("track", None)
        scene.collection.objects.link(root)
        t = tr["transform"]
        root.location = cv(t["pos"])
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = cq(t["rot"])
        root.scale = cs(t["scale"])
        for o in objs:
            if o.parent is None:
                o.parent = root
        if not is_game_asset(tr["model"]):
            fix_track_materials(objs)
        fix_albr_alpha(objs)
        try:
            fill_untextured_props(objs)
        except Exception as e:  # noqa: BLE001
            print(f"prop textures failed: {e}", flush=True)
        try:
            fix_collapsed_ad_uvs(objs)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"ad panel UVs failed: {e}", flush=True)
        try:
            fix_ad_layers(objs)
            mask_adverts(shot, objs)
        except Exception as e:  # noqa: BLE001
            print(f"ad boards failed: {e}", flush=True)
        road_tints = {}
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import track_fill
            road_tints = track_fill.fill(objs, CUR_TRACK[0], _texture_index())
        except Exception as e:  # noqa: BLE001
            print(f"white materials failed: {e}", flush=True)
        try:
            upgrade_track_textures(objs)
        except Exception as e:  # noqa: BLE001
            print(f"texture upgrade failed: {e}", flush=True)
        try:
            relayer_ground(objs)
            if road_tints:
                track_fill.tint(objs, road_tints)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"ground layers failed: {e}", flush=True)
        try:
            flat_verges(objs)
        except Exception as e:  # noqa: BLE001
            print(f"verges failed: {e}", flush=True)
        # Cycles on an 8 GB card: leave out track pieces that are both outside
        # the camera's view and far away (they can't show up in reflections).
        for o in objs:
            if o.type == "MESH" and hasattr(o, "cycles"):
                o.cycles.use_camera_cull = True
                o.cycles.use_distance_cull = True
    elif tr.get("obj"):
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=tr["obj"], forward_axis="NEGATIVE_Z", up_axis="Y")
        objs = [o for o in bpy.data.objects if o not in before]
        generated_track_materials(objs)
    track_objs = list(objs)
    lift_decals(track_objs)
    try:
        bd = add_backdrop(shot, track_objs)
        if bd is not None:
            track_objs.append(bd)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"terrain backdrop failed: {e}", flush=True)
    try:
        add_osm_buildings(shot, track_objs)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"OSM buildings failed: {e}", flush=True)
    try:
        tr_obj = replace_trees(shot, track_objs)
        if tr_obj is not None:
            track_objs.append(tr_obj)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"tree replacement failed: {e}", flush=True)
    try:
        gr_obj = add_grass_clumps(shot, track_objs)
        if gr_obj is not None:
            track_objs.append(gr_obj)
        fe_obj = add_ferns(shot, track_objs)
        if fe_obj is not None:
            track_objs.append(fe_obj)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"tree replacement failed: {e}", flush=True)
    rest_scatter(True)
    LIGHTS.clear()
    LIGHTS.update(shot.get("lights") or {})
    SHOT_CARS[:] = shot.get("cars") or []
    # per-car headlight brightness is baked into each car's light values
    # (car_lights); LMU_HEADLIGHTS scales every car on top
    HEADLIGHTS[0] = float(os.environ.get("LMU_HEADLIGHTS") or 1.0)
    if "headlights" not in LIGHTS and "headlights" in shot:
        LIGHTS["headlights"] = shot["headlights"]
    global RAIN_LEVEL, DAYLIGHT, WETNESS
    RAIN_LEVEL = float(shot.get("rain", 0.0) or 0.0)
    WETNESS = float(shot.get("wetness") or 0.0)
    DAYLIGHT = max(0.0, min(1.0, (float(shot.get("sun_elevation", 45.0)) + 4.0) / 12.0)) * \
        (1.0 - 0.5 * float(shot.get("clouds", 0.0) or 0.0))

    # Car templates: import each model once, hide, then copy per car.
    say("STAGE", "loading cars")
    templates_coll = bpy.data.collections.new("templates")
    scene.collection.children.link(templates_coll)
    cars_coll = bpy.data.collections.new("cars")
    scene.collection.children.link(cars_coll)
    templates = {}
    for car in shot["cars"]:
        path = car.get("model")
        if not path or path in templates:
            continue
        if not os.path.exists(path):
            print(f"missing model {path}", flush=True)
            continue
        objs = load_model(path)
        for o in objs:
            for c in o.users_collection:
                c.objects.unlink(o)
            templates_coll.objects.link(o)
        if not is_game_asset(path):
            fix_car_materials(objs)
            car_paint(objs)
        templates[path] = [o for o in objs if o.parent is None]
    bpy.context.view_layer.layer_collection.children["templates"].exclude = True
    template_kids = child_map()

    block_mesh = None

    def copy_tree(obj, parent, mapping):
        new = obj.copy()
        cars_coll.objects.link(new)
        new.parent = parent
        if new.animation_data:
            new.animation_data_clear()
        mapping.setdefault(base_name(obj.name), new)
        for c in template_kids.get(obj.name, ()):
            copy_tree(c, new, mapping)
        return new

    away = Vector((0.0, 0.0, -10000.0))
    car_paths = []
    for car in shot["cars"]:
        label = f"car_{car['id']}_{car['number']}"
        root = bpy.data.objects.new(label, None)
        cars_coll.objects.link(root)
        root.rotation_mode = "QUATERNION"
        mapping = {}
        if car.get("model") in templates:
            holder = bpy.data.objects.new(label + "_model", None)
            cars_coll.objects.link(holder)
            holder.parent = root
            mt = car["model_transform"]
            holder.location = cv(mt["pos"])
            holder.rotation_mode = "QUATERNION"
            holder.rotation_quaternion = cq(mt["rot"])
            holder.scale = cs(mt["scale"])
            for t in templates[car["model"]]:
                copy_tree(t, holder, mapping)
        else:
            if block_mesh is None:
                bpy.ops.mesh.primitive_cube_add(size=1.0)
                tmp = bpy.context.active_object
                block_mesh = tmp.data
                block_mesh.transform(Matrix.Diagonal((1.95, 4.7, 0.75, 1.0)) @ Matrix.Translation((0, 0, 0.5)))
                bpy.data.objects.remove(tmp, do_unlink=True)
            body = bpy.data.objects.new(label + "_block", block_mesh)
            cars_coll.objects.link(body)
            body.parent = root
            body.location = (0, 0, 0.25)
            mat = bpy.data.materials.new(label + "_paint")
            mat.use_nodes = True
            b = principled(mat)
            r, g, bb = car["color"]
            b.inputs["Base Color"].default_value = (r ** 2.2, g ** 2.2, bb ** 2.2, 1)
            b.inputs["Roughness"].default_value = 0.3
            body.data = block_mesh
            body.active_material = mat
            body.material_slots[0].link = "OBJECT"
            body.material_slots[0].material = mat

        # Cars carry a detailed interior (COCKPIT) and a low-detail copy
        # (COCKPIT_OUT) in the same place; the game shows one at a time, so
        # rendering both makes the dashboards clip through each other.
        try:
            subtree = [o for o in bpy.data.objects if descends(o, root)]
            names = {base_name(o.name).upper() for o in subtree}
            if "COCKPIT" in names:
                # like the game: the detailed cockpit only for a car the
                # camera gets close to (it's most of a car's triangles; 27
                # detailed cockpits overflowed the 8 GB card)
                near = car_min_cam_dist(car, shot) < float(os.environ.get("LMU_INTERIOR_DIST", "30"))
                hide = "COCKPIT_OUT" if near else "COCKPIT"
                lows = [o for o in subtree if base_name(o.name).upper() == hide]
                if not near and not any(base_name(o.name).upper() == "COCKPIT_OUT" for o in subtree):
                    lows = []  # no low-detail copy: keep the detailed one
                n_low = 0
                # exterior parts some models hang under the cockpit node (the BMW
                # M4's rear wing is a child of COCKPIT) stay: they're not interior
                ext = re.compile(r"wing|spoil|mirror|body|bumper|bonnet|hood|diffus|splitter|canard|fin", re.I)
                for lo in lows:
                    for o in [lo] + descendants(lo):
                        if o is not lo and ext.search(base_name(o.name)):
                            continue
                        o.hide_render = True
                        n_low += 1
                if n_low:
                    what = "low-detail" if near else "detailed (camera never close)"
                    print(f"car {car['id']}: {what} interior hidden ({n_low} objects)", flush=True)
        except Exception as e:
            print(f"interior swap failed: {e}", flush=True)
        # LMU_FAR_DECIMATE=r: cars the camera never gets within 40 m of get
        # their meshes simplified once to ratio r (a 27-car grid of full
        # models overflows the 8 GB card; far away the detail is sub-pixel)
        far_ratio = float(os.environ.get("LMU_FAR_DECIMATE", "0") or 0)
        if 0 < far_ratio < 1 and car_min_cam_dist(car, shot) > 40.0:
            try:
                dg = bpy.context.evaluated_depsgraph_get()
                done, before, after, seen = 0, 0, 0, set()
                for o in [o for o in bpy.data.objects if descends(o, root)]:
                    if o.type != "MESH" or o.hide_render or o.data.name in seen or len(o.data.polygons) < 2000:
                        continue
                    seen.add(o.data.name)
                    before += len(o.data.polygons)
                    m = o.modifiers.new("lmu_far", "DECIMATE")
                    m.ratio = far_ratio
                    dg.update()
                    new = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
                    o.modifiers.remove(m)
                    old = o.data
                    for u in [x for x in bpy.data.objects if x.data == old]:
                        u.data = new
                    after += len(new.polygons)
                    done += 1
                print(f"car {car['id']}: far from the camera, {done} meshes simplified "
                      f"{before / 1e3:.0f}k -> {after / 1e3:.0f}k faces", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"far decimate failed: {e}", flush=True)
        # Cockpit shots: hide this car's helmet while the camera sits in it.
        hh = car.get("hide_helmet") or []
        if hh:
            helmets = [o for o in mapping.values() if hasattr(o, "name") and "HELMET" in o.name.upper()]
            prev = None
            for fi, hide in enumerate(hh):
                if hide != prev:
                    for o in helmets:
                        o.hide_render = bool(hide)
                        o.keyframe_insert("hide_render", frame=fi + 1)
                    prev = hide
        # The driver's head: the helmet leans with the g-forces and looks into
        # corners, turning about a neck pivot under the top of the helmet.
        head = car.get("head") or []
        if head:
            try:
                rig_head(root, mapping, head, frames)
            except Exception as e:  # noqa: BLE001
                print(f"head failed: {e}", flush=True)
        # Per-frame car pose.
        locs, rots = [], []
        nodes = car["nodes"]
        nn = len(nodes)
        node_loc = [[] for _ in nodes]
        node_rot = [[] for _ in nodes]
        node_scl = [[] for _ in nodes]
        fast = []
        last = None
        for f in car["frames"]:
            if f is None:
                f = last if last is not None else None
                locs.append(away)
                rots.append(Quaternion())
                fast.append(0.0)
                for i in range(nn):
                    if f is not None and len(f) >= 8 + 10 * nn:
                        o = 8 + 10 * i
                        node_loc[i].append(cv(f[o:o + 3]))
                        node_rot[i].append(cq(f[o + 3:o + 7]))
                        node_scl[i].append(cs(f[o + 7:o + 10]))
                    else:
                        node_loc[i].append(node_loc[i][-1] if node_loc[i] else Vector())
                        node_rot[i].append(node_rot[i][-1] if node_rot[i] else Quaternion())
                        node_scl[i].append(node_scl[i][-1] if node_scl[i] else Vector((1, 1, 1)))
                continue
            last = f
            locs.append(cv(f[0:3]))
            rots.append(cq(f[3:7]))
            fast.append(f[7])
            for i in range(nn):
                o = 8 + 10 * i
                node_loc[i].append(cv(f[o:o + 3]))
                node_rot[i].append(cq(f[o + 3:o + 7]))
                node_scl[i].append(cs(f[o + 7:o + 10]))
        car_paths.append(locs)
        CAR_ROOTS.append((root, car))
        rots = continuous_quats(rots)
        animate(root, "location", [[v[k] for v in locs] for k in range(3)], frames)
        animate(root, "rotation_quaternion", [[q[k] for q in rots] for k in range(4)], frames)

        for i, name in enumerate(nodes):
            obj = mapping.get(name)
            if obj is None:
                continue
            obj.rotation_mode = "QUATERNION"
            nr = continuous_quats(node_rot[i])
            animate(obj, "location", [[v[k] for v in node_loc[i]] for k in range(3)], frames)
            animate(obj, "rotation_quaternion", [[q[k] for q in nr] for k in range(4)], frames)
            animate(obj, "scale", [[v[k] for v in node_scl[i]] for k in range(3)], frames)

        cam_at = shot.get("camera") or []
        away_ = min(((Vector(cv(cam_at[i][0:3])) - locs[i]).length for i in range(min(len(locs), len(cam_at)))), default=0.0)
        if car.get("hands") and away_ < 15.0:              # (nobody sees hands on a wheel from further away)
            try:
                rig_hands(scene, root, mapping, car["hands"], frames)
            except Exception as e:  # never let the hands break a render
                print(f"hands failed: {e}", flush=True)

        for o in cars_coll.objects:
            if o.type == "MESH" and hasattr(o, "cycles") and o.parent and descends(o, root):
                o.cycles.use_camera_cull = True
                o.cycles.use_distance_cull = True
        if car.get("model") and car["model"].endswith(".blend"):
            copied = single_interior([o for o in cars_coll.objects if o.parent and descends(o, root)])
            solid_rims(copied)
            WEAR_CARS.append((root, copied, car))
            try:
                standin_materials(copied)
                alcantara(copied, shot["out_dir"])
                button_glow(copied)
                led_glow(copied)
                smooth_glass(copied)
                if shot.get("trackmap"):
                    apply_trackmap(copied, shot["trackmap"])
                cockpit_lights(scene, root, car)
            except Exception as e:  # never let materials break a render
                print(f"standins failed: {e}", flush=True)
            apply_livery(copied, car)
            if car.get("plate"):
                apply_plate(copied, car["plate"])
            if car.get("panel"):
                try:
                    side_panels(copied, car["panel"], n, frames, shot["out_dir"])
                except Exception as e:  # noqa: BLE001
                    print(f"side panels failed: {e}", flush=True)
            if car.get("dash"):
                apply_dash(copied, car, shot["out_dir"], n)
            bake_car_lights(copied, light_series(car, n, shot["fps"]), frames)
            copied = [o for o in cars_coll.objects if o.parent and descends(o, root)]     # cockpit lamps were removed
            pipes = []
            try:
                pipes = game_backfire(copied, root)
            except Exception as e:  # noqa: BLE001
                print(f"game backfire failed: {e}", flush=True)
            try:
                brake_disc_glow(copied, car, n, shot["fps"], frames)
                exhaust_flames(scene, copied, root, car, locs, n, shot["fps"], frames, pipes)
                cam_near = shot.get("camera") or []
                if cam_near and min((Vector(cv(cam_near[i][0:3])) - locs[i]).length
                                    for i in range(0, min(len(locs), len(cam_near)), 5)) < 60.0:
                    heat_haze(scene, copied, root, car, locs, n, shot["fps"], frames)
            except Exception as e:  # never let the heat effects break a render
                print(f"heat fx failed: {e}", flush=True)

        # Sharp vs motion-blurred rims.
        for names, show_when_fast in ((car["sharp_rims"], False), (car["blur_rims"], True)):
            hidden = [0.0 if (fv > 0.5) == show_when_fast else 1.0 for fv in fast]
            for name in names:
                obj = mapping.get(name)
                if obj is None:
                    continue
                for d in descendants(obj):
                    animate(d, "hide_render", [hidden], frames, "CONSTANT")
                    animate(d, "hide_viewport", [hidden], frames, "CONSTANT")

    bpy.context.view_layer.update()
    # Camera.
    say("STAGE", "camera and lighting")
    cam_data = bpy.data.cameras.new("studio_cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 20000.0
    cam = bpy.data.objects.new("studio_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    cf = shot["camera"]
    cl = [cv(c[0:3]) for c in cf]
    cr = continuous_quats([cam_q(c[3:7]) for c in cf])
    lens = [12.0 / math.tan(math.radians(c[7]) / 2.0) for c in cf]
    if shot.get("real_camera") and shot.get("camera_style") == "fan" and shot.get("look") not in ("iphone", "gopro"):
        # a phone at its longest zoom can't hold a car as tight as a TV lens (7 degrees at most)
        n_wide = 0
        for i, c in enumerate(cl):
            if not any(i < len(p) and (p[i] - c).length < 3.0 for p in car_paths):
                lens[i] = min(lens[i] / 1.25, 12.0 / math.tan(math.radians(7.0) / 2.0))
                n_wide += 1
        print(f"phone zoom: {n_wide} frames a little wider", flush=True)
    try:
        cl, cr = car_motion_jolts(shot, cl, cr, car_paths)
    except Exception as e:  # noqa: BLE001
        print(f"car motion jolts failed: {e}", flush=True)
    try:
        if shot.get("look") == "iphone":
            cl, cr = phone_camera(shot, cl, cr)
        else:
            cr = handheld_camera(shot, cl, cr, car_paths)
    except Exception as e:  # noqa: BLE001
        print(f"handheld camera failed: {e}", flush=True)
    animate(cam, "location", [[v[k] for v in cl] for k in range(3)], frames)
    animate(cam, "rotation_quaternion", [[q[k] for q in cr] for k in range(4)], frames)
    animate(cam_data, "lens", [lens], frames)

    # Depth of field can track the nearest car in frame or use a fixed focus.
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = max(0.1, float(shot.get("aperture_fstop", 4.0)))
    if shot.get("camera_style") == "fan":
        # a fan's phone (iPhone 15 Pro class), as full-frame equivalents:
        # main camera 24 mm f/1.78 on a ~3.6x crop sensor = f/6.4, cropped
        # (2x-4x zoom) it scales up; the 5x tele 120 mm f/2.8 on a ~7.7x crop
        # = f/21, digital zoom past it scales up again
        def iphone_fstop(f35):
            return 6.4 * max(1.0, f35 / 24.0) if f35 < 120.0 else 21.4 * (f35 / 120.0)
        animate(cam_data, "dof.aperture_fstop", [[iphone_fstop(l) for l in lens]], frames)
        print(f"fan camera: phone aperture f/{iphone_fstop(lens[0]):.0f} at {lens[0]:.0f} mm", flush=True)
        try:
            # off: its wires come out as thick poles, and they stand on the track in the other cameras' shots
            if os.environ.get("LMU_FAN_FENCE") == "1":
                add_fan_fence(scene, shot)
        except Exception as e:  # noqa: BLE001
            print(f"catch fence failed: {e}", flush=True)
    elif shot.get("aperture_frames"):
        # keyframed aperture (each key's f-stop, blended key to key in the studio)
        af = [max(0.1, float(x)) for x in shot["aperture_frames"]][:len(frames)]
        af += [af[-1]] * (len(frames) - len(af))
        animate(cam_data, "dof.aperture_fstop", [af], frames)
        print(f"keyframed aperture: f/{min(af):.1f} - f/{max(af):.1f}", flush=True)
    # onboard: camera sits inside a car -> game-like deep focus (cockpit and road sharp)
    inside = 0
    for i in range(0, len(cl), max(1, len(cl) // 20)):
        if any(i < len(pth) and (pth[i] - cl[i]).length < 3.0 for pth in car_paths):
            inside += 1
    onboard = inside >= max(1, len(range(0, len(cl), max(1, len(cl) // 20))) // 2)
    if onboard:
        cam_data.dof.aperture_fstop = max(cam_data.dof.aperture_fstop, 16.0)
        print("onboard camera: deep focus", flush=True)
    # the car the camera rides in (for any real part of the shot, e.g. an
    # onboard segment of a cut-up video): its mirrors / rear-view screen get a
    # live feed and its windscreen the dirt
    step = max(1, len(cl) // 40)
    samples = list(range(0, len(cl), step))
    best = None
    for k, pth in enumerate(car_paths):
        n_in = sum(1 for i in samples if i < len(pth) and (pth[i] - cl[i]).length < 3.0)
        if n_in and (best is None or n_in > best[0]):
            best = (n_in, k)
    if best is not None and best[0] >= max(1, len(samples) // 10):
        MIRROR_HOST[0] = CAR_ROOTS[best[1]]
        pth = car_paths[best[1]]
        ins = [i for i in range(min(len(cl), len(pth))) if (pth[i] - cl[i]).length < 3.0]
        if ins:
            MIRROR_RANGE[0] = (ins[0] + 1, ins[-1] + 1)
        print(f"camera rides in car {CAR_ROOTS[best[1]][1].get('id')} for {best[0]}/{len(samples)} samples", flush=True)
        try:
            dirty_windscreen(MIRROR_HOST[0][0])
        except Exception as e:  # noqa: BLE001
            print(f"windscreen dirt failed: {e}", flush=True)
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import car_life
        n_life = shot["frame_count"]
        lmu_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu")
        fits = json.load(open(os.path.join(lmu_, "setup_fit.json")))
        stands = json.load(open(os.path.join(lmu_, "susp.json")))
        n_seat = 0
        if n_life > 2 and not _ROAD_PARTS:
            set_road_parts(track_objs)
        for r_, c_ in CAR_ROOTS if n_life > 2 else ():
            fit = next((v for k, v in fits.items() if f"/{k}/" in (c_.get("model") or "")), None)
            up_ = c_.get("wheel_up")
            if up_:
                fit = next((v for k, v in stands.items() if f"/{k}/" in (c_.get("model") or "")), None)
            if fit and (not up_ or len(up_) >= n_life):
                n_seat += car_life.seat_car(r_, list(descendants(r_)), fit, lambda x, y, z: road_z(Vector((x, y, z)), z, True), list(range(1, n_life + 1)), [(1, n_life)], cam, wheel_up=up_)
        print(f"cars set on their own tyres: {n_seat} of {len(CAR_ROOTS)}", flush=True)
        grime = float(os.environ.get("LMU_GRIME", "1"))
        print(f"dark tyres {car_life.dark_tyres()}, grimy panels {sum(car_life.race_grime(r_, list(descendants(r_)), grime) for r_, _c in CAR_ROOTS)}", flush=True)
        print("dark cabins (plain, textured):", car_life.dark_cabin(), flush=True)
        if n_life > 2:
            def turned(c_):
                """how far each wheel turns from every frame to the next (rad)"""
                w = c_.get("wheel_speed")
                if not w or len(w) < n_life or not any(any(x) for x in w):
                    return None
                w = np.array(w[:n_life], dtype=float)
                return (w + np.concatenate([w[1:], w[-1:]])) / 2 / shot["fps"]
            car_life.bring_to_life(scene, [(r_, [o for o in descendants(r_)]) for r_, _c in CAR_ROOTS], shot["fps"],
                                   list(range(1, n_life + 1)), [(1, n_life)], turns=[turned(c_) for _r, c_ in CAR_ROOTS])
    except Exception as e:  # noqa: BLE001
        print(f"car life failed: {e}", flush=True)
    try:
        clear_windscreens()
    except Exception as e:  # noqa: BLE001
        print(f"clear windscreens failed: {e}", flush=True)
    try:
        add_track_rubber(shot, car_paths, track_objs)
    except Exception as e:  # noqa: BLE001
        print(f"track rubber failed: {e}", flush=True)
    try:
        lived_in(shot, car_paths, track_objs, cl)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"wear and life failed: {e}", flush=True)
    if True:
        try:
            crashes(shot, track_objs, cl, cam)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"crash physics failed: {e}", flush=True)
        try:
            pit_stops(shot, track_objs, cl)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"pit crew failed: {e}", flush=True)
        try:
            put_marshals(shot, track_objs)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"marshals failed: {e}", flush=True)
    try:
        add_car_fx(scene, shot, car_paths, cl, track_objs)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"sparks / debris failed: {e}", flush=True)
    aspect = float(shot.get("width", 16)) / max(1.0, float(shot.get("height", 9)))
    ids = [c.get("id") for _, c in CAR_ROOTS]
    tap_car, tap_pt = shot.get("focus_car"), shot.get("focus_point")
    if os.environ.get("LMU_FOCUS_CAR"):
        tap_car = int(os.environ["LMU_FOCUS_CAR"])
    _tap_car = next((c for _r, c in CAR_ROOTS if c.get("id") == tap_car), None) if tap_car is not None else None
    if _tap_car is not None:
        # keep that car sharp all shot, from its own frames (car_paths isn't
        # always in CAR_ROOTS order, so the old lookup could pick another car)
        fr = _tap_car["frames"]
        last = None
        lastf = None
        focus = []
        for i in range(len(cl)):
            f = fr[i] if i < len(fr) else None
            if f is not None:
                last, lastf = cv(f[:3]) + Vector((0, 0, 0.6)), f
            focus.append(max(0.3, near_side(lastf, cl[i])) if last is not None else float(shot.get("focus_distance", 30.0)))
        print(f"focus: car {tap_car} (from its frames)", flush=True)
    elif tap_car is not None and tap_car in ids and ids.index(tap_car) < len(car_paths):
        # tapped a car in the studio: keep it sharp all shot
        pth = car_paths[ids.index(tap_car)]
        focus = [max(0.3, ((pth[min(i, len(pth) - 1)] + Vector((0, 0, 0.6))) - cl[i]).length) for i in range(len(cl))]
        print(f"focus: tapped car {tap_car}", flush=True)
    elif tap_pt is not None:
        p = cv(tap_pt)
        focus = [max(0.3, (p - cl[i]).length) for i in range(len(cl))]
        print("focus: tapped point", flush=True)
    elif shot.get("autofocus", True):
        # phone-style continuous AF: the car most in the frame (near the
        # centre, bigger when closer), anywhere in the picture, never the
        # fence in front of the lens; between cars it holds, it doesn't drift
        # to a fixed distance
        raw = []
        for i in range(len(cl)):
            q = cr[i]
            fwd = q @ Vector((0, 0, -1))
            half_v = math.radians(cf[i][7]) / 2.0
            half_h = math.atan(math.tan(half_v) * aspect)
            best = None
            for pth, (_r, car_) in zip(car_paths, CAR_ROOTS):
                if i >= len(pth):
                    continue
                v = pth[i] + Vector((0, 0, 0.6)) - cl[i]
                dist = v.length
                if dist < 3.0 or dist > 500.0:  # < 3 m: the car we're sitting in
                    continue
                loc = q.inverted() @ v
                if loc.z >= 0:
                    continue
                ax = abs(math.atan2(loc.x, -loc.z)) / half_h
                ay = abs(math.atan2(loc.y, -loc.z)) / half_v
                if ax > 1.05 or ay > 1.05:
                    continue
                score = max(ax, ay) + dist / 300.0
                if best is None or score < best[0]:
                    f_ = car_["frames"][i] if i < len(car_["frames"]) else None
                    best = (score, near_side(f_, cl[i]) if f_ is not None else dist)
            raw.append(best[1] if best else None)
        first = next((d for d in raw if d is not None), float(shot.get("focus_distance", 30.0)))
        focus, cur = [], first
        for d in raw:
            if d is not None:
                cur = cur + (d - cur) * 0.35
            focus.append(cur)
    else:
        focus = [max(0.1, float(shot.get("focus_distance", 30.0)))] * len(cl)
    if shot.get("look") in ("gopro", "iphone"):
        # action cameras / phones: tiny sensor, wide lens - everything in focus
        cam_data.dof.use_dof = False
    if onboard:
        # the dash is ~0.7 m away: no aperture keeps it and the road sharp, and
        # the game's onboards have no depth of field either
        cam_data.dof.use_dof = False
    animate(cam_data, "dof.focus_distance", [focus], frames)

    # Sun + sky.
    d = cv(shot["sun_dir"]).normalized()
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 4.5
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    for k, v in (("shadow_cascade_max_distance", 400.0), ("shadow_cascade_count", 4),
                 ("use_contact_shadow", True), ("use_shadow_jitter", True), ("shadow_jitter_overblur", 10.0)):
        if hasattr(sun_data, k):
            setattr(sun_data, k, v)

    # Sun: exposure in stops with normalisation off (user's tuned look: 9.5)
    sun_exp = float(os.environ.get("LMU_SUN_EXPOSURE", shot.get("sun_exposure", 9.5)))
    if hasattr(sun_data, "normalize") and hasattr(sun_data, "exposure"):
        sun_data.normalize = False
        sun_data.exposure = sun_exp
    # weather / time of day (studio Conditions panel)
    el = float(shot.get("sun_elevation", math.degrees(math.asin(max(-1.0, min(1.0, -d.z))))))
    clouds = float(shot.get("clouds", 0.0) or 0.0)
    rain = float(shot.get("rain", 0.0) or 0.0)
    # telemetry track wetness (0..1): standing water even when it isn't raining
    wetness = float(shot.get("wetness") or 0.0)
    day = max(0.0, min(1.0, (el + 4.0) / 12.0))
    scene["lmu_clouds"] = clouds
    scene["lmu_rain"] = rain
    # rain means a thick, even overcast whatever the cloud setting says
    ov = max(clouds, min(1.0, rain * 1.6))
    if hasattr(sun_data, "exposure"):
        # overcast: almost no direct sun and very soft shadows; night: none
        k = day * (1.0 - (0.88 + 0.1 * min(1.0, rain * 2.0)) * ov)
        sun_data.exposure = sun_exp + (math.log2(k) if k > 1e-4 else -30)
    sun_data.angle = math.radians(1.5 + 25.0 * ov + 20.0 * min(1.0, rain * 2.0))
    if hasattr(sun_data, "exposure") and not getattr(sun_data, "normalize", True):
        # a wider sun gave more light too (its strength is per bit of sky): 40 % cloud came out three times as bright as 20 %.
        # Now only the clouds decide, and "light clouds" (20 %) stays as it was. Rain keeps its own look.
        sun_data.exposure += 2.0 * math.log2(math.radians(6.5) / sun_data.angle) * (1.0 - min(1.0, rain * 4.0))
    if day < 1.0:
        moon = bpy.data.lights.new("moon", "SUN")
        moon.color = (0.6, 0.7, 1.0)
        moon.angle = math.radians(6)
        if hasattr(moon, "normalize"):
            moon.normalize = False
            moon.exposure = sun_exp - 13.5 - 2.0 * clouds
        else:
            moon.energy = 0.02
        mo = bpy.data.objects.new("moon", moon)
        scene.collection.objects.link(mo)
        mo.rotation_mode = "QUATERNION"
        md = Vector((d.x * -0.5, d.y * -0.5, -0.8)).normalized()  # high, opposite the sun
        mo.rotation_quaternion = (-md).to_track_quat("Z", "Y")
        moon.energy = moon.energy * (1.0 - day)
    # the track .blend brings its own preview lamps (<track>_Sun, a big
    # <track>_Fill area light): part of the tuned daytime look, but they lit
    # night scenes like day. Scale them with daylight / overcast.
    # Off by default: a second sun and a huge fill light on top of the replay's own sun and
    # sky gave double shadows and flat, washed-out days. LMU_TRACK_LAMPS=1 brings them back.
    preview = os.environ.get("LMU_TRACK_LAMPS", "0") != "1"
    for o in track_objs:
        if preview and o.type == "LIGHT" and re.search(r"_(Sun|Fill)(\.\d+)?$", o.name):
            print(f"track file's own lamp off: {o.name} ({o.data.type})", flush=True)
            o.hide_render = True
            continue
        if o.type == "LIGHT" and o.data.type in ("SUN", "AREA"):
            if o.data.type == "SUN":
                f = day * (1.0 - (0.6 + 0.35 * min(1.0, rain * 2.0)) * ov)
            else:
                f = day * max(0.15, 1.0 - 0.45 * ov - 0.25 * rain)
            o.data.energy *= f
            if f <= 1e-4:
                o.hide_render = True
    setup_world(scene, d)
    if os.environ.get("LMU_SKY", "game") == "game" and day > 0.05 and rain < 0.25:
        try:
            add_game_clouds(scene, -d, cv(shot["camera"][0][0:3]), coverage=0.35 + 0.65 * clouds)
        except Exception as e:  # never let the clouds break a render
            print(f"game clouds failed: {e}", flush=True)
    wet = max(rain, wetness)
    if wet > 0.02:
        try:
            wet_track(track_objs, wet)
            if rain > 0:
                add_rain(scene, shot, rain)
            add_spray(scene, shot, wet, car_paths, frames)
        except Exception as e:  # noqa: BLE001
            print(f"rain failed: {e}", flush=True)
    try:
        add_track_lights(scene, shot, day, ov)
    except Exception as e:  # noqa: BLE001
        print(f"track lights failed: {e}", flush=True)
    if os.environ.get("LMU_NO_CULL") != "1":
        try:
            cull_track(shot, track_objs)
        except Exception as e:  # noqa: BLE001
            print(f"view cull failed: {e}", flush=True)
        try:
            cull_cars(shot)
        except Exception as e:  # noqa: BLE001
            print(f"car cull failed: {e}", flush=True)
    print(f"conditions: sun {el:.0f} deg, clouds {clouds:.2f}, rain {rain:.2f}, wet {wetness:.2f}", flush=True)

    # Render settings.
    r = scene.render
    try:
        scene.view_settings.view_transform = "AgX"
        want_look = os.environ.get("LMU_LOOK", "Punchy")
        for look in (f"AgX - {want_look}", want_look, "AgX - Medium High Contrast"):
            try:
                scene.view_settings.look = look
                break
            except TypeError:
                continue
    except TypeError:
        scene.view_settings.view_transform = "Filmic"
    # night / heavy overcast: open up the exposure like a camera would
    scene.view_settings.exposure = float(shot.get("exposure", 0.0)) + 1.6 * (1.0 - day) + 0.15 * clouds * day * (1.0 - min(1.0, rain * 3.0)) - 0.35 * min(1.0, rain * 1.5) * day
    add_glare(scene)
    apply_look(scene, shot.get("look", "clean"), shot.get("look_params"))
    try:
        real_daylight(scene, shot)
    except Exception as e:  # noqa: BLE001
        print(f"real daylight failed: {e}", flush=True)
    try:
        if shot.get("look") == "gopro" and not shot.get("still_frame"):
            import nose_cam
            nose_cam.bits(scene, shot, cl, cr, FX_EVENTS, animate, shutter_frames(shot), 1.0 - DAYLIGHT, max(rain, wetness))
            nose_cam.day_look(scene, shot, 1.0 - DAYLIGHT)
            nose_cam.broken(scene, shot, FX_EVENTS, shot["out_dir"], 1.0 - DAYLIGHT)
            nose_cam.grade(scene, shot, 1.0 - DAYLIGHT)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"nose camera bits failed: {e}", flush=True)
    if shot["engine"] == "CYCLES":
        r.engine = "CYCLES"
        cyc = scene.cycles
        cyc.samples = shot["samples"]
        want = shot.get("denoise", False)
        small = 100
        if shot.get("still_frame") is None:
            lines = int(1.3 * int(shot.get("camera_lines") or 540))     # (a little to spare: its lens and its shake eat into it)
            if shot.get("real_camera") and lines < shot["height"]:
                # a car's own camera holds this many lines and no more: what's rendered beyond them is thrown away after
                import camera_finish
                if all(k_ == "car" for k_ in camera_finish.kinds(shot)):
                    small = max(40, math.ceil(100 * lines / shot["height"]))
            speed = os.environ.get("LMU_SPEED") or shot.get("speed") or "normal"        # full, normal, fast
            if speed == "fast":
                small = min(small, 60)
                cyc.samples, want = min(cyc.samples, 14), True
            elif speed == "normal" and want and cyc.samples <= 64:
                # (four fifths of the size with four fifths of the samples costs what 70 % with all of them did, and is sharper)
                small = min(small, 80)
                cyc.samples = max(12, round(cyc.samples * 0.8))
        if small < 100:
            scene.render.resolution_percentage = small
            print(f"rendered at {small} % ({shot['width'] * small // 100} x {shot['height'] * small // 100}), {cyc.samples} samples, made full size after", flush=True)
        cyc.use_denoising = bool(want) and denoise_available()
        if cyc.use_denoising:
            cyc.denoiser = "OPENIMAGEDENOISE"
            for k, v in (("denoising_use_gpu", True), ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
                         ("denoising_prefilter", "ACCURATE"), ("denoising_quality", "HIGH")):
                if hasattr(cyc, k):
                    setattr(cyc, k, v)
            if hasattr(cyc, "denoising_use_gpu"):
                cyc.denoising_use_gpu = not denoise_on_cpu(shot)        # (fit_to_vram may still move it off a full card)
            say("STAGE", f"denoiser on ({'processor' if denoise_on_cpu(shot) else 'graphics card'})")
        elif want:
            # distro Blender builds often lack OpenImageDenoise: render without
            # it, with more samples to keep the noise down
            cyc.samples = max(cyc.samples, 185)
            say("STAGE", "no denoiser in this Blender build, using more samples")
        # The user's own tuned Cycles settings (from ~/Documents/RoadAtlanta_gene.blend):
        # max 185 samples (adaptive, 0.01 noise threshold), 12 bounces total with
        # 4 diffuse / 4 glossy (reflections) / 12 transmission / 8 transparent,
        # indirect clamp 10, caustics on, light tree on, AgX at +2 exposure.
        # with few samples, stopping early saves next to nothing and leaves grain that flickers from frame to frame
        cyc.use_adaptive_sampling = shot["samples"] > 32
        cyc.adaptive_threshold = float(os.environ.get("LMU_NOISE", "0.05"))     # (the denoiser does the rest)
        for k, v in (("use_camera_cull", True), ("camera_cull_margin", 0.25),
                     ("use_distance_cull", True), ("distance_cull_margin", 300.0)):
            if hasattr(cyc, k):
                setattr(cyc, k, v)
        cyc.adaptive_min_samples = min(6, shot["samples"])
        cyc.max_bounces = 12
        for k, v in (("diffuse_bounces", 4), ("glossy_bounces", 4), ("transmission_bounces", 12),
                     ("volume_bounces", 0), ("transparent_max_bounces", 48), ("sample_clamp_direct", 0.0),
                     ("sample_clamp_indirect", 10.0), ("blur_glossy", 1.0), ("caustics_reflective", True),
                     ("caustics_refractive", True), ("use_light_tree", True), ("light_sampling_threshold", 0.01),
                     ("use_auto_tile", True), ("tile_size", 2048), ("pixel_filter_type", "BLACKMAN_HARRIS"),
                     ("filter_width", 1.5),
                     # textures capped for the 8 GB card: whole-track scenes are much
                     # heavier than a single shot set (the RX 6600 hung on one before)
                     ("texture_limit_render", os.environ.get("LMU_TEXTURE_LIMIT", "2048"))):
            if hasattr(cyc, k):
                setattr(cyc, k, v)
        # by day there's one light that matters. The light tree sorts through every glowing triangle of 30 cars
        # (300000) for each ray: a quarter of a frame's time for nothing you can see. At night it earns its keep.
        if DAYLIGHT > 0.5 and os.environ.get("LMU_LIGHT_TREE") != "1":
            cyc.use_light_tree = False
            # and every light sample goes to the sun: glowing parts are still seen glowing, but aren't lamps, and
            # the cars' own lamps (180 on a full grid) can't be made out in daylight
            for m in bpy.data.materials:
                m.cycles.emission_sampling = "NONE"
            off = 0
            for o in bpy.data.objects:
                if o.type == "LIGHT" and o.data.type != "SUN" and not o.hide_render:
                    if o.animation_data:
                        o.animation_data_clear()
                    o.hide_render = True
                    off += 1
            print(f"daylight: the sun is the only lamp ({off} car and track lamps left out)", flush=True)
        if DAYLIGHT > 0.5 and os.environ.get("LMU_LONG_BOUNCES") != "1":
            # (the Spa two-lap video's: outdoors in the sun the rest changes nothing)
            cyc.max_bounces, cyc.diffuse_bounces, cyc.glossy_bounces, cyc.transmission_bounces = 4, 1, 2, 4
            cyc.caustics_reflective = cyc.caustics_refractive = False
            if shot.get("still_frame") is not None:
                # a photo has the time: shade picks up the colour of what's beside it
                cyc.max_bounces, cyc.diffuse_bounces, cyc.glossy_bounces, cyc.transmission_bounces = 8, 3, 4, 8
        if scene.world:
            # the sky is smooth: where its light comes from is known well enough at 512 (4096 took 0.5 s a frame)
            scene.world.cycles.sampling_method, scene.world.cycles.sample_map_resolution = "MANUAL", 512
        # scanned trees: looking through a forest crosses many leaf/card
        # cutouts; past the limit Cycles paints black blocks
        if bpy.data.objects.get("lmu_trees"):
            cyc.transparent_max_bounces = int(os.environ.get("LMU_TREE_ALPHA_BOUNCES", "64"))
        # gravel dust smoke needs multiple scattering to look like bright dust
        # (single scattering turns a dense cloud grey); only when there is some
        if any(o.type == "VOLUME" and o.name.startswith("fx_smoke") for o in bpy.data.objects):
            cyc.volume_bounces = int(os.environ.get("LMU_DUST_BOUNCES", "1"))
            # walked through in even steps: how much a thin veil hides then comes out exact. By chance hits (the other
            # way) the sky behind it is speckled at few samples
            if hasattr(cyc, "volume_biased") and shot["samples"] <= 64:
                cyc.volume_biased = True
                # three cells of the cloud at a time (its billows are far bigger): with the camera in the dust, going through
                # it cell by cell took two thirds of the frame
                cyc.volume_step_rate, cyc.volume_max_steps = 3.0, 160
        # LMU_VOLUME_STEP=k: coarser ray-marching through smoke volumes (k x faster-ish; soft smoke hides it)
        if os.environ.get("LMU_VOLUME_STEP") and hasattr(cyc, "volume_step_rate"):
            cyc.volume_step_rate = float(os.environ["LMU_VOLUME_STEP"])
        # the texture cap only applies with Simplify on. Full-size textures
        # by default (the user prefers them and most scenes fit); the cap is
        # used once a scene ran out of GPU memory (oom_restart) or when
        # LMU_TEXTURE_LIMIT is set by hand.
        r.use_simplify = bool(os.environ.get("LMU_TEXTURE_LIMIT") or os.environ.get("LMU_OOM_RETRY"))
        if r.use_simplify:
            print(f"textures capped at {cyc.texture_limit_render} px", flush=True)
        # (the user's file used +2 exposure with a much dimmer sun/sky than ours)
        pass
        # the CPU prepares the scene and denoises when that doesn't fit on the card
        # (~9 s a frame at 4 threads): all but two threads, the desktop keeps those
        r.threads_mode = "FIXED"
        r.threads = int(os.environ.get("LMU_BLENDER_THREADS") or max(4, (os.cpu_count() or 4) - 2))
        prefs = bpy.context.preferences.addons["cycles"].preferences
        # HIP-RT (hardware ray tracing): a third off a frame on the RX 6600. It needs
        # room on the card; if it can't build its tree the render restarts without it
        # (gpu_crash_restart). LMU_HIPRT=0 leaves it off.
        if hasattr(prefs, "use_hiprt"):
            prefs.use_hiprt = os.environ.get("LMU_HIPRT", "1") == "1"
        device = "CPU"
        # rendering and the noise filter each have their own switch in the studio: the card is set up when either wants it
        on_cpu = render_on_cpu(shot)
        kinds = () if on_cpu and (denoise_on_cpu(shot) or not cyc.use_denoising) else ("HIP", "OPTIX", "CUDA", "ONEAPI", "METAL")
        for kind in kinds:
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                gpus = [dv for dv in prefs.devices if dv.type == kind]
                if gpus:
                    for dv in prefs.devices:
                        dv.use = dv.type == kind
                    cyc.device = "CPU" if on_cpu else "GPU"
                    device = "CPU" if on_cpu else kind
                    break
            except TypeError:
                continue
        print(f"cycles device: {device}", flush=True)
        if on_cpu:
            cyc.device = "CPU"
        elif device == "CPU":
            raise RuntimeError("no graphics card found for Cycles (to render on the processor, "
                               "choose Processor in the Export window)")
        if cyc.use_denoising and shot.get("still_frame") is None:
            try:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import render_eta
                dev_ = "cpu" if denoise_on_cpu(shot) else "gpu"
                if render_eta.want_denoise_time(dev_):
                    say("STAGE", "timing the denoiser")
                    k_ = r.resolution_percentage / 100
                    s_ = denoise_seconds(r.resolution_x * k_, r.resolution_y * k_, dev_ == "gpu")
                    if s_:
                        DENOISE_TIME[dev_] = s_ / (r.resolution_x * r.resolution_y * k_ * k_ / 2073600)
                        print(f"the denoiser takes {s_:.2f} s a frame on the {'graphics card' if dev_ == 'gpu' else 'processor'}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"denoiser not timed: {e}", flush=True)
        say("STAGE", f"Cycles on {device}")
        r.use_motion_blur = shot["motion_blur"]
        r.motion_blur_shutter = shutter_frames(shot)
        if shot.get("shutter_s"):
            photo_motion_steps(scene, shot)
    else:
        engines = {e.identifier for e in r.bl_rna.properties["engine"].enum_items}
        r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
        # EEVEE's sun reads hotter than Cycles' (less light scattered back
        # into the shadows), so it gets a dimmer sun
        sun_data.energy *= float(os.environ.get("LMU_EEVEE_SUN", "0.65"))
        ee = scene.eevee
        ee.taa_render_samples = shot["samples"]

        def opt(obj, **kw):
            for k, v in kw.items():
                if hasattr(obj, k):
                    try:
                        setattr(obj, k, v)
                    except (TypeError, AttributeError):
                        pass

        if hasattr(ee, "use_raytracing"):
            # EEVEE Next (Blender 4.2+): ray-traced reflections + GI
            opt(ee, use_raytracing=True, ray_tracing_method="SCREEN", use_shadows=True,
                shadow_ray_count=2, shadow_step_count=8, use_fast_gi=True,
                fast_gi_method="GLOBAL_ILLUMINATION", fast_gi_distance=20.0,
                use_volumetric_shadows=False, shadow_resolution_scale=1.0,
                # leave GPU memory for the spray volumes on an 8 GB card
                shadow_pool_size="512" if scene.get("lmu_spray") else "1024")
            if hasattr(ee, "ray_tracing_options"):
                opt(ee.ray_tracing_options, resolution_scale="1", use_denoise=True,
                    screen_trace_quality=0.5, trace_max_roughness=0.6)
            say("STAGE", "EEVEE (ray traced)")
        else:
            opt(ee, use_gtao=True, gtao_distance=1.5, use_bloom=True, bloom_intensity=0.03,
                use_ssr=True, use_ssr_refraction=True, use_soft_shadows=True, shadow_cascade_size="4096")
        sh = shutter_frames(shot)
        # (its blur goes in straight lines: with few steps a turning wheel is smeared into a disc of glass)
        steps = min(16, max(8, math.ceil(sh))) if sh > .12 else 3
        opt(ee, use_motion_blur=shot["motion_blur"], motion_blur_shutter=sh, motion_blur_steps=steps)
        opt(r, use_motion_blur=shot["motion_blur"], motion_blur_shutter=sh)
    if shot.get("shutter_s"):
        opt2 = getattr(r, "motion_blur_position", None)
        if opt2 is not None:
            r.motion_blur_position = "CENTER"
        say("STAGE", f"shutter 1/{1 / shot['shutter_s']:.0f} s ({shutter_frames(shot):.1f} frames at {shot['fps']} fps)")
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.film_transparent = False


def shutter_frames(shot):
    """Motion blur shutter in frames: half a frame for video, or the photo's
    shutter speed (the export picks the frame rate so it spans several frames)."""
    sh = shot.get("shutter_s")
    if sh:
        return float(sh) * shot["fps"]
    if shot.get("shutter_frac") is not None:
        # the studio's motion blur slider (share of a frame the shutter is open)
        return nose_shutter(shot, max(0.01, float(shot["shutter_frac"])))
    if shot.get("look") == "iphone" and float(shot.get("sun_elevation", 30.0)) > 5.0:
        # a phone in daylight picks a fast shutter: crisp frames, little blur
        return float(os.environ.get("LMU_PHONE_SHUTTER", "0.12"))
    return nose_shutter(shot, 0.5)


def nose_shutter(shot, usual):
    """An action camera in the grille at night leaves its shutter open (nose_cam.py)."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import nose_cam
        return nose_cam.shutter(shot, usual)
    except Exception as e:  # noqa: BLE001
        print(f"nose camera shutter failed: {e}", flush=True)
        return usual


def photo_motion_steps(scene, shot):
    """Cycles samples an object's motion at 2^(n-1)+1 points across the shutter;
    give animated objects enough that curved paths and spinning wheels blur
    along their arc instead of a straight smear."""
    frames = shutter_frames(shot)
    n = max(1, min(7, math.ceil(math.log2(max(frames, 1.0))) + 1))
    moved = 0
    for ob in scene.objects:
        c = getattr(ob, "cycles", None)
        if c is None:
            continue
        animated = ob.animation_data is not None or (ob.parent is not None and ob.parent.animation_data is not None)
        if animated and hasattr(c, "motion_steps"):
            c.motion_steps = n
            moved += 1
    print(f"shutter: {frames:.1f} frames, motion steps {n} on {moved} objects", flush=True)


NEAR_TEX = 6.0          # m: textures of things this close to the camera (the car it rides on) skip the global cap
# ...up to this size (full 2048 px pushed an 8 GB card into system memory: 26 s a frame instead of ~10)
NEAR_TEX_CAP = int(os.environ.get("LMU_NEAR_TEX_CAP", "1024"))
NEAR_TEX_DIST = {}      # image name -> closest approach to the camera (shrink_far_textures)


def _near_tex(im):
    return NEAR_TEX_DIST.get(im.name, 1e9) < NEAR_TEX


_TEX_SIZE = {}


def tex_info(im):
    """(w, h, float?) of an image from its file's header. im.size and
    im.is_float decode the whole picture into RAM and keep it: with 1400
    textures that was 20+ GB."""
    if im.source != "FILE" or im.is_dirty:
        return im.size[0], im.size[1], im.is_float
    key = (im.name, im.filepath_raw, bool(im.packed_file))
    if key in _TEX_SIZE:
        return _TEX_SIZE[key]
    head = b""
    try:
        if im.packed_file:
            head = im.packed_file.data[:32]
        else:
            with open(bpy.path.abspath(im.filepath_raw), "rb") as fh:
                head = fh.read(32)
    except OSError:
        pass
    if head[:4] == b"\x89PNG":
        r = (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"), head[24] == 16)
    else:
        r = (im.size[0], im.size[1], im.is_float)
        im.buffers_free()
    _TEX_SIZE[key] = r
    return r


def tex_size(im):
    return tex_info(im)[:2]


TEX_DIR = os.path.expanduser(os.environ.get("LMU_TEX_DIR", "~/.cache/lmu-replay-studio/textures"))


def image_to_file(im, limit=0):
    """Point an image at a file of its own (at most `limit` px, 0 = full size)
    instead of a copy packed in the .blend. Cycles reads files itself: grey
    maps take a quarter of the card's memory a Blender-held copy does, and
    only files can be streamed by the texture cache. False when it can't be
    (generated or edited images, sequences, odd formats)."""
    import hashlib
    import OpenImageIO as oiio
    if im.source != "FILE" or im.is_dirty or tex_info(im)[2]:
        return False
    src = bpy.path.abspath(im.filepath_raw)
    if im.packed_file:
        data = im.packed_file.data
        ext = ".jpg" if data[:2] == b"\xff\xd8" else ".png" if data[:4] == b"\x89PNG" else None
        if ext is None:
            return False
        key = hashlib.sha1(data).hexdigest()[:20]
    elif os.path.isfile(src):
        st = os.stat(src)
        key = hashlib.sha1(f"{os.path.abspath(src)} {st.st_size} {st.st_mtime_ns}".encode()).hexdigest()[:20]
        data, ext = None, os.path.splitext(src)[1].lower()
    else:
        return False
    stem = re.sub(r"[^\w.-]", "_", os.path.splitext(os.path.basename(im.filepath_raw.replace("\\", "/")) or im.name)[0])
    mask = im.alpha_mode in ("CHANNEL_PACKED", "NONE")            # its alpha is a mask: the colour stays where it's 0
    d = os.path.join(TEX_DIR, f"{key}_{limit}" + ("m" if mask and limit else ""))
    os.makedirs(d, exist_ok=True)
    if data is not None:
        full = os.path.join(TEX_DIR, f"{key}_0", stem + ext)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if not os.path.exists(full):
            with open(full + ".tmp", "wb") as fh:
                fh.write(data)
            os.replace(full + ".tmp", full)
        src = full
    if not limit:
        dst = src
    else:
        dst = os.path.join(d, stem + ".png")
        if not os.path.exists(dst):
            how = oiio.ImageSpec()
            if mask:
                how.attribute("oiio:UnassociatedAlpha", 1)
            buf = oiio.ImageBuf(src, 0, 0, how)
            sp = buf.spec()
            k = limit / max(sp.width, sp.height, 1)
            if buf.has_error or sp.width == 0:
                return False
            if k < 1.0:
                buf = oiio.ImageBufAlgo.resize(buf, roi=oiio.ROI(0, max(1, int(sp.width * k)), 0, max(1, int(sp.height * k)),
                                                                 0, 1, 0, sp.nchannels))
            buf.set_write_format(oiio.UINT8)
            if mask:
                buf.specmod().attribute("oiio:UnassociatedAlpha", 1)
            if not buf.write(dst + ".tmp.png"):
                return False
            os.replace(dst + ".tmp.png", dst)
    im.filepath_raw = dst
    if im.packed_file:
        im.unpack(method="REMOVE")
    im.reload()
    im.buffers_free()
    return True


def shrink_image(im, limit):
    """Bring an image down to `limit` px: as a small file when possible (see
    image_to_file), else in Blender's memory."""
    try:
        if image_to_file(im, limit):
            return True
    except Exception as e:  # noqa: BLE001
        print(f"texture file {im.name}: {e}", flush=True)
    w, h = im.size
    k = limit / max(w, h)
    im.scale(max(1, int(w * k)), max(1, int(h * k)))
    return True


def stream_liveries(scene):
    """Liveries at full size through Cycles' texture cache: only the tiles a
    frame shows, at the sharpness it shows them, are on the card (a full grid
    takes ~0.1 GB instead of ~2). The cap for everything else is done with
    small files, not Cycles' texture limit: that blurs cached textures too."""
    r = scene.render
    if os.environ.get("LMU_LIVERY_STREAM", "1") == "0" or not hasattr(r, "use_texture_cache"):
        return
    n = 0
    for name in livery_images():
        try:
            n += image_to_file(bpy.data.images[name], 0)
        except Exception as e:  # noqa: BLE001
            print(f"livery {name}: {e}", flush=True)
    d = os.path.join(os.path.dirname(TEX_DIR), "tx")
    os.makedirs(d, exist_ok=True)
    bpy.context.preferences.filepaths.texture_cache_directory = d
    r.use_texture_cache = r.use_auto_generate_texture_cache = True
    r.use_simplify = False
    print(f"liveries: {n} streamed at full size", flush=True)


def shrink_far_textures(cam_points, frames_n):
    """Downscale each image to what its nearest user can show: closest
    approach to the camera <25 m -> 2048, <120 m -> 1024, <500 m -> 512,
    else 256. Animated objects (cars) use their per-frame positions."""
    import numpy as _np
    cams = _np.array([tuple(p) for p in cam_points], dtype=_np.float64)
    best = {}
    near_med = {}
    scene = bpy.context.scene
    sample_frames = list(range(1, frames_n + 1, max(1, frames_n // 12))) or [1]
    car_pos = {}
    for f in sample_frames:
        scene.frame_set(f)
        for o in bpy.data.objects:
            if o.name.startswith("car_") and o.parent is None:
                car_pos.setdefault(o.name, []).append((f, tuple(o.matrix_world.translation)))
    scene.frame_set(1)

    def root_of(o):
        while o.parent is not None:
            o = o.parent
        return o

    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        r = root_of(o)
        if r.name in car_pos:
            ds = [_np.linalg.norm(cams[min(f - 1, len(cams) - 1)] - _np.array(p)) for f, p in car_pos[r.name]]
            d = min(ds)
            # "right at the camera" means for most of the shot (the car it rides on),
            # not a car that passes close by once
            med = float(_np.median(ds))
            for slot in o.material_slots:
                m = slot.material
                if m and m.node_tree:
                    for n in m.node_tree.nodes:
                        if n.type == "TEX_IMAGE" and n.image:
                            near_med[n.image.name] = min(near_med.get(n.image.name, 1e9), med)
        else:
            bb = _np.array([tuple(o.matrix_world @ Vector(c)) for c in o.bound_box])
            lo, hi = bb.min(0), bb.max(0)
            # distance from each camera point to the object's box
            d = float(_np.min(_np.linalg.norm(_np.maximum(0, _np.maximum(lo - cams, cams - hi)), axis=1)))
        for slot in o.material_slots:
            m = slot.material
            if m and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        best[n.image.name] = min(best.get(n.image.name, 1e9), d)
    NEAR_TEX_DIST.clear()
    NEAR_TEX_DIST.update(near_med)
    shrunk = 0
    paint = livery_images()
    tight = bool(scene.get("lmu_spray")) and os.environ.get("LMU_TEX_TIGHT", "0") == "1"
    for name, d in best.items():
        im = bpy.data.images.get(name)
        if im is None or name in paint or 0 in tex_size(im):
            continue
        cap = 2048 if d < 25 else 1024 if d < 120 else 512 if d < 500 else 256
        if tight and d >= 25:
            cap //= 2  # spray volumes need GPU memory too (8 GB card ran full)
        w, h = tex_size(im)
        if max(w, h) > cap:
            try:
                shrink_image(im, cap)
                shrunk += 1
            except Exception:  # noqa: BLE001
                pass
    print(f"textures shrunk by distance: {shrunk} of {len(best)}", flush=True)


ROAD_TEX = re.compile(r"^(track_|curb|kerb|road|rumble|asphalt|tarmac|pitlane_road|groove)", re.I)


def tex_full_exceeds(budget):
    """The scene's textures at full size plus geometry don't fit `budget`."""
    tex, geo, _n, _t = estimate_vram(1 << 15)
    return tex + geo >= budget


def livery_images():
    """Names of the cars' paint textures (body and number / sponsor decals,
    colour only: their AO and finish maps can be small, nobody reads those)."""
    out = set()
    for m in bpy.data.materials:
        if not m.users or not m.node_tree or not re.match(r"(DASHLIVE_)?WC(CARBODY|EXTRA\d)", m.name, re.I):
            continue
        bs = principled(m)
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.colorspace_settings.name != "Non-Color" and \
                    not re.search(r"__(ao|normal|rough|metal|orm)|finish", n.image.name, re.I):
                out.add(n.image.name)
    return out


def cap_textures(limit):
    """Downscale every image bigger than `limit` px, except the road / kerb
    surfaces, what's right at the camera and the liveries (streamed, see
    stream_liveries). Returns (shrunk, kept)."""
    shrunk = kept = 0
    paint = livery_images()
    for im in bpy.data.images:
        w, h = tex_size(im)
        if max(w, h) <= limit or w * h == 0 or im.name in paint:
            continue
        if ROAD_TEX.match(im.name) or ROAD_TEX.match(os.path.basename(im.filepath or "")):
            kept += 1       # road / kerb surfaces stay sharp
            continue
        lim = max(limit, NEAR_TEX_CAP) if _near_tex(im) else limit      # the car the camera rides on: sharper
        if max(w, h) <= lim:
            kept += 1
            continue
        try:
            shrink_image(im, lim)
            shrunk += 1
        except Exception:  # noqa: BLE001
            pass
    return shrunk, kept


def vram_total_free():
    """(total, free) bytes of the AMD card's VRAM, from sysfs; None if unknown."""
    import glob as _g
    for d in _g.glob("/sys/class/drm/card*/device"):
        try:
            tot = int(open(d + "/mem_info_vram_total").read())
            used = int(open(d + "/mem_info_vram_used").read())
            if tot > 1 << 30:
                return tot, tot - used
        except OSError:
            continue
    return None


def cull_far_objects(cam_points, keep_within=None):
    """Remove track meshes far from the whole camera path (they'd be a few
    pixels at most), except big ones (terrain, mountains) which stay."""
    import mathutils
    if not cam_points:
        return 0
    if keep_within is None:
        keep_within = float(os.environ.get("LMU_CULL_DIST", "1500"))
    removed = 0
    pts = [Vector(p) for p in cam_points[:: max(1, len(cam_points) // 50)]]
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name.startswith("car_") or not o.visible_get() and o.hide_render:
            continue
        if any(c.name in ("cars", "templates") for c in o.users_collection):
            continue
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        lo = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
        hi = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
        if (hi - lo).length > 800.0:
            continue
        ctr = (lo + hi) / 2
        rad = (hi - lo).length / 2
        if min((ctr - p).length for p in pts) - rad > keep_within:
            o.hide_render = True
            removed += 1
    return removed


def estimate_vram(limit):
    """Rough Cycles GPU memory for the visible scene: textures (RGBA8 / half
    float, capped at `limit` px) + geometry with BVH."""
    imgs, tris = set(), 0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        me = o.data
        tris += len(me.loops) - 2 * len(me.polygons)
        for slot in o.material_slots:
            m = slot.material
            if m and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type in ("TEX_IMAGE", "TEX_ENVIRONMENT") and n.image:
                        imgs.add(n.image)
    tex = 0
    paint = livery_images()
    for im in imgs:
        w, h = tex_size(im)
        if w * h == 0:
            continue
        lim = max(limit, NEAR_TEX_CAP) if limit and _near_tex(im) else limit
        if im.name in paint:
            lim = 512       # streamed: only what's on screen is on the card
        k = min(1.0, lim / max(w, h)) if lim else 1.0
        bpp = 8 if tex_info(im)[2] else 4
        tex += int(w * k) * int(h * k) * bpp
    geo = tris * 120  # vertices, normals, uvs, BVH nodes
    return tex, geo, len(imgs), tris


DENOISE_TIME = {}       # "gpu" / "cpu" -> seconds for a 1920x1080 picture, timed before this render


def render_on_cpu(shot):
    return bool(shot.get("cycles_cpu") or os.environ.get("LMU_CYCLES_CPU"))


def denoise_on_cpu(shot):
    return bool(shot.get("denoise_cpu")) or os.environ.get("LMU_GPU_DENOISE") == "0"


def fit_to_vram(scene, shot):
    """Pick a texture cap so the scene fits the card; refuse if it can't."""
    cyc = scene.cycles
    info = vram_total_free()
    if info is None:
        return
    total, free = info
    budget = free - 1.2 * 2**30  # leave room for the desktop and Cycles' own buffers
    # the noise filter takes the whole picture at once: ~250 bytes a pixel, 3.5 GB for a 5120x2880 photo (which
    # crashed the card with every tile already rendered)
    px_ = scene.render.resolution_x * scene.render.resolution_y * (scene.render.resolution_percentage / 100) ** 2
    # (measured on the RX 6600: 0.8 GB for 1080x1920)
    filt = max(0.9 * 2**30, 250.0 * px_)
    on_cpu = bool(shot.get("still_frame")) and filt > 1.0 * 2**30
    cam_pts = [cv(c[0:3]) for c in shot["camera"]]
    removed = cull_far_objects(cam_pts)
    if os.environ.get("LMU_TEX_FIT", "1") != "0":
        # every picture as big as this shot can show it (texture_fit.py), none streamed: streaming stopped the card
        # ~200 times a frame, and pictures nobody can see that sharp pushed it into the computer's memory
        say("STAGE", "fitting textures to the shot")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import texture_fit
        for k in range(4):
            _t, geo, _n, tris = estimate_vram(1 << 15)
            # what's left for pictures: the shapes, the ray tracing trees and Cycles' own buffers go first
            n, before, after = texture_fit.fit(scene, shot["frame_count"], max(600.0, float(os.environ.get("LMU_TEX_BUDGET", 0)) or (free - (1.3 if on_cpu else 1.6) * geo - (1.3 if on_cpu else 2.6) * 2**30) / 1e6))
            print(f"textures fitted: {n} shrunk, {before:.0f} -> {after:.0f} MB; geometry ~{geo / 2**30:.1f} GB ({tris / 1e6:.1f} M tris), "
                  f"{free / 2**30:.1f} GB free, far objects hidden {removed}", flush=True)
            if after * 1e6 + geo < budget:
                break
            texture_fit.SHARP *= 0.6
        scene.render.use_simplify = False
        if hasattr(scene.render, "use_texture_cache"):
            scene.render.use_texture_cache = False
        cyc.texture_limit_render = "OFF"
        if hasattr(cyc, "denoising_use_gpu"):
            fits = not on_cpu and after * 1e6 + geo < budget - filt
            cyc.denoising_use_gpu = fits and not denoise_on_cpu(shot)
            if cyc.use_denoising:
                print(f"denoising on the {'graphics card' if cyc.denoising_use_gpu else 'processor' if denoise_on_cpu(shot) else 'processor (it does not fit the card)'}", flush=True)
        say("STAGE", f"fits the GPU ({(after * 1e6 + geo) / 2**30:.1f} GB)")
        return True
    say("STAGE", "fitting textures to the GPU")
    shrink_far_textures(cam_pts, shot["frame_count"])
    for limit in ("2048", "1024", "512", "256"):
        if int(limit) > int(os.environ.get("LMU_TEXTURE_LIMIT", "2048")):
            continue
        tex, geo, n_img, tris = estimate_vram(int(limit))
        print(f"vram estimate @{limit}px: textures {tex / 2**30:.2f} GB ({n_img} images), "
              f"geometry {geo / 2**30:.2f} GB ({tris / 1e6:.1f} M tris); free {free / 2**30:.2f} GB, "
              f"far objects hidden {removed}", flush=True)
        if tex + geo < budget:
            cyc.texture_limit_render = limit
            say("STAGE", f"fits the GPU with {limit} px textures (~{(tex + geo) / 2**30:.1f} GB)")
            if tex + geo > 2.5 * 2**30 and hasattr(cyc, "denoising_use_gpu") and os.environ.get("LMU_GPU_DENOISE") != "1":
                # the denoiser wants ~1.5 GB more than this counts: a two-lap Spa
                # frame that didn't fit took 5 minutes instead of 45 s
                cyc.denoising_use_gpu = False
                print("denoising on the CPU (big scene)", flush=True)
            # Full-size textures when they fit (the user's preference). When the
            # estimate needs a cap, apply it (shrinking by hand keeps the road
            # sharp): skipping it overfilled the card and hung the GPU.
            biggest = max((max(tex_size(im)) for im in bpy.data.images if im.users and 0 not in tex_size(im)), default=0)
            if scene.render.use_simplify or int(limit) < biggest and int(limit) < 2048 or \
                    int(limit) < biggest and tex_full_exceeds(budget):
                scene.render.use_simplify = False
                n, kept = cap_textures(int(limit))
                print(f"textures capped at {limit} px by hand: {n} shrunk, {kept} road/kerb kept full size", flush=True)
            return
    raise RuntimeError(f"scene too big for the GPU ({(tex + geo) / 2**30:.1f} GB needed, "
                       f"{budget / 2**30:.1f} GB free) - close other GPU apps or use EEVEE")


_LAST_STATS = [0.0]


def _render_stats(stats):
    """Blender's live render status ("... | Sample 64/185"): print it (at most
    twice a second) so the studio can show sample progress."""
    now = time.time()
    if stats and now - _LAST_STATS[0] > 0.5 and ("Sample" in stats or "samples" in stats):
        _LAST_STATS[0] = now
        print(stats, flush=True)


if _render_stats not in bpy.app.handlers.render_stats:
    bpy.app.handlers.render_stats.append(_render_stats)


WINDSCREEN_DIRT = float(os.environ.get("LMU_WINDSCREEN_DIRT", "1.0"))


def clear_from_inside(mat):
    """The game's outer windscreen is a grey, ~30 % opaque sheet. Lit as a
    diffuse surface each of its flat triangles catches a low sun differently:
    big triangles over the whole onboard view. From inside, its window area is
    clear glass (the inner layer carries the dirt); banner, frame and stickers
    (nearly opaque in the texture) stay, and so does the view from outside."""
    nt = mat.node_tree
    bs = principled(mat)
    out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.inputs["Surface"].is_linked), None)
    if bs is None or out is None or not bs.inputs["Alpha"].is_linked or nt.nodes.get("lmu_clear_inside"):
        return False
    N, L = nt.nodes.new, nt.links.new
    solid = N("ShaderNodeMapRange")
    solid.interpolation_type = "SMOOTHSTEP"
    solid.inputs["From Min"].default_value = 0.6
    solid.inputs["From Max"].default_value = 0.85
    solid.inputs["To Min"].default_value = 1.0
    solid.inputs["To Max"].default_value = 0.0
    L(bs.inputs["Alpha"].links[0].from_socket, solid.inputs["Value"])
    geo = N("ShaderNodeNewGeometry")
    fac = N("ShaderNodeMath")
    fac.operation = "MULTIPLY"
    L(geo.outputs["Backfacing"], fac.inputs[0])
    L(solid.outputs[0], fac.inputs[1])
    tr = N("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.93, 0.95, 0.94, 1.0)     # laminated glass: a slight green-grey tint
    # the dash, the tub's stickers and the side windows mirrored in the raked glass: 4 % straight on, much more at a
    # flat angle (seen in real onboards; LMU_GLASS_VEIL scales it)
    veil = float(os.environ.get("LMU_GLASS_VEIL", "1"))
    if veil > 0:
        gl, lw, pw, ad, gm = N("ShaderNodeBsdfGlossy"), N("ShaderNodeLayerWeight"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMixShader")
        gl.inputs["Roughness"].default_value = 0.02
        lw.inputs["Blend"].default_value = 0.5                     # Facing = 1 - cos
        pw.operation, ad.operation = "POWER", "MULTIPLY_ADD"
        pw.inputs[1].default_value = 5.0
        ad.inputs[1].default_value, ad.inputs[2].default_value = 0.9 * veil, 0.045 * veil
        L(lw.outputs["Facing"], pw.inputs[0])
        L(pw.outputs[0], ad.inputs[0])
        L(ad.outputs[0], gm.inputs["Fac"])
        L(tr.outputs[0], gm.inputs[1])
        L(gl.outputs[0], gm.inputs[2])
        tr = gm
    mx = N("ShaderNodeMixShader")
    mx.name = "lmu_clear_inside"
    old = out.inputs["Surface"].links[0].from_socket
    L(fac.outputs[0], mx.inputs["Fac"])
    L(old, mx.inputs[1])
    L(tr.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])
    return True


def clear_from_outside(mat):
    """Windscreens from outside: the window area is glass (clear, with sharp
    reflections), not a rough grey sheet with the onboard dirt on it. Banner,
    frame and stickers stay. The view from inside is left as it is."""
    nt = mat.node_tree
    bs = principled(mat)
    out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.inputs["Surface"].is_linked), None)
    if bs is None or out is None or not bs.inputs["Alpha"].is_linked or nt.nodes.get("lmu_clear_outside"):
        return False
    N, L = nt.nodes.new, nt.links.new
    outer = bool(re.search(r"OUT", mat.name, re.I))
    win = N("ShaderNodeMapRange")
    win.interpolation_type = "SMOOTHSTEP"
    win.inputs["From Min"].default_value, win.inputs["From Max"].default_value = 0.6, 0.85
    win.inputs["To Min"].default_value, win.inputs["To Max"].default_value = 1.0, 0.0
    L(bs.inputs["Alpha"].links[0].from_socket, win.inputs["Value"])
    geo, side, fac = N("ShaderNodeNewGeometry"), N("ShaderNodeMath"), N("ShaderNodeMath")
    # the outer layer faces outwards, the inner one into the cabin
    side.operation, fac.operation = ("SUBTRACT" if outer else "MULTIPLY"), "MULTIPLY"
    side.inputs[0].default_value = side.inputs[1].default_value = 1.0
    L(geo.outputs["Backfacing"], side.inputs[1])
    L(side.outputs[0], fac.inputs[0])
    L(win.outputs[0], fac.inputs[1])
    tr = N("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.86, 0.9, 0.88, 1.0) if outer else (1.0, 1.0, 1.0, 1.0)
    glass = tr
    if outer:
        gl, fr, glass = N("ShaderNodeBsdfGlossy"), N("ShaderNodeFresnel"), N("ShaderNodeMixShader")
        gl.inputs["Roughness"].default_value = 0.03
        fr.inputs["IOR"].default_value = 1.5
        L(fr.outputs[0], glass.inputs["Fac"])
        L(tr.outputs[0], glass.inputs[1])
        L(gl.outputs[0], glass.inputs[2])
    mx = N("ShaderNodeMixShader")
    mx.name = "lmu_clear_outside"
    L(fac.outputs[0], mx.inputs["Fac"])
    L(out.inputs["Surface"].links[0].from_socket, mx.inputs[1])
    L(glass.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])
    return True


def clear_windscreens():
    n = sum(clear_from_outside(m) for m in bpy.data.materials
            if m.users and m.use_nodes and re.search(r"WIND(SHIELD|SCREEN)_?(OUT|IN)(\.\d+)?(_DIRTY)?(\.\d+)?$", m.name, re.I))
    print(f"windscreens clear from outside: {n}", flush=True)


def part_glass(root):
    """The game's inner and outer windscreen lie in exactly the same place. A ray that meets two surfaces at one distance
    sees one of them and steps past the other, which one changing from frame to frame: the dirt on the inner pane came and
    went. The outer pane goes 3 mm out, as thick as the real glass."""
    n = 0
    for o in descendants(root):
        me = getattr(o, "data", None)
        if o.type != "MESH" or me.shape_keys or me.get("lmu_parted"):
            continue
        outer = [i for i, sl in enumerate(o.material_slots) if sl.material and re.search(r"WIND(SHIELD|SCREEN|OW)S?_?OUT", sl.material.name, re.I)]
        if not outer:
            continue
        mi = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", mi)
        ls, lt = np.empty(len(mi), np.int32), np.empty(len(mi), np.int32)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        face = np.repeat(np.arange(len(mi)), lt)[np.argsort(np.argsort(np.concatenate([np.arange(a, a + b) for a, b in zip(ls, lt)])))]
        on = np.isin(mi[face], outer)
        v = np.setdiff1d(lv[on], lv[~on])
        co, no = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", co)
        me.vertices.foreach_get("normal", no)
        co, no = co.reshape(-1, 3), no.reshape(-1, 3)
        co[v] += no[v] * (0.003 / max(1e-6, max(o.matrix_world.to_scale())))
        me.vertices.foreach_set("co", co.ravel())
        me.update()
        me["lmu_parted"] = True
        n += 1
    return n


def dirty_windscreen(root):
    """A raced windscreen (onboard reference footage): bug splats, fine
    specks, faint smears and a light film. Only on the car the camera rides
    in (its outer windscreen material gets a per-object copy)."""
    if WINDSCREEN_DIRT <= 0:
        return 0
    # both glass surfaces: from the cockpit the outer one is a culled back
    # face, so the inner one is what the onboard camera looks through
    pat = re.compile(r"WINDSHIELD_?(OUT|IN)\b|WINDSCREEN_?(OUT|IN)\b", re.I)
    made, n = {}, 0
    for o in descendants(root):
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if not m or not m.node_tree or not pat.search(m.name):
                continue
            if m.name not in made:
                c = m.copy()
                c.name = m.name + "_DIRTY"
                nt = c.node_tree
                out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.is_active_output), None) \
                    or next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL"), None)
                if out is None or not out.inputs["Surface"].is_linked:
                    continue
                orig = out.inputs["Surface"].links[0].from_socket
                N = nt.nodes.new
                L = nt.links.new
                tc = N("ShaderNodeTexCoord")
                # splats: sparse round-ish Voronoi cells with ragged edges
                warp = N("ShaderNodeTexNoise"); warp.inputs["Scale"].default_value = 60.0
                mix_v = N("ShaderNodeVectorMath"); mix_v.operation = "MULTIPLY_ADD"
                mix_v.inputs[1].default_value = (0.012, 0.012, 0.012)
                L(warp.outputs["Color"], mix_v.inputs[0]); L(tc.outputs["Object"], mix_v.inputs[2])
                L(tc.outputs["Object"], warp.inputs["Vector"])
                vor = N("ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = 22.0
                L(mix_v.outputs[0], vor.inputs["Vector"])
                spot = N("ShaderNodeMapRange")
                spot.inputs["From Min"].default_value = 0.07; spot.inputs["From Max"].default_value = 0.27
                spot.inputs["To Min"].default_value = 1.0; spot.inputs["To Max"].default_value = 0.0
                L(vor.outputs["Distance"], spot.inputs["Value"])
                sel = N("ShaderNodeSeparateColor"); L(vor.outputs["Color"], sel.inputs[0])
                few = N("ShaderNodeMath"); few.operation = "GREATER_THAN"; few.inputs[1].default_value = 0.74
                L(sel.outputs[0], few.inputs[0])
                splat = N("ShaderNodeMath"); splat.operation = "MULTIPLY"
                L(spot.outputs[0], splat.inputs[0]); L(few.outputs[0], splat.inputs[1])
                # fine specks
                sp = N("ShaderNodeTexNoise"); sp.inputs["Scale"].default_value = 320.0; sp.inputs["Detail"].default_value = 1.0
                L(tc.outputs["Object"], sp.inputs["Vector"])
                spm = N("ShaderNodeMapRange")
                spm.inputs["From Min"].default_value = 0.71; spm.inputs["From Max"].default_value = 0.77
                spm.inputs["To Max"].default_value = 0.4
                L(sp.outputs["Fac"], spm.inputs["Value"])
                # faint smears, stretched up the screen (airflow / wiper)
                sm_v = N("ShaderNodeMapping"); sm_v.inputs["Scale"].default_value = (1.0, 0.25, 1.0)
                L(tc.outputs["Object"], sm_v.inputs["Vector"])
                sm = N("ShaderNodeTexNoise"); sm.inputs["Scale"].default_value = 7.0; sm.inputs["Detail"].default_value = 4.0
                L(sm_v.outputs[0], sm.inputs["Vector"])
                smm = N("ShaderNodeMapRange")
                smm.inputs["From Min"].default_value = 0.5; smm.inputs["From Max"].default_value = 0.72
                smm.inputs["To Max"].default_value = 0.22
                L(sm.outputs["Fac"], smm.inputs["Value"])
                a1 = N("ShaderNodeMath"); a1.operation = "MAXIMUM"; L(splat.outputs[0], a1.inputs[0]); L(spm.outputs[0], a1.inputs[1])
                a2 = N("ShaderNodeMath"); a2.operation = "MAXIMUM"; L(a1.outputs[0], a2.inputs[0]); L(smm.outputs[0], a2.inputs[1])
                # dirt builds up low on the screen (bugs, spray), less up top
                sz = N("ShaderNodeSeparateXYZ"); L(tc.outputs["Object"], sz.inputs[0])
                low = N("ShaderNodeMapRange")
                low.inputs["From Min"].default_value = 0.65; low.inputs["From Max"].default_value = 1.0
                low.inputs["To Min"].default_value = 1.0; low.inputs["To Max"].default_value = 0.3
                L(sz.outputs["Z"], low.inputs["Value"])
                lowd = N("ShaderNodeMath"); lowd.operation = "MULTIPLY"
                L(a2.outputs[0], lowd.inputs[0]); L(low.outputs[0], lowd.inputs[1])
                film = N("ShaderNodeMath"); film.operation = "ADD"; film.inputs[1].default_value = 0.035
                L(lowd.outputs[0], film.inputs[0])
                amt = N("ShaderNodeMath"); amt.operation = "MULTIPLY"; amt.use_clamp = True
                amt.inputs[1].default_value = 0.85 * WINDSCREEN_DIRT
                L(film.outputs[0], amt.inputs[0])
                dirt = N("ShaderNodeBsdfPrincipled")
                dirt.inputs["Base Color"].default_value = (0.2, 0.17, 0.12, 1.0)
                dirt.inputs["Roughness"].default_value = 0.85
                mx = N("ShaderNodeMixShader")
                L(amt.outputs[0], mx.inputs["Fac"]); L(orig, mx.inputs[1]); L(dirt.outputs[0], mx.inputs[2])
                L(mx.outputs[0], out.inputs["Surface"])
                if re.search(r"OUT\b", base_name(m.name), re.I):
                    clear_from_inside(c)
                made[m.name] = c
            slot.link = "OBJECT"
            slot.material = made[m.name]
            n += 1
    if n:
        print(f"windscreen dirt: {n} slot(s) ({', '.join(made)}), {part_glass(root)} outer pane(s) moved off the inner one", flush=True)
    return n


def spray_alive(scene, shot, out, previewing):
    """True unless a spray volume is clearly in view and yet doesn't render."""
    sprays = [o for o in scene.objects if o.name.startswith("spray_")]
    if not sprays:
        return True
    still = shot.get("still_frame") or scene.frame_start
    scene.frame_set(still)
    cam = scene.camera
    inv = cam.matrix_world.inverted()
    in_view = False
    for o in sprays:
        p = inv @ o.matrix_world.translation
        if -60.0 < p.z < -1.0 and abs(p.x) < -p.z * 1.2 + 3 and abs(p.y) < -p.z * 0.8 + 3:
            in_view = True
            break
    if not in_view:
        return True
    rr = scene.render
    keep = (rr.resolution_percentage, scene.eevee.taa_render_samples, rr.filepath, rr.use_compositing)
    imgs = []
    try:
        # full size: the volumes failed only at full resolution (GPU memory)
        scene.eevee.taa_render_samples = 1
        rr.use_compositing = False
        previewing[0] = True
        say("STAGE", "checking spray")
        for k, hide in enumerate((False, True)):
            for o in sprays:
                o.hide_render = hide
            path = os.path.join(out, f"spray_check_{k}.png")
            rr.filepath = path
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(path)
            imgs.append(np.array(im.pixels[:], dtype=np.float32))
            bpy.data.images.remove(im)
    except Exception as e:  # noqa: BLE001
        print(f"spray check failed: {e}", flush=True)
        return True
    finally:
        for o in sprays:
            o.hide_render = False
        previewing[0] = False
        rr.resolution_percentage, scene.eevee.taa_render_samples, rr.filepath, rr.use_compositing = keep
        say("STAGE", "rendering")
    diff = float(np.abs(imgs[0] - imgs[1]).mean()) if len(imgs) == 2 else 1.0
    print(f"spray check: in view, difference {diff:.5f}", flush=True)
    return diff > 0.0015


def add_fan_fence(scene, shot):
    """Fan camera: a chain-link catch fence ~2.2 m in front of each spot the
    camera stands at, facing the track (fixed in the world, so the camera
    pans behind it). Shallow focus turns it into a soft foreground layer."""
    cf = shot["camera"]
    spots, start = [], 0
    for i in range(1, len(cf) + 1):
        if i == len(cf) or (Vector(cf[i][0:3]) - Vector(cf[start][0:3])).length > 0.05:
            spots.append((start, i - 1))
            start = i
    mat = bpy.data.materials.new("catch_fence")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sep.inputs[0])
    wires = []
    for sign in (1.0, -1.0):
        m1 = N("ShaderNodeMath"); m1.operation = "MULTIPLY_ADD"; m1.inputs[1].default_value = sign
        L(sep.outputs["Z"], m1.inputs[0]); L(sep.outputs["X"], m1.inputs[2])
        d = N("ShaderNodeMath"); d.operation = "DIVIDE"; d.inputs[1].default_value = 0.055
        L(m1.outputs[0], d.inputs[0])
        f = N("ShaderNodeMath"); f.operation = "FRACT"; L(d.outputs[0], f.inputs[0])
        w = N("ShaderNodeMath"); w.operation = "LESS_THAN"; w.inputs[1].default_value = 0.09
        L(f.outputs[0], w.inputs[0])
        wires.append(w)
    mx = N("ShaderNodeMath"); mx.operation = "MAXIMUM"
    L(wires[0].outputs[0], mx.inputs[0]); L(wires[1].outputs[0], mx.inputs[1])
    metal = N("ShaderNodeBsdfPrincipled")
    metal.inputs["Base Color"].default_value = (0.07, 0.09, 0.08, 1.0)
    metal.inputs["Metallic"].default_value = 0.6
    metal.inputs["Roughness"].default_value = 0.45
    clear = N("ShaderNodeBsdfTransparent")
    mix = N("ShaderNodeMixShader")
    L(mx.outputs[0], mix.inputs["Fac"]); L(clear.outputs[0], mix.inputs[1]); L(metal.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs["Surface"])
    set_blend(mat, "CLIP")  # writes depth, so depth of field blurs it
    made = 0
    # one plane shared by every panel. (bpy.ops.mesh.primitive_plane_add updates the
    # whole scene each time: ~1 s a panel with a forest in it, 2 h on a two-lap shot)
    me = bpy.data.meshes.new("catch_fence")
    me.from_pydata([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    for a, b in spots:
        c = cf[(a + b) // 2]
        pos = cv(c[0:3])
        fwd = cam_q(c[3:7]) @ Vector((0, 0, -1))
        fwd.z = 0
        if fwd.length < 1e-3:
            continue
        fwd.normalize()
        pl = bpy.data.objects.new(f"catch_fence_{made}", me)
        scene.collection.objects.link(pl)
        pl.scale = (26.0, 3.6, 1.0)
        pl.location = pos + fwd * 2.2 + Vector((0, 0, 0.3))
        # plane's normal (local z) faces the camera, local y up
        pl.rotation_euler = (-fwd).to_track_quat("Z", "Y").to_euler()
        pl.visible_shadow = False
        made += 1
    print(f"fan camera: catch fence at {made} spot(s)", flush=True)


CAR_ROOTS = []
MIRROR_HOST = [None]
MIRROR_RANGE = [None]
SHOT_MIRRORS = [None]   # shot["mirrors"]: off | eevee | cycles | viewport   # (first, last) frame the camera rides in the host car
MIRROR_RES = (1280, 128)   # LMU's mirror target is one wide (~10:1) rear view


def render_mirrors(scene, out, still):
    """LMU's mirrors and rear-view screen show one wide rear view rendered
    from the driver's eye with the own car left out; each mirror samples its
    own strip of it (centre u 0.43-0.58, sides 0.36-0.46 / 0.54-0.64). Same
    here: a low-res pre-pass renders that view per frame, then every MIRROR
    material of the camera's car shows it (flipped, like a mirror)."""
    host = MIRROR_HOST[0]
    if host is None:
        return
    mode = str(SHOT_MIRRORS[0] or "eevee").lower()
    if mode == "off":
        print("mirrors: off", flush=True)
        return
    if scene.render.engine == "CYCLES" and mode in ("eevee", "viewport") and not os.environ.get("LMU_MIRRORS_GL"):
        # EEVEE / Workbench (OpenGL) inside a Cycles (HIP) render, with the
        # studio also drawing on the card, hung the RX 6600 and took the
        # desktop down (Dec 7, 22:33): render the mirrors with Cycles too
        print(f"mirrors: {mode} requested, using Cycles (no OpenGL next to HIP)", flush=True)
        mode = "cycles"
    root, car = host
    objs = [o for o in descendants(root)]
    mats = {}
    for o in objs:
        for sl in getattr(o, "material_slots", []):
            m = sl.material
            if m and base_name(m.name).upper() == "MIRROR":
                mats[m.name] = m
    if not mats:
        return
    say("STAGE", "rendering mirrors")
    bpy.context.view_layer.update()
    # the car's extent behind the driver (root space: +Y is towards the rear)
    inv = root.matrix_world.inverted()
    ymax = -1e9
    for o in objs:
        if o.type == "MESH" and not o.hide_render:
            m = inv @ o.matrix_world
            for c in o.bound_box:
                ymax = max(ymax, (m @ Vector(c)).y)
    hub = cv(car["hands"]["hub"]) if car.get("hands") else Vector((0.0, -0.4, 0.75))
    eye = hub + Vector((0.0, 0.55, 0.22))
    cd = bpy.data.cameras.new("mirror_cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.angle = math.radians(120.0)
    # everything nearer than the car's tail is the own car: clipped away
    cd.clip_start = max(0.5, ymax - eye.y + 0.08)
    cd.clip_end = 3000.0
    co = bpy.data.objects.new("mirror_cam", cd)
    scene.collection.objects.link(co)
    co.parent = root
    co.location = eye
    co.rotation_euler = (math.radians(88.0), 0.0, 0.0)   # looking back (+Y), level
    r = scene.render
    keep = (scene.camera, r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath,
            r.use_compositing, r.use_motion_blur, r.use_overwrite)
    main_engine = r.engine
    r.engine = {"cycles": "CYCLES", "viewport": "BLENDER_WORKBENCH"}.get(mode, "BLENDER_EEVEE")
    if r.engine == "BLENDER_WORKBENCH":
        sh = scene.display.shading
        sh.light = "STUDIO"
        sh.color_type = "TEXTURE"
        scene.display.render_aa = "OFF"
    print(f"mirrors: {mode} ({r.engine})", flush=True)
    smp = None
    if r.engine == "CYCLES":
        smp = scene.cycles.samples
        scene.cycles.samples = 16
    elif hasattr(scene, "eevee"):
        smp = scene.eevee.taa_render_samples
        scene.eevee.taa_render_samples = 4
    scene.camera = co
    r.resolution_x, r.resolution_y = MIRROR_RES
    r.resolution_percentage = 100
    r.use_compositing = False
    r.use_motion_blur = False
    mdir = os.path.join(out, "mirror")
    os.makedirs(mdir, exist_ok=True)
    try:
        if still:
            scene.frame_set(still)
            r.filepath = os.path.join(mdir, f"m_{still:05d}.png")
            bpy.ops.render.render(write_still=True)
        else:
            r.filepath = os.path.join(mdir, "m_#####")
            r.use_overwrite = False
            # only the frames the camera actually rides in the car (a cut-up
            # video's onboard part); the rest reuse the nearest rendered one
            fs, fe = scene.frame_start, scene.frame_end
            a, b = MIRROR_RANGE[0] or (fs, fe)
            scene.frame_start, scene.frame_end = max(fs, a), min(fe, b)
            total = scene.frame_end - scene.frame_start + 1
            print(f"mirrors: rendering frames {scene.frame_start}-{scene.frame_end} of {fs}-{fe}", flush=True)
            t_m = time.time()
            done = [0]

            def mirror_progress(sc, *_):
                done[0] += 1
                el = time.time() - t_m
                left = el / done[0] * (total - done[0])
                say("STAGE", f"rendering mirrors {done[0]}/{total} (~{int(left // 60)}m {int(left % 60):02d}s left)")
                say("MIRROR", f"{done[0]} {total} {el:.1f}")

            bpy.app.handlers.render_write.append(mirror_progress)
            try:
                bpy.ops.render.render(animation=True)
            finally:
                bpy.app.handlers.render_write.remove(mirror_progress)
                scene.frame_start, scene.frame_end = fs, fe
            import shutil
            have = sorted(int(f[2:7]) for f in os.listdir(mdir) if f.startswith("m_") and f.endswith(".png"))
            if have:
                for f in range(fs, fe + 1):
                    dst = os.path.join(mdir, f"m_{f:05d}.png")
                    if not os.path.exists(dst):
                        near = min(have, key=lambda h: abs(h - f))
                        shutil.copyfile(os.path.join(mdir, f"m_{near:05d}.png"), dst)
    finally:
        (scene.camera, r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath,
         r.use_compositing, r.use_motion_blur, r.use_overwrite) = keep
        mirror_engine, r.engine = r.engine, main_engine
        if smp is not None:
            if mirror_engine == "CYCLES":
                scene.cycles.samples = smp
            else:
                scene.eevee.taa_render_samples = smp
    files = sorted(f for f in os.listdir(mdir) if f.startswith("m_") and f.endswith(".png"))
    if not files:
        return
    img = bpy.data.images.load(os.path.join(mdir, files[0]))
    if not still:
        img.source = "SEQUENCE"
    try:
        px = list(img.pixels[0:4]) if img.size[0] else []
        print(f"mirrors: image {img.size[:]} {img.source} first px {[round(x, 2) for x in px]}", flush=True)
        for o in objs:
            if o.type != "MESH" or not any(sl.material and base_name(sl.material.name).upper() == "MIRROR" for sl in o.material_slots):
                continue
            uvl = o.data.uv_layers
            if uvl:
                us = [d.uv for d in uvl.active.data]
                print(f"mirrors: {o.name} uv layers {[u.name for u in uvl]} active {uvl.active.name} "
                      f"u {min(u.x for u in us):.2f}-{max(u.x for u in us):.2f} v {min(u.y for u in us):.2f}-{max(u.y for u in us):.2f}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"mirrors: debug failed {e}", flush=True)
    for m in mats.values():
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        gl = nt.nodes.new("ShaderNodeBsdfGlossy")
        gl.inputs["Color"].default_value = (0.04, 0.04, 0.04, 1.0)
        gl.inputs["Roughness"].default_value = 0.06
        add = nt.nodes.new("ShaderNodeAddShader")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (1.0, 0.0, 0.0)
        mp.inputs["Scale"].default_value = (-1.0, 1.0, 1.0)   # mirror image
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = img
        tx.extension = "EXTEND"
        if not still:
            iu = tx.image_user
            iu.frame_duration = max(1, scene.frame_end)
            iu.frame_start = 1
            iu.frame_offset = 0
            iu.use_auto_refresh = True
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
        nt.links.new(tx.outputs["Color"], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs[0], add.inputs[0])
        nt.links.new(gl.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out_n.inputs["Surface"])
        set_blend(m, "OPAQUE")
    # the mirror dirt layer (faint alpha-blended specks) and screen overlays
    # (graphics whose texture didn't come through) sit on the same faces and
    # hid the picture: drop them
    clear = bpy.data.materials.new("MIRROR_HIDDEN_LAYER")
    clear.use_nodes = True
    cn = clear.node_tree
    for x in list(cn.nodes):
        cn.nodes.remove(x)
    co_out = cn.nodes.new("ShaderNodeOutputMaterial")
    tr = cn.nodes.new("ShaderNodeBsdfTransparent")
    cn.links.new(tr.outputs[0], co_out.inputs["Surface"])
    set_blend(clear, "BLEND")
    if hasattr(clear, "shadow_method"):
        clear.shadow_method = "NONE"
    dirt = over = 0
    for o in objs:
        slots = list(getattr(o, "material_slots", []))
        has_mirror = any(sl.material and base_name(sl.material.name).upper() == "MIRROR" for sl in slots)
        for sl in slots:
            m = sl.material
            if not m:
                continue
            if has_mirror and "DIRT" in m.name.upper():
                sl.link = "OBJECT"
                sl.material = clear
                dirt += 1
            elif re.search(r"MIRROR_?OVERLAY", m.name, re.I):
                sl.link = "OBJECT"
                sl.material = clear
                over += 1
    for o in objs:
        if o.type == "MESH":
            o.visible_shadow = o.visible_shadow and not all(
                sl.material is clear for sl in o.material_slots if sl.material)
    say("STAGE", "rendering")
    print(f"mirrors: rear view on {len(mats)} material(s), {dirt} dirt / {over} overlay layer(s), clip {cd.clip_start:.2f} m", flush=True)


def jellyfin_sync(out):
    """Link the finished video(s) / photo into ~/Videos/LMU Replay Studio
    (a Jellyfin library). LMU_JELLYFIN=0 turns it off."""
    if os.environ.get("LMU_JELLYFIN") == "0" or os.path.basename(os.path.normpath(out)).startswith("headless_"):
        return
    try:
        r = subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "jellyfin_sync.py"), out],
                           capture_output=True, text=True, timeout=120)
        print(r.stdout.strip() or r.stderr.strip()[-300:], flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"jellyfin sync failed: {e}", flush=True)


def action_curves(act):
    """All fcurves of an action, old style or layered (Blender 4.4+)."""
    if hasattr(act, "fcurves"):
        return list(act.fcurves)
    return [fc for la in act.layers for st in la.strips for cb in st.channelbags for fc in cb.fcurves]


def still_things_no_blur(scene):
    """Object motion blur off on everything that never moves (track, trees,
    grass, buildings). The camera's own blur still smears them; with it on,
    Cycles keeps motion data for ~a million instances and a whole-lap scene
    doesn't fit in 8 GB. LMU_STILL_BLUR=1 leaves it as it was."""
    if os.environ.get("LMU_STILL_BLUR") == "1" or not scene.render.use_motion_blur:
        return
    known = {}

    def moves(ob):
        if ob.name in known:
            return known[ob.name]
        ad = ob.animation_data
        mv = bool(ob.constraints) or bool(ad and (ad.drivers or ad.nla_tracks))
        if not mv and ad and ad.action:
            mv = any(fc.data_path not in ("hide_render", "hide_viewport") for fc in action_curves(ad.action))
        if not mv and ob.data is not None:
            sk = getattr(ob.data, "shape_keys", None)
            mv = bool(sk and sk.animation_data)
        if not mv and ob.parent is not None:
            mv = moves(ob.parent)
        known[ob.name] = mv
        return mv

    off = kept = 0
    for ob in bpy.data.objects:
        if ob.type not in {"MESH", "CURVE", "CURVES", "POINTCLOUD", "EMPTY"}:
            continue
        if ob.name.startswith(("fx_", "car_", "rain", "spray", "lmu_rain", "lmu_spray")) or moves(ob):
            kept += 1
            continue
        ob.cycles.use_motion_blur = False
        off += 1
    print(f"motion blur: off on {off} still objects, kept on {kept}", flush=True)


def rest_materials():
    """Materials whose keyframes hold one value all through the shot (lamps that stay off, discs that stay cold): the value
    stays, the keyframes go. Cycles works out every keyframed material again for every frame."""
    gone = kept = 0
    for m in bpy.data.materials:
        ad = m.node_tree.animation_data if m.node_tree else None
        if not ad or not ad.action or len(ad.drivers) or len(ad.nla_tracks):
            continue
        still = []
        for fc in action_curves(ad.action):
            v = np.empty(2 * len(fc.keyframe_points), np.float32)
            fc.keyframe_points.foreach_get("co", v)
            v = v[1::2]
            still.append((fc, float(v[0]) if len(v) else None, not len(v) or v.max() - v.min() <= 1e-3 * max(1e-6, abs(v).max())))
        if not all(x[2] for x in still):
            kept += 1
            continue
        for fc, v, _ in still:
            if v is None:
                continue
            try:
                head, _dot, prop = fc.data_path.rpartition(".")
                ob = m.node_tree.path_resolve(head) if head else m.node_tree
                cur = getattr(ob, prop)
                if hasattr(cur, "__len__"):
                    cur[fc.array_index] = v
                else:
                    setattr(ob, prop, type(cur)(v))
            except Exception:  # noqa: BLE001
                break
        else:
            m.node_tree.animation_data_clear()
            gone += 1
    print(f"materials: {gone} hold still in this shot (keyframes dropped), {kept} change", flush=True)


def merge_same_images():
    """Cars loaded from separate files bring their own copy of the same
    texture (name.001, ...): use one copy of each on the card."""
    import hashlib
    first, gone, mb = {}, [], 0.0
    for im in bpy.data.images:
        if im.source != "FILE" or im.is_dirty or not im.users or not im.packed_file:
            continue
        # (im.size would decode every texture into RAM: the file data is enough)
        size, data = im.packed_file.size, memoryview(im.packed_file.data)
        h = hashlib.sha1(data[:65536])
        h.update(data[size // 2:size // 2 + 65536])
        h.update(data[-65536:])
        key = (size, h.digest(), im.colorspace_settings.name, im.alpha_mode)
        if key in first:
            im.user_remap(first[key])
            mb += im.packed_file.size / 1e6
            gone.append(im)
        else:
            first[key] = im
    n = len(gone)
    for im in gone:
        bpy.data.images.remove(im)
    print(f"images: {n} duplicates merged ({mb:.0f} MB of files), {len(bpy.data.images)} left", flush=True)


def gpu_crash_restart(e):
    """AMD HIP faults ('Launch failed in HIP queue', 'Illegal address') hit
    about 1 in 6 night Cycles renders on Dec 5, with settings that render
    fine on a retry: the driver, not the scene. Restart Blender (same
    arguments; a video keeps its finished frames) after a pause so the GPU
    can recover, without persistent data, up to LMU_GPU_RETRIES times."""
    msg = str(e)
    if any(k in msg for k in ("BLAS", "TLAS", "hiprt", "HIPRT", "HIP RT")) and os.environ.get("LMU_HIPRT", "1") == "1":
        os.environ["LMU_HIPRT"] = "0"
        say("STAGE", "hardware ray tracing doesn't fit: restarting without it")
        sys.stdout.flush()
        time.sleep(3)
        os.execv(bpy.app.binary_path, [bpy.app.binary_path] + sys.argv[1:])
    if not any(k in msg for k in ("HIP", "Illegal address", "hipErrorIllegal", "Launch failed")):
        return
    # a fault while uploading the scene (hipMemcpyHtoD / alloc) is the card
    # running out of memory, not a driver hiccup: the same settings would
    # crash again, so take the smaller-scene restart instead
    if any(k in msg for k in ("hipMemcpyHtoD", "hipMemAlloc", "out of GPU")):
        oom_restart(msg[:120])
        return
    tries = int(os.environ.get("LMU_GPU_RETRY", "0"))
    if tries >= int(os.environ.get("LMU_GPU_RETRIES", "2")):
        print(f"GPU crashed again after {tries} restarts: giving up", flush=True)
        return
    os.environ["LMU_GPU_RETRY"] = str(tries + 1)
    os.environ["LMU_NO_PERSIST"] = "1"
    say("STAGE", f"GPU driver crashed, restarting Blender (retry {tries + 1})")
    print(f"GPU crash: {msg[:160]} -> restarting (retry {tries + 1})", flush=True)
    sys.stdout.flush()
    time.sleep(10)
    os.execv(bpy.app.binary_path, [bpy.app.binary_path] + sys.argv[1:])


def oom_restart(why):
    """Cycles ran out of GPU memory. It doesn't always say so: an animation
    keeps going and saves black frames. Restart Blender (finished frames are
    kept) with half the texture size, distant scenery dropped and no
    persistent data; give up below 256 px."""
    cur = str(bpy.context.scene.cycles.texture_limit_render)
    cur = int(cur) if cur.isdigit() else 4096
    nxt = cur // 2
    tries = int(os.environ.get("LMU_OOM_RETRY", "0"))
    # geometry is usually what doesn't fit: simplify far cars first
    if not os.environ.get("LMU_FAR_DECIMATE"):
        os.environ["LMU_FAR_DECIMATE"] = "0.25"
        nxt = max(nxt, 256)
    elif nxt < 256 or tries >= 4:
        say("ERROR", f"GPU out of memory even with {cur} px textures ({why}). "
                     "Close the studio while rendering, use fewer cars / EEVEE, or a lower resolution.")
        sys.stdout.flush()
        os._exit(1)
    os.environ["LMU_OOM_RETRY"] = str(tries + 1)
    os.environ["LMU_TEX_SHARP"] = str(round(float(os.environ.get("LMU_TEX_SHARP", "1.3")) * 0.5, 3))
    os.environ["LMU_HIPRT"] = "0"
    os.environ["LMU_TEXTURE_LIMIT"] = str(nxt)
    os.environ["LMU_NO_PERSIST"] = "1"
    os.environ["LMU_CULL_DIST"] = str(int(float(os.environ.get("LMU_CULL_DIST", "1500")) * 0.6))
    say("STAGE", f"GPU out of memory ({why}): restarting with {nxt} px textures")
    print(f"out of GPU memory ({why}) at {cur}px -> restart with {nxt}px", flush=True)
    sys.stdout.flush()
    time.sleep(5)
    os.execv(bpy.app.binary_path, [bpy.app.binary_path] + sys.argv[1:])


def frame_is_black(path):
    """True for an (almost) all-black image: what Cycles saves after running
    out of GPU memory. Checked by the system Python (PIL): loading and
    removing images inside Blender during an animation render crashes it."""
    code = ("import sys\nfrom PIL import Image\n"
            "im = Image.open(sys.argv[1]).convert('RGB')\n"
            "print(max(hi for lo, hi in im.getextrema()))")
    try:
        r = subprocess.run(["python3", "-c", code, path], capture_output=True, text=True, timeout=60)
        # (dither leaves a few 1/255 values)
        return r.returncode == 0 and int(r.stdout.strip() or "255") <= 2
    except Exception:  # noqa: BLE001
        return False

def render_safely(**kw):
    """Render; if the GPU runs out of memory, restart smaller (oom_restart)."""
    scene = bpy.context.scene
    try:
        bpy.ops.render.render(**kw)
    except RuntimeError as e:
        gpu_crash_restart(e)
        if scene.render.engine == "CYCLES" and "memory" in str(e).lower():
            oom_restart(str(e)[:80])
        raise


def main():
    shot_path = sys.argv[sys.argv.index("--") + 1]
    shot = json.load(open(shot_path))
    out = shot["out_dir"]
    SHOT_ENGINE[0] = shot.get("engine")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    global _PROGRESS
    _PROGRESS = open(os.path.join(out, "progress.log"), "a")
    # If the studio goes away, stdout breaks: send Blender's own chatter to a file.
    try:
        fd = os.open(os.path.join(out, "blender_stdout.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
    except OSError:
        pass
    build(shot)
    scene0 = bpy.context.scene
    try:
        merge_same_images()
        rest_materials()
        if scene0.render.engine == "CYCLES":
            still_things_no_blur(scene0)
    except Exception as e:  # noqa: BLE001
        print(f"scene slimming failed: {e}", flush=True)
    if os.environ.get("LMU_NO_FIT"):
        # CPU previews: no GPU to fit, and the resized copies cost RAM
        say("STAGE", "texture fitting skipped (LMU_NO_FIT)")
    elif scene0.render.engine == "CYCLES" and render_on_cpu(shot):
        # the scene stays in the computer's memory; only the noise filter may be on the card
        info = vram_total_free()
        r0 = scene0.render
        need = max(0.9 * 2**30, 250.0 * r0.resolution_x * r0.resolution_y * (r0.resolution_percentage / 100) ** 2)
        if hasattr(scene0.cycles, "denoising_use_gpu"):
            scene0.cycles.denoising_use_gpu = not denoise_on_cpu(shot) and (info is None or info[1] > need + 0.5 * 2**30)
        stream_liveries(scene0)
    elif scene0.render.engine == "CYCLES":
        if not fit_to_vram(scene0, shot):
            stream_liveries(scene0)
    else:
        # EEVEE keeps every texture on the GPU too: same distance-based shrink
        say("STAGE", "fitting textures to the GPU")
        cam_pts = [cv(c[0:3]) for c in shot["camera"]]
        cull_far_objects(cam_pts)
        shrink_far_textures(cam_pts, shot["frame_count"])
    if os.environ.get("LMU_DRY_RUN"):
        say("STAGE", "dry run: stopping before render")
        return

    say("STAGE", "saving scene.blend")
    try:
        rest_scatter(False)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "scene.blend"), compress=False)
        rest_scatter(True)
    except Exception as e:  # noqa: BLE001
        print(f"couldn't save blend: {e}", flush=True)
    if os.environ.get("LMU_BUILD_ONLY"):
        # build the scene now, render it later from scene.blend
        say("STAGE", "scene built and saved: stopping before render (LMU_BUILD_ONLY)")
        sys.stdout.flush()
        os._exit(0)

    scene = bpy.context.scene
    n = shot["frame_count"]
    try:
        SHOT_MIRRORS[0] = os.environ.get("LMU_MIRRORS") or shot.get("mirrors", "eevee")
        render_mirrors(scene, out, shot.get("still_frame"))
    except Exception as e:  # noqa: BLE001
        print(f"mirrors failed: {e}", flush=True)
    say("STAGE", "rendering")
    t0 = time.time()

    previewing = [False]
    eta, clock = None, [t0]
    if not shot.get("still_frame"):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import render_eta
            have = [int(m[1]) for x in (os.listdir(os.path.join(out, "frames")) if os.path.isdir(os.path.join(out, "frames")) else ())
                    if (m := re.match(r"f_(\d+)\.png$", x))]
            eta = render_eta.Eta(shot, have)
            c0, r0 = scene.cycles, scene.render
            mp = r0.resolution_x * r0.resolution_y * (r0.resolution_percentage / 100) ** 2 / 2073600
            cycles0 = r0.engine == "CYCLES"
            filt0 = "off" if not (cycles0 and c0.use_denoising) else "gpu" if getattr(c0, "denoising_use_gpu", False) else "cpu"
            eta.setup(build=t0 - T_START, mp=mp, samples=c0.samples if cycles0 else scene.eevee.taa_render_samples,
                      render="cpu" if cycles0 and c0.device == "CPU" else "gpu", denoise=filt0, den_s=DENOISE_TIME.get(filt0))
        except Exception as e:  # noqa: BLE001
            print(f"no time estimate: {e}", flush=True)

    def on_write(sc, *_):
        if previewing[0]:
            return
        if sc.render.engine == "CYCLES":
            path = sc.render.frame_path(frame=sc.frame_current)
            if os.path.exists(path) and frame_is_black(path):
                os.remove(path)  # so the restart renders it again
                oom_restart(f"black frame {sc.frame_current}")
        if not shot.get("still_frame"):
            now = time.time()
            if eta is None:
                say("FRAME", f"{sc.frame_current} {n} {now - t0:.1f}")
                return
            eta.add(sc.frame_current, now - clock[0])
            clock[0] = now
            say("FRAME", f"{len(eta.done)} {n} {now - t0:.1f}")
            left = eta.left()
            if left is not None:
                say("LEFT", f"{left:.0f}")

    bpy.app.handlers.render_write.append(on_write)
    if scene.render.engine != "CYCLES" and scene.get("lmu_spray") and not os.environ.get("LMU_NO_WARMUP"):
        # EEVEE sometimes renders a whole session without the spray volumes
        # (random, about every other run of the full scene; same scene data;
        # never in small scenes). Check with two tiny renders, spray on / off:
        # if spray is in view but changes nothing, restart Blender (same
        # process, same arguments) and build the scene again.
        if not spray_alive(scene, shot, out, previewing):
            tries = int(os.environ.get("LMU_SPRAY_RETRY", "0"))
            if tries < int(os.environ.get("LMU_SPRAY_RETRIES", "3")):
                print(f"spray volumes didn't load: restarting Blender (retry {tries + 1})", flush=True)
                say("STAGE", "restarting (spray)")
                os.environ["LMU_SPRAY_RETRY"] = str(tries + 1)
                sys.stdout.flush()
                os.execv(bpy.app.binary_path, [bpy.app.binary_path] + sys.argv[1:])
            print("spray volumes still missing after retries", flush=True)
    if shot.get("still_frame"):
        scene.frame_set(shot["still_frame"])
        try:
            dg = bpy.context.evaluated_depsgraph_get()
            cpos = scene.camera.matrix_world.translation
            for o in scene.objects:
                if o.name.startswith("spray_"):
                    oe = o.evaluated_get(dg)
                    nt = o.data.materials[0].node_tree if o.data.materials else None
                    spd = nt.nodes["speed"].outputs[0].default_value if nt and "speed" in nt.nodes else None
                    print(f"spray debug {o.name}: at {tuple(round(v, 1) for v in oe.matrix_world.translation)} "
                          f"car {tuple(round(v, 1) for v in o.parent.matrix_world.translation) if o.parent else None} "
                          f"cam dist {(oe.matrix_world.translation - cpos).length:.1f} speed {spd} "
                          f"visible {oe.visible_get()} hide_render {o.hide_render} "
                          f"mat {o.material_slots[0].material.name if o.material_slots else None} link {o.material_slots[0].link if o.material_slots else None}",
                          flush=True)
            ee = scene.eevee
            vl = bpy.context.view_layer
            print("spray debug eevee:", {k: getattr(ee, k, None) for k in (
                "volumetric_start", "volumetric_end", "volumetric_tile_size", "volumetric_samples",
                "volumetric_sample_distribution", "use_volumetric_shadows", "volumetric_ray_depth",
                "shadow_pool_size", "taa_render_samples")}, "view_layer use_volumes", getattr(vl, "use_volumes", None),
                "vram", vram_total_free(), flush=True)
            for o in scene.objects:
                if o.name.startswith("spray_"):
                    m = o.material_slots[0].material
                    nt = m.node_tree
                    sig = sorted((nd.bl_idname, tuple(round(i.default_value, 3) if isinstance(getattr(i, "default_value", None), float) else 0
                                                      for i in nd.inputs)) for nd in nt.nodes)
                    links = sorted(f"{l.from_node.bl_idname}.{l.from_socket.identifier}>{l.to_node.bl_idname}.{l.to_socket.identifier}" for l in nt.links)
                    outn = [nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL"]
                    print(f"spray debug {o.name} flags cam={o.visible_camera} vol={getattr(o, 'visible_volume_scatter', None)} "
                          f"shadow={o.visible_shadow} display={o.display_type} hide_vp={o.hide_viewport} "
                          f"coll={[c.name for c in o.users_collection]} excl={[lc.exclude for lc in vl.layer_collection.children]} "
                          f"verts={len(o.data.vertices)} scale={tuple(round(v, 2) for v in o.matrix_world.to_scale())} "
                          f"outputs={[(x.name, x.target, x.is_active_output, x.inputs['Volume'].is_linked) for x in outn]} "
                          f"blend={getattr(m, 'surface_render_method', None)} vol_int={getattr(m, 'volume_intersection_method', None)} "
                          f"links={len(links)}", flush=True)
                    with open(os.path.join(shot["out_dir"], f"{o.name}_sig.txt"), "w") as fh:
                        for nd in sorted(nt.nodes, key=lambda z: z.name):
                            vals = []
                            for i in nd.inputs:
                                v = getattr(i, "default_value", None)
                                try:
                                    v = tuple(round(x, 4) for x in v)
                                except TypeError:
                                    v = round(v, 4) if isinstance(v, float) else v
                                vals.append((i.identifier, v, i.is_linked))
                            props = {k: str(getattr(nd, k)) for k in ("operation", "noise_dimensions", "data_type",
                                                                    "interpolation_type", "clamp", "use_clamp", "target")
                                     if hasattr(nd, k)}
                            fh.write(f"{nd.name} {nd.bl_idname} {props} {vals}\n")
                        for l in links:
                            fh.write(l + "\n")
                        ad = nt.animation_data
                        if ad and ad.action:
                            fcs = getattr(ad.action, "fcurves", None)
                            if fcs is None:
                                try:
                                    fcs = ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves
                                except Exception:  # noqa: BLE001
                                    fcs = []
                            for fc in fcs:
                                fh.write(f"fcurve {fc.data_path} {len(fc.keyframe_points)} {round(fc.evaluate(scene.frame_current), 4)}\n")
        except Exception as e:  # noqa: BLE001
            print(f"spray debug failed: {e}", flush=True)
        photo = os.path.join(out, "photo.png")
        # quick low-res preview first, so the studio has something to show
        # while the full photo renders (Cycles keeps the scene loaded)
        if scene.render.engine == "CYCLES" and not os.environ.get("LMU_NO_PREVIEW"):
            try:
                pct, smp = scene.render.resolution_percentage, scene.cycles.samples
                scene.render.resolution_percentage = 25
                scene.cycles.samples = 8
                scene.render.filepath = os.path.join(out, "preview.png")
                say("STAGE", "quick preview")
                previewing[0] = True
                bpy.ops.render.render(write_still=True)
                if DAYLIGHT > 0.5:
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    import meter
                    if meter.tame(scene, []):
                        bpy.data.images["Render Result"].save_render(scene.render.filepath, scene=scene)
                previewing[0] = False
                scene.render.resolution_percentage, scene.cycles.samples = pct, smp
                say("STAGE", "rendering")
            except Exception as e:  # noqa: BLE001
                print(f"preview failed: {e}", flush=True)
        scene.render.filepath = photo
        render_safely(write_still=True)
        if scene.render.engine == "CYCLES" and os.path.exists(photo) and frame_is_black(photo):
            os.remove(photo)
            oom_restart("black photo")
        # debug: render the same still again in this session (missing-spray hunt)
        for k in range(1, int(os.environ.get("LMU_REPEAT", "1"))):
            scene.render.filepath = os.path.join(out, f"photo_r{k}.png")
            render_safely(write_still=True)
            print(f"repeat render {k} done", flush=True)
        scene.render.filepath = photo
        vf, _ = finish_look(shot.get("look", "clean"), shot.get("look_params"))
        if vf and os.path.exists(photo):
            tmp = photo + ".look.png"
            if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", photo, "-vf", vf.replace(":allf=t", ""),
                               tmp]).returncode == 0:
                os.replace(tmp, photo)
        elif not vf and os.path.exists(photo):
            try:
                import trackside
                trackside.grain(photo)
            except Exception as e:  # noqa: BLE001
                print(f"grain failed: {e}", flush=True)
        say("FRAME", f"1 1 {time.time() - t0:.1f}")
        jellyfin_sync(out)
        say("VIDEO", photo)
        return
    # One animation render: Blender keeps the scene loaded between frames
    # instead of re-syncing everything for each still.
    scene.render.filepath = os.path.join(out, "frames", "f_#####")
    # resume: keep frames already rendered (a stopped render picks up where it left off)
    scene.render.use_overwrite = False
    if scene.render.engine == "CYCLES":
        # LMU_NO_PERSIST=1: rebuild the GPU scene every frame (frame 2 of a
        # wet Fuji render hung the AMD GPU with persistent data on)
        scene.render.use_persistent_data = os.environ.get("LMU_NO_PERSIST") != "1"
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import car_life
        held = car_life.hold_over_cuts(scene.camera, shot["frame_count"])
        if held:
            print(f"camera cuts after frames {held}: no blur across them", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"camera cuts failed: {e}", flush=True)
    if DAYLIGHT > 0.5:
        try:
            import meter
            previewing[0] = True
            m = shot["frame_count"]
            meter.tame(scene, sorted({max(1, m // 6), max(1, m // 2), max(1, m * 5 // 6)}))
        except Exception as e:  # noqa: BLE001
            print(f"metering failed: {e}", flush=True)
        finally:
            previewing[0] = False
    if eta is not None and scene.frame_step == 1 and not os.environ.get("LMU_GPU_RETRY"):
        # a few frames from all over the video first: they show how slow the smoky parts are. They stay, the
        # second pass skips them
        k = render_eta.scout_step(n, len(eta.done))
        if k:
            scene.frame_step = k
            clock[0] = time.time()
            render_safely(animation=True)
            scene.frame_step = 1
    clock[0], all_frames = time.time(), scene.frame_step == 1
    render_safely(animation=True)
    t_frames = time.time()

    # the frames are done: let go of the scene (GBs of geometry and textures)
    # before the sound steps run as children in the same memory limit (the
    # Spa 8pm render was OOM-killed right here, Dec 15)
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    except Exception as e:  # noqa: BLE001
        print(f"couldn't free the scene: {e}", flush=True)
    say("STAGE", "engine audio")
    audio = os.path.join(out, "engine.wav")
    try:
        tool_dir = os.path.dirname(os.path.abspath(__file__))
        acou = os.path.join(out, "acoustics.npz")
        tmodel = (shot.get("track") or {}).get("model") or ""
        if (os.environ.get("LMU_ACOUSTICS") != "off" and not os.path.exists(acou) and tmodel.endswith(".blend")
                and os.path.exists(tmodel)):
            say("STAGE", "tracing sound paths")
            subprocess.run([bpy.app.binary_path, "-b", tmodel, "--python", os.path.join(tool_dir, "acoustic_paths.py"),
                            "--", shot_path, acou], timeout=3600)
        done = subprocess.run(["python3", os.path.join(tool_dir, "engine_audio.py"), shot_path, audio], timeout=1800)
        if done.returncode:                                        # (its helpers ran out of memory next to the scene)
            print("engine audio: once more, without helpers", flush=True)
            subprocess.run(["python3", os.path.join(tool_dir, "engine_audio.py"), shot_path, audio], timeout=3600,
                           env=dict(os.environ, LMU_AUDIO_WORKERS="1"))
    except Exception as e:  # noqa: BLE001
        print(f"engine audio failed: {e}", flush=True)
    say("STAGE", "encoding video")
    video = os.path.join(out, "video.mp4")
    hud_dir = None
    if shot.get("telemetry_hud"):
        say("STAGE", "drawing telemetry overlay")
        hud_dir = os.path.join(out, "telemetry_hud")
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry_frames.py")
        r = subprocess.run(["python3", tool, shot_path, hud_dir], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("telemetry HUD frames failed: " + r.stderr.strip()[-400:])
    vf, enc = finish_look(shot.get("look", "clean"), shot.get("look_params"))
    frames_dir = "frames"
    if shot.get("real_camera"):
        # the picture of the camera that would really be there: a car's own soft camera, a fan's phone
        say("STAGE", "real camera picture")
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_finish.py")
        fin = os.path.join(out, "frames_finished")
        r = subprocess.run(["python3", tool, shot_path, os.path.join(out, "frames"), fin,
                            str(shot.get("camera_lines") or 540)])
        if r.returncode == 0 and len(os.listdir(fin)) >= len([f for f in os.listdir(os.path.join(out, "frames")) if f.startswith("f_")]):
            frames_dir = "frames_finished"
        else:
            print("real camera picture failed: the video uses the frames as rendered", flush=True)

    def encode(dst, hud):
        """One video: the camera look first, then (optionally) the HUD on top
        of it, so a GoPro lens warp doesn't bend the telemetry panel."""
        slow = max(1, int(shot.get("slow") or 1))                # slow motion: more frames a second than the video plays
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(shot["fps"] / slow),
               "-i", os.path.join(out, frames_dir, "f_%05d.png")]
        if hud:
            cmd += ["-framerate", str(shot["fps"] / slow), "-i", os.path.join(hud_dir, "hud_%05d.png")]
        a_idx = 2 if hud else 1
        if os.path.exists(audio):
            cmd += ["-i", audio]
        first = next((f_ for f_ in sorted(os.listdir(os.path.join(out, frames_dir))) if f_.startswith("f_") and f_.endswith(".png")), None)
        full = f"{shot['width']}:{shot['height']}"
        if first and tuple(np.frombuffer(open(os.path.join(out, frames_dir, first), "rb").read(24)[16:], ">u4")) != (shot["width"], shot["height"]):
            grow = f"scale={full}:flags=lanczos+accurate_rnd,unsharp=5:5:0.35:5:5:0"
            chain_vf = f"{grow},{vf}" if vf else grow
        else:
            chain_vf = vf
        if hud:
            margin = int(24 * max(1.0, shot["width"] / 1920.0))
            chain = f"[0:v]{chain_vf or 'null'}[base];[base][1:v]overlay=main_w-overlay_w-{margin}:main_h-overlay_h-{margin}:format=auto[v]"
            cmd += ["-filter_complex", chain, "-map", "[v]"]
        else:
            cmd += ["-map", "0:v:0"]
            if chain_vf:
                cmd += ["-vf", chain_vf]
        if os.path.exists(audio):
            if slow > 1:                                         # the sound slows down with it, deeper too, like a real slowed-down film
                deep = min(slow, 4)
                af = f"aresample=48000,asetrate={48000 // deep},aresample=48000"
                k_ = slow // deep
                while k_ > 1:
                    af += ",atempo=0.5"
                    k_ //= 2
                cmd += ["-af", af]
            cmd += ["-map", f"{a_idx}:a:0?", "-c:a", "aac", "-b:a", "256k", "-shortest"]
        else:
            cmd += ["-an"]
        cmd += ["-c:v", "libx264"] + enc + [dst]
        return subprocess.run(cmd).returncode == 0

    # always a clean video; with the overlay on, a second one with telemetry
    # next to it (pick afterwards)
    ok = encode(video, False)
    if hud_dir and ok:
        say("STAGE", "encoding telemetry version")
        tvid = os.path.join(out, "video_telemetry.mp4")
        if encode(tvid, True):
            print(f"telemetry version: {tvid}", flush=True)
            say("VIDEO_TELEMETRY", tvid)
        else:
            print("telemetry version failed", flush=True)
    if ok:
        jellyfin_sync(out)
        say("VIDEO", video)
        if eta is not None and all_frames:
            try:
                eta.note(time.time() - t_frames)
            except Exception as e:  # noqa: BLE001
                print(f"render time not noted: {e}", flush=True)
    else:
        say("ERROR", "ffmpeg failed (frames are in the frames/ folder)")


try:
    main()
except Exception as e:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    say("ERROR", f"{type(e).__name__}: {e}")
    sys.exit(1)
